"""Gün boyu tepsi bölgelerini izler; ekmek hareketlerini olay_defteri biçiminde CSV'ye yazar."""

import argparse
import itertools
import os
import sys
import time
from datetime import datetime, timedelta

import cv2

import klasik_sayim
import olay_defteri
from alma_sayaci import AlmaSayaci
from bolgeler import bolgeleri_oku, denetle, kirp


def _zaman(baslangic, saniye):
    """Başlangıç zamanına saniye ekler; YYYY-MM-DDTHH:MM:SS biçiminde döndürür."""
    return (baslangic + timedelta(seconds=saniye)).isoformat(timespec="seconds")


def _kapanis_yaz(sayaclar, bolgeler, baslangic, hiz, defter, canli):
    """Her bölgenin son güvenilen ekmek maskesindeki ekmekleri sayıp kapanis satırı yazar."""
    son = max(0, max((s._kare_no for s in sayaclar), default=0))
    zaman = _zaman(datetime.now(), 0) if canli else _zaman(baslangic, son / hiz)
    satirlar = []
    for sayac, bolge in zip(sayaclar, bolgeler):
        if sayac._son_sakin_kare is None and sayac._son_maske is None:
            # hiç sakin kare görülmedi (kamera görüntü vermedi ya da hemen kapandı): boş tepsiyi
            # sayıp "kapanış 0" yazmak stoğu yanlışlıkla sıfırlar; kapanış yazılmaz
            print(f"UYARI {bolge['ad']}: sayılabilir kare yok, kapanış sayımı yazılmadı",
                  file=sys.stderr, flush=True)
            continue
        kare = sayac._son_sakin_kare if sayac._son_sakin_kare is not None else sayac.bos
        # sayac.birim_alan 800 piksel genişlikte ölçüldü; ekmek_say da içinde kucult() yapıyor.
        if sayac._son_maske is not None:
            # son güvenilen maskeyi say: cisim örtmüş/ışık kaymış kareye dönüp yanlış saymayalım
            adet = klasik_sayim.ekmek_say(kare, sayac.bos, birim_alan=sayac.birim_alan,
                                          maske=sayac._son_maske)[0]
        else:
            adet = klasik_sayim.ekmek_say(kare, sayac.bos, birim_alan=sayac.birim_alan)[0]
        satirlar.append({"zaman": zaman, "bolge": bolge["ad"], "tur": bolge["tur"],
                         "olay": "kapanis", "adet": int(adet)})
    if satirlar:
        olay_defteri.ekle(defter, satirlar)


def isle(kareler, bos, bolgeler, baslangic_zamani, hiz, iade_suresi, defter, canli=False):
    """Kareleri işler; açılış, olay ve kapanış satırlarını deftere yazar, sayaçları döndürür.
    canli=True: olay saati bilgisayarın saatidir (kamera yavaşlarsa kare sayısından saat kayar)."""
    if isinstance(baslangic_zamani, str):
        baslangic_zamani = datetime.fromisoformat(baslangic_zamani)
    baslangic_zamani = baslangic_zamani.replace(microsecond=0)
    denetle(bolgeler, bos.shape[1], bos.shape[0])
    # firinci_tarafi: fırıncının kolunun girdiği kenar (bolgeler.json'da isteğe bağlı). Bilinmezse
    # satıştan hemen sonra fırıncının eklediği 1-2 ekmek iade sanılabilir.
    sayaclar = [AlmaSayaci(kirp(bos, b["roi"]), baslangic_adet=b["baslangic"],
                           firinci_tarafi=b.get("firinci_tarafi"), fps=hiz, iade_suresi=iade_suresi)
                for b in bolgeler]

    kareler = iter(kareler)
    ilk = next(kareler, None)
    # açılış satırı yazılmadan önce bakılır: yanlış fotoğrafla başlatılan deneme deftere iz bırakmasın
    if ilk is not None and ilk.shape[:2] != bos.shape[:2]:
        raise SystemExit(f"kamera görüntüsü {ilk.shape[1]}x{ilk.shape[0]}, boş tepsi fotoğrafı "
                         f"{bos.shape[1]}x{bos.shape[0]}: boş tepsiyi aynı kameradan, aynı çözünürlükte çekin")

    # Gün başı: her bölgenin açılış stoğu
    acilis_zamani = _zaman(datetime.now(), 0) if canli else _zaman(baslangic_zamani, 0)
    olay_defteri.ekle(defter, [{"zaman": acilis_zamani, "bolge": b["ad"],
                                "tur": b["tur"], "olay": "acilis", "adet": b["baslangic"]}
                               for b in bolgeler])
    try:
        for kare in itertools.chain([] if ilk is None else [ilk], kareler):
            for sayac, bolge in zip(sayaclar, bolgeler):
                onceki_uyari = sayac.uyari
                for kare_no, tip, adet in sayac.kare_isle(kirp(kare, bolge["roi"]),
                                                             saniye=time.monotonic() if canli else None):
                    olay = olay_defteri.SAYACTAN.get(tip)
                    if olay is None:              # defterde karşılığı olmayan sayaç olayı yazılmaz
                        continue
                    # Olayı bekletmeden yaz: videoda zaman kare numarasından hesaplanır.
                    olay_defteri.ekle(defter, [{
                        "zaman": (_zaman(datetime.now(), 0) if canli
                                  else _zaman(baslangic_zamani, kare_no / hiz)),
                        "bolge": bolge["ad"], "tur": bolge["tur"],
                        "olay": olay, "adet": adet}])
                if sayac.uyari != onceki_uyari:
                    saat = (_zaman(datetime.now(), 0) if canli
                            else _zaman(baslangic_zamani, sayac._kare_no / hiz))
                    metin = sayac.uyari if sayac.uyari is not None else "kenar temizlendi"
                    print(f"UYARI {saat} {bolge['ad']}: {metin}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        print("Durduruldu; kapanis satırları yazılıyor.")
    finally:
        _kapanis_yaz(sayaclar, bolgeler, baslangic_zamani, hiz, defter, canli)
    return sayaclar


def _ac(kaynak, hiz):
    """Kaynağı açar. Döndürür: (kamera, kaç karede bir işlenecek, saniyede gerçekten işlenen kare)."""
    kamera = cv2.VideoCapture(kaynak)
    if not kamera.isOpened():
        raise SystemExit("video/kamera açılamadı: " + str(kaynak))
    fps = kamera.get(cv2.CAP_PROP_FPS) or 30
    atla = max(1, int(round(fps / hiz)))
    return kamera, atla, fps / atla               # 24 kare/s videoda 5 istenirse 4,8 olur


def _kareler(kamera, atla):
    """Kameradan her atla karede birini üretir."""
    n = 0
    try:
        while True:
            ok, kare = kamera.read()
            if not ok:
                break
            n += 1
            if n % atla:
                continue
            yield kare
    finally:
        kamera.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Tepsi bölgelerindeki ekmek satışlarını gün boyu izler.")
    ap.add_argument("--video", required=True, help="video dosyası ya da kamera numarası")
    ap.add_argument("--bos", required=True, help="boş tepsi fotoğrafı (aynı kameradan)")
    ap.add_argument("--bolgeler", required=True, help="bolgeler.json")
    ap.add_argument("--defter", default="olaylar.csv", help="olayların yazılacağı CSV")
    ap.add_argument("--zaman", help="gün başlangıcı, ör. 2026-12-20T07:00:00 (varsayılan: şimdi)")
    ap.add_argument("--hiz", type=float, default=5, help="saniyede işlenen kare (varsayılan 5)")
    ap.add_argument("--iade-suresi", type=float, default=60,
                    help="geri bırakma en çok kaç saniye sonra olabilir (varsayılan 60)")
    a = ap.parse_args()

    bos = klasik_sayim.goruntu_oku(a.bos)
    if bos is None:
        raise SystemExit("boş tepsi fotoğrafı okunamadı: " + a.bos)
    if not 0 < a.hiz < float("inf"):
        raise SystemExit("--hiz sıfırdan büyük olmalı")
    try:
        bolgeler = bolgeleri_oku(a.bolgeler)
    except (OSError, ValueError) as e:
        raise SystemExit(str(e))
    try:
        baslangic = datetime.fromisoformat(a.zaman) if a.zaman else datetime.now()
    except ValueError:
        raise SystemExit("--zaman 2026-12-20T07:00:00 biçiminde olmalı: " + a.zaman)
    kaynak = int(a.video) if a.video.isdigit() else a.video
    if a.zaman and isinstance(kaynak, int):
        raise SystemExit("--zaman yalnız video dosyası içindir; canlı kamerada bilgisayarın saati kullanılır")
    gun = baslangic.strftime("%Y-%m-%d")
    eski = []
    if os.path.exists(a.defter):
        try:
            eski = olay_defteri.oku(a.defter)
        except (OSError, ValueError) as e:
            raise SystemExit(str(e))
        if any(s["zaman"][:10] == gun for s in eski):
            # aynı gün yeniden başlatma: yeni açılış satırı yeni oturumu başlatır; rapor ve stok
            # denetimi önceki oturumun kalanını ikinci kez saymaz (olay_defteri.stok_denetle)
            print(f"{gun} günü {a.defter} içinde var: aynı güne devam ediliyor. bolgeler.json'daki "
                  "başlangıç adetleri tepsideki şimdiki ekmek sayısı olmalı.")
    kamera, atla, hiz = _ac(kaynak, a.hiz)
    try:
        denetle(bolgeler, bos.shape[1], bos.shape[0])
    except ValueError as e:
        raise SystemExit(str(e) + " (bölgeler boş tepsi fotoğrafının üstünde seçilmiş olmalı)")
    sayaclar = isle(_kareler(kamera, atla), bos, bolgeler, baslangic, hiz, a.iade_suresi, a.defter,
                    canli=isinstance(kaynak, int))

    satirlar = olay_defteri.oku(a.defter)
    farklar = olay_defteri.stok_denetle(satirlar)
    for sayac, bolge in zip(sayaclar, bolgeler):          # bölge başına özet ve stok denetimi
        o = sayac.ozet()
        kapanislar, onceki = ([s["adet"] for s in liste if s["bolge"] == bolge["ad"]
                               and s["olay"] == "kapanis" and s["zaman"][:10] == gun]
                              for liste in (satirlar, eski))
        yazildi = len(kapanislar) > len(onceki)          # bu oturumda kapanış sayımı yapılabildi mi
        kapanis = kapanislar[-1] if yazildi else "-"
        print(f"{bolge['ad']}: alınan {o['alinan']} geri {o['geri_birakilan']} "
              f"eklenen {o['firinci_ekledi']} fire {o['firinci_aldi']} kapanış {kapanis} "
              f"stok farkı {farklar.get((gun, bolge['ad']), 0) if yazildi else '-'}")