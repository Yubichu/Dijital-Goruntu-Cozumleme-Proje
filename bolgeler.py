"""Tepsi bölgeleri: bolgeler.json okuma/yazma, kırpma ve denetim.

Bölge: {"ad": "T1", "tur": "cavdar", "roi": [x, y, w, h], "baslangic": 8}
roi, boş tepsi fotoğrafındaki tepsinin dikdörtgeni; baslangic açılışta tepsideki ekmek sayısı.
"""

import argparse
import json

import cv2

from klasik_sayim import goruntu_oku


def denetle(bolgeler, genislik=None, yukseklik=None):
    """Bölgeleri denetler; hatalıysa açık Türkçe iletiyle ValueError verir."""
    if not isinstance(bolgeler, list) or not bolgeler:
        raise ValueError("en az bir bölge olmalı")
    adlar = set()
    for b in bolgeler:
        if not isinstance(b, dict):
            raise ValueError(f"bölge bir sözlük olmalı: {b!r}")
        ad = b.get("ad", "")
        if not ad:
            raise ValueError("bölge adı boş olamaz")
        if ad in adlar:
            raise ValueError(f"bölge adı yineleniyor: {ad}")
        adlar.add(ad)
        if not str(b.get("tur", "")).strip():
            raise ValueError(f"bölge türü boş olamaz: {ad}")
        roi = b.get("roi")
        if (not isinstance(roi, (list, tuple)) or len(roi) != 4
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in roi)):
            raise ValueError(f"roi dört tamsayı olmalı: {ad}")
        x, y, w, h = roi
        if w <= 0 or h <= 0:
            raise ValueError(f"bölge boyutu sıfır ya da eksi olamaz: {ad} ({w}x{h})")
        if min(w, h) < 20 or max(w, h) > 20 * min(w, h):
            raise ValueError(f"bölge çok küçük ya da çok ince, tepsi olamaz: {ad} ({w}x{h})")
        if "baslangic" not in b:
            raise ValueError(f"başlangıç adedi (baslangic) eksik: {ad}")
        bas = b["baslangic"]
        if not isinstance(bas, int) or isinstance(bas, bool):
            raise ValueError(f"başlangıç adedi tamsayı olmalı: {ad} ({bas!r})")
        if b.get("firinci_tarafi") not in (None, "ust", "alt", "sol", "sag"):
            raise ValueError(f"firinci_tarafi ust/alt/sol/sag olmalı: {ad} ({b.get('firinci_tarafi')!r})")
        if bas < 0:
            raise ValueError(f"başlangıç adedi eksi olamaz: {ad} ({b.get('baslangic')})")
        if x < 0 or y < 0:
            raise ValueError(f"bölge görüntüden taşıyor: {ad} roi={list(roi)}")
        if genislik is not None and yukseklik is not None and (x + w > genislik or y + h > yukseklik):
            raise ValueError(f"bölge görüntüden taşıyor: {ad} roi={list(roi)} "
                             f"görüntü={genislik}x{yukseklik}")
    for i, a in enumerate(bolgeler):               # aynı tepsi iki kez seçilirse her satış iki kez yazılır
        for b in bolgeler[:i]:
            (ax, ay, aw, ah), (bx, by, bw, bh) = a["roi"], b["roi"]
            ortak = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
            if ortak > 0.5 * min(aw * ah, bw * bh):
                raise ValueError(f"iki bölge aynı yeri gösteriyor: {b['ad']} ve {a['ad']}")


def bolgeleri_oku(yol):
    """bolgeler.json dosyasını okur, bölge listesini döndürür."""
    try:
        with open(yol, encoding="utf-8-sig") as f:
            bolgeler = json.load(f)["bolgeler"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise ValueError(f"{yol} okunamadı: içinde 'bolgeler' listesi olan geçerli bir JSON olmalı ({e})")
    denetle(bolgeler)
    return bolgeler


def bolgeleri_yaz(yol, bolgeler):
    """Bölge listesini bolgeler.json biçiminde yazar."""
    denetle(bolgeler)
    with open(yol, "w", encoding="utf-8") as f:
        json.dump({"bolgeler": bolgeler}, f, ensure_ascii=False, indent=2)


def kirp(goruntu, roi):
    """Görüntüden bir bölgeyi (x, y, w, h) keser."""
    x, y, w, h = (int(v) for v in roi)
    return goruntu[y:y + h, x:x + w]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Tepsi bölgelerini seçip bolgeler.json yazar.")
    ap.add_argument("foto", nargs="?", help="boş tepsi fotoğrafı")
    ap.add_argument("--kayit", default="bolgeler.json", help="yazılacak JSON dosyası")
    ap.add_argument("--ekle", action="append", default=[], metavar="AD,TUR,X,Y,W,H,BASLANGIC[,TARAF]",
                    help="pencere açmadan bölge ekle (yinelenebilir)")
    a = ap.parse_args()

    foto = goruntu_oku(a.foto) if a.foto else None
    if a.foto and foto is None:
        raise SystemExit("fotoğraf okunamadı: " + a.foto)

    if a.ekle:                                    # penceresiz yol
        bolgeler = []
        for metin in a.ekle:
            parcalar = [p.strip() for p in metin.split(",")]
            if len(parcalar) not in (7, 8):
                raise SystemExit("--ekle yedi ya da sekiz değer ister: AD,TUR,X,Y,W,H,BASLANGIC[,TARAF]")
            try:
                x, y, w, h, baslangic = (int(v) for v in parcalar[2:7])
            except ValueError:
                raise SystemExit("--ekle: X,Y,W,H,BASLANGIC tamsayı olmalı: " + metin)
            bolge = {"ad": parcalar[0], "tur": parcalar[1], "roi": [x, y, w, h], "baslangic": baslangic}
            if len(parcalar) == 8 and parcalar[7]:
                bolge["firinci_tarafi"] = parcalar[7]
            bolgeler.append(bolge)
        try:
            denetle(bolgeler, *((foto.shape[1], foto.shape[0]) if foto is not None else (None, None)))
        except ValueError as e:
            raise SystemExit(str(e))
        bolgeleri_yaz(a.kayit, bolgeler)
        print(f"{len(bolgeler)} bölge yazıldı: {a.kayit}")
        raise SystemExit(0)

    if foto is None:
        raise SystemExit("fotoğraf gerekli: python bolgeler.py foto.jpg --kayit bolgeler.json")

    bolgeler = []
    while True:                                   # kullanıcı tepsiyi fareyle seçer
        x, y, w, h = cv2.selectROI("tepsi sec", foto, showCrosshair=True, fromCenter=False)
        if w <= 0 or h <= 0:
            break
        ad = input("bölge adı (ör. T1): ").strip()
        tur = input("ekmek türü (ör. cavdar): ").strip()
        metin = input("açılışta tepsideki adet: ").strip() or "0"
        # fırıncı ekmeği hep aynı kenardan koyuyorsa o kenar: oradan gelen ekleme 'iade' sayılmaz
        taraf = input("fırıncının ekmek koyduğu kenar (ust/alt/sol/sag, bilinmiyorsa boş): ").strip() or None
        yeni = {"ad": ad, "tur": tur, "roi": [int(x), int(y), int(w), int(h)],
                "baslangic": int(metin) if metin.isdigit() else metin, "firinci_tarafi": taraf}
        try:                                      # hatalı bölge hemen söylenir, öncekiler kaybolmaz
            denetle(bolgeler + [yeni], foto.shape[1], foto.shape[0])
        except ValueError as e:
            print("Bu bölge eklenmedi:", e, "- tepsiyi yeniden seçin.")
            continue
        bolgeler.append(yeni)
    cv2.destroyAllWindows()
    if not bolgeler:
        raise SystemExit("Tepsi seçilmedi, dosya yazılmadı.")
    bolgeleri_yaz(a.kayit, bolgeler)
    print(f"{len(bolgeler)} bölge yazıldı: {a.kayit}")