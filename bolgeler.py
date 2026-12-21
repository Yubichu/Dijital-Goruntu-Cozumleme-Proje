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
        bas = b.get("baslangic", 0)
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
    ap.add_argument("--ekle", action="append", default=[], metavar="AD,TUR,X,Y,W,H,BASLANGIC",
                    help="pencere açmadan bölge ekle (yinelenebilir)")
    a = ap.parse_args()

    foto = goruntu_oku(a.foto) if a.foto else None
    if a.foto and foto is None:
        raise SystemExit("fotoğraf okunamadı: " + a.foto)

    if a.ekle:                                    # penceresiz yol
        bolgeler = []
        for metin in a.ekle:
            parcalar = metin.split(",")
            if len(parcalar) != 7:
                raise SystemExit("--ekle yedi değer ister: AD,TUR,X,Y,W,H,BASLANGIC")
            x, y, w, h, baslangic = (int(v) for v in parcalar[2:])
            bolgeler.append({"ad": parcalar[0], "tur": parcalar[1],
                             "roi": [x, y, w, h], "baslangic": baslangic})
        if foto is not None:
            denetle(bolgeler, foto.shape[1], foto.shape[0])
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
        baslangic = int(input("açılışta tepsideki adet: ") or "0")
        # fırıncı ekmeği hep aynı kenardan koyuyorsa o kenar: oradan gelen ekleme 'iade' sayılmaz
        taraf = input("fırıncının ekmek koyduğu kenar (ust/alt/sol/sag, bilinmiyorsa boş): ").strip() or None
        bolgeler.append({"ad": ad, "tur": tur, "roi": [int(x), int(y), int(w), int(h)],
                         "baslangic": baslangic, "firinci_tarafi": taraf})
    cv2.destroyAllWindows()
    denetle(bolgeler, foto.shape[1], foto.shape[0])
    bolgeleri_yaz(a.kayit, bolgeler)
    print(f"{len(bolgeler)} bölge yazıldı: {a.kayit}")