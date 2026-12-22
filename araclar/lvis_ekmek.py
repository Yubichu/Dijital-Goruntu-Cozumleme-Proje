"""LVIS veri setinden gerçek ekmek fotoğrafları (7. aşamadaki model için).

LVIS, COCO fotoğraflarını 1203 sınıfla yeniden etiketler. Open Images'tan farkı: bir fotoğrafta bir sınıf
"eksiksiz" etiketlendiyse o sınıfın BÜTÜN nesneleri kutulanmıştır. Sayım için bu önemli: etiketi eksik
fotoğraf modele "buradaki ekmek, ekmek değil" diye öğretir.
Sınır: LVIS her fotoğrafta 1203 sınıfın hepsine bakmaz. Aşağıdaki süzgeç "eksik" işaretlileri atar; hiç
bakılmamış bir ekmek sınıfı varsa (ör. "bread" etiketli, "bun" bakılmamış) o ekmek kutusuz kalmış olabilir.

Alınanlar: ekmek, simit/bagel, baget, sandviç ekmeği (bun), mısır ekmeği, kruvasan, pide (pita), pretzel
sınıflarından en az bir kutusu olan ve bu sınıflardan hiçbiri "eksik etiketli" işaretlenmemiş fotoğraflar
(train: 1804 fotoğraf, val: 281). val bölümü eğitimde kullanılmaz; gerçek fotoğraf testi olarak kalır.

    python -m araclar.lvis_ekmek KLASOR      # ~410 MB etiket (zip) + ~320 MB fotoğraf indirir

KLASOR içinde: lvis_ekmek.json ({"train"|"val": {görüntü no: {url, w, h, kutular [[x, y, genişlik, yükseklik], ...]}}})
ve img/ (fotoğraflar). Eğitim setine eklemek için: python -m araclar.yolo_veri ... --lvis-klasor KLASOR
"""

import io
import json
import os
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

EKMEK_SINIFLARI = {37: "bagel", 39: "baguet", 150: "bread", 169: "bun", 310: "cornbread",
                   327: "crescent_roll", 813: "pita_(bread)", 844: "pretzel"}
ETIKET_URL = "https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_{}.json.zip"
COCO = ("http://images.cocodataset.org", "https://s3.amazonaws.com/images.cocodataset.org")


def ekmek_fotograflari(etiketler):
    """LVIS etiket sözlüğünden ekmekleri eksiksiz etiketli fotoğrafları seçer."""
    kutular = {}
    for a in etiketler["annotations"]:
        if a["category_id"] in EKMEK_SINIFLARI:
            kutular.setdefault(a["image_id"], []).append(a["bbox"])
    secilen = {}
    for g in etiketler["images"]:
        if g["id"] in kutular and not set(EKMEK_SINIFLARI) & set(g.get("not_exhaustive_category_ids", [])):
            secilen[str(g["id"])] = {"url": g["coco_url"].replace(*COCO), "w": g["width"], "h": g["height"],
                                     "kutular": kutular[g["id"]]}
    return secilen


def _indir(url, hedef):
    if not os.path.exists(hedef):
        with urllib.request.urlopen(url, timeout=60) as r:
            veri = r.read()
        with open(hedef, "wb") as f:
            f.write(veri)


def hazirla(klasor):
    os.makedirs(os.path.join(klasor, "img"), exist_ok=True)
    sonuc = {}
    for bolum in ("train", "val"):
        with urllib.request.urlopen(ETIKET_URL.format(bolum), timeout=600) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        sonuc[bolum] = ekmek_fotograflari(json.loads(z.read(z.namelist()[0])))
        print(bolum, len(sonuc[bolum]), "fotoğraf")
    with open(os.path.join(klasor, "lvis_ekmek.json"), "w", encoding="utf-8") as f:
        json.dump(sonuc, f)
    isler = [(v["url"], os.path.join(klasor, "img", v["url"].split("/")[-1]))
             for b in sonuc.values() for v in b.values()]
    with ThreadPoolExecutor(16) as havuz:
        list(havuz.map(lambda a: _indir(*a), isler))


if __name__ == "__main__":
    hazirla(sys.argv[1])
