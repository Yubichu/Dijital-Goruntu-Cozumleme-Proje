"""YOLO eğitim verisini hazırlar (tek sınıf: ekmek).

İki kaynak:
1. Sentetik tepsi sahneleri (araclar/sentetik_veri.py), test setinden FARKLI tohumla.
2. Open Images veri setindeki gerçek ekmek fotoğrafları (Bread, Baguette, Bagel, Croissant,
   Pretzel etiketleri; 'grup' kutusu olan fotoğraflar atılır, çünkü orada ekmekler tek tek
   işaretlenmemiştir).

    python -m araclar.yolo_veri HEDEF --sentetik 1500 --oi-klasor /yol/oi

HEDEF içinde Ultralytics'in beklediği yapı oluşur:
    images/train, images/val, labels/train, labels/val, veri.yaml
Etiket satırı: "0 x_merkez y_merkez genislik yukseklik" (0-1 arası, görüntüye oranla)
"""

import argparse
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from araclar.sentetik_veri import sahne_uret, jpeg

UZUN_KENAR = 768      # eğitim görüntüleri bu boyuta küçültülür (işlemcide eğitim hızlı olsun)


def _kutular(maskeler, w, h):
    satirlar = []
    for m in maskeler:
        ys, xs = np.where(m)
        if len(xs) < 50:
            continue
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        satirlar.append(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    return satirlar


def _sentetik(is_bilgisi):
    i, tohum, hedef, bolum = is_bilgisi
    rng = np.random.default_rng([tohum, i])
    karisik = rng.random() < 0.35
    goruntu, bos, maskeler, turler, bilgi = sahne_uret(rng, adet=int(rng.integers(0, 16)), karisik=karisik)
    h, w = goruntu.shape[:2]
    satirlar = _kutular(maskeler, w, h)
    o = UZUN_KENAR / max(h, w)
    kucuk = cv2.resize(goruntu, (int(w * o), int(h * o)), interpolation=cv2.INTER_AREA)
    kucuk = jpeg(kucuk, int(rng.integers(70, 96)))
    ad = f"sentetik_{i:05d}"
    cv2.imwrite(os.path.join(hedef, "images", bolum, ad + ".jpg"), kucuk, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with open(os.path.join(hedef, "labels", bolum, ad + ".txt"), "w") as f:
        f.write("\n".join(satirlar))
    return len(satirlar)


def _oi(is_bilgisi):
    resim_id, kutular, kaynak, hedef, bolum = is_bilgisi
    g = cv2.imread(os.path.join(kaynak, resim_id + ".jpg"))
    if g is None:
        return -1
    h, w = g.shape[:2]
    o = UZUN_KENAR / max(h, w)
    if o < 1:
        g = cv2.resize(g, (int(w * o), int(h * o)), interpolation=cv2.INTER_AREA)
    satirlar = []
    for k in kutular:
        x0, x1, y0, y1 = (float(k[a]) for a in ("XMin", "XMax", "YMin", "YMax"))
        satirlar.append(f"0 {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}")
    ad = "oi_" + resim_id
    cv2.imwrite(os.path.join(hedef, "images", bolum, ad + ".jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(hedef, "labels", bolum, ad + ".txt"), "w") as f:
        f.write("\n".join(satirlar))
    return len(satirlar)


def hazirla(hedef, sentetik_egitim=1500, sentetik_dogrulama=150, oi_klasor=None, tohum=7, islemci=4):
    for b in ("train", "val"):
        os.makedirs(os.path.join(hedef, "images", b), exist_ok=True)
        os.makedirs(os.path.join(hedef, "labels", b), exist_ok=True)
    isler = [(i, tohum, hedef, "train") for i in range(sentetik_egitim)]
    isler += [(sentetik_egitim + i, tohum, hedef, "val") for i in range(sentetik_dogrulama)]
    with Pool(islemci) as havuz:
        havuz.map(_sentetik, isler, chunksize=4)
        if oi_klasor:
            d = json.load(open(os.path.join(oi_klasor, "oi_ekmek.json")))
            oi_isler = [(i, k, os.path.join(oi_klasor, "img"), hedef, "train") for i, k in d["train"].items()]
            oi_isler += [(i, k, os.path.join(oi_klasor, "img"), hedef, "val") for i, k in d["val"].items()]
            havuz.map(_oi, oi_isler, chunksize=8)
    with open(os.path.join(hedef, "veri.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(hedef)}\ntrain: images/train\nval: images/val\nnames:\n  0: ekmek\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("hedef")
    ap.add_argument("--sentetik", type=int, default=1500)
    ap.add_argument("--sentetik-val", type=int, default=150)
    ap.add_argument("--oi-klasor", default=None)
    ap.add_argument("--tohum", type=int, default=7)
    a = ap.parse_args()
    hazirla(a.hedef, a.sentetik, a.sentetik_val, a.oi_klasor, a.tohum)
    print("hazır:", a.hedef)
