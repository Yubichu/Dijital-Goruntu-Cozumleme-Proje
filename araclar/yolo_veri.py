"""YOLO eğitim verisini hazırlar (tek sınıf: ekmek).

Dört kaynak:
1. Sentetik tepsi sahneleri (araclar/sentetik_veri.py), test setinden FARKLI tohumla.
2. Sıkışık yığın sahneleri (araclar/yigin_uret.py): gerçek ekmek kesitleriyle 6-45 ekmeklik yığınlar.
3. Open Images veri setindeki gerçek ekmek fotoğrafları (Bread, Baguette, Bagel, Croissant,
   Pretzel etiketleri). Klasör önceden hazırlanmış olmalı: img/*.jpg ve oi_ekmek.json
   ({"train"|"val": {fotoğraf no: [kutular]}}). Bu dosya indirme yapmaz; 'grup' kutusu olan
   fotoğraflar ve çizimler de oi_ekmek.json hazırlanırken atılmıştı (orada ekmekler tek tek işaretli değil).
4. LVIS veri setindeki gerçek fotoğraflar (araclar/lvis_ekmek.py; ekmekler eksiksiz etiketli,
   yalnız train bölümü eğitime girer).

    python -m araclar.yolo_veri HEDEF --sentetik 1500 --oi-klasor /yol/oi --yigin 2000 --kesit-klasor /yol/kesitler \
        --lvis-klasor /yol/lvis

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
from araclar.yigin_uret import yigin_uret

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
    with open(os.path.join(hedef, "labels", bolum, ad + ".txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar))
    return len(satirlar)


def _yigin(is_bilgisi):
    i, tohum, hedef, bolum, kesit_klasoru = is_bilgisi
    rng = np.random.default_rng([tohum, i, 1])
    goruntu, kutular = yigin_uret(rng, kesit_klasoru)
    h, w = goruntu.shape[:2]
    ad = f"yigin_{i:05d}"
    cv2.imwrite(os.path.join(hedef, "images", bolum, ad + ".jpg"), jpeg(goruntu, int(rng.integers(70, 96))))
    with open(os.path.join(hedef, "labels", bolum, ad + ".txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
                          for x0, y0, x1, y1 in kutular))
    return len(kutular)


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
    with open(os.path.join(hedef, "labels", bolum, ad + ".txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar))
    return len(satirlar)


def _lvis(is_bilgisi):
    v, kaynak, hedef = is_bilgisi
    ad = v["url"].split("/")[-1][:-4]
    g = cv2.imread(os.path.join(kaynak, ad + ".jpg"))
    if g is None:
        return -1
    h, w = g.shape[:2]
    o = UZUN_KENAR / max(h, w)
    if o < 1:
        g = cv2.resize(g, (int(w * o), int(h * o)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(hedef, "images", "train", "lvis_" + ad + ".jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(hedef, "labels", "train", "lvis_" + ad + ".txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"
                          for x, y, bw, bh in v["kutular"]))
    return len(v["kutular"])


def hazirla(hedef, sentetik_egitim=1500, sentetik_dogrulama=150, oi_klasor=None, tohum=7, islemci=4,
            yigin=0, kesit_klasoru=None, lvis_klasor=None):
    if yigin and not kesit_klasoru:
        raise SystemExit("--yigin için --kesit-klasor gerekli (araclar/kesit_cikar.py ile üretilir)")
    if os.path.isdir(os.path.join(hedef, "images")):
        # eski dosyalar kalırsa bir sahne hem eğitimde hem doğrulamada bulunabilir
        raise SystemExit("hedefte eski bir veri seti var, önce silin ya da başka klasör verin: " + hedef)
    eksik = 0
    for b in ("train", "val"):
        os.makedirs(os.path.join(hedef, "images", b), exist_ok=True)
        os.makedirs(os.path.join(hedef, "labels", b), exist_ok=True)
    isler = [(i, tohum, hedef, "train") for i in range(sentetik_egitim)]
    isler += [(sentetik_egitim + i, tohum, hedef, "val") for i in range(sentetik_dogrulama)]
    with Pool(islemci) as havuz:
        havuz.map(_sentetik, isler, chunksize=4)
        if yigin:
            y_isler = [(i, tohum, hedef, "train", kesit_klasoru) for i in range(yigin)]
            y_isler += [(yigin + i, tohum, hedef, "val", kesit_klasoru) for i in range(yigin // 10)]
            havuz.map(_yigin, y_isler, chunksize=4)
        if oi_klasor:
            d = json.load(open(os.path.join(oi_klasor, "oi_ekmek.json"), encoding="utf-8"))
            oi_isler = [(i, k, os.path.join(oi_klasor, "img"), hedef, "train") for i, k in d["train"].items()]
            oi_isler += [(i, k, os.path.join(oi_klasor, "img"), hedef, "val") for i, k in d["val"].items()]
            eksik += havuz.map(_oi, oi_isler, chunksize=8).count(-1)
        if lvis_klasor:
            d = json.load(open(os.path.join(lvis_klasor, "lvis_ekmek.json"), encoding="utf-8"))["train"]
            eksik += havuz.map(_lvis, [(v, os.path.join(lvis_klasor, "img"), hedef) for v in d.values()],
                               chunksize=8).count(-1)
    if eksik:
        print("UYARI:", eksik, "gerçek fotoğraf okunamadı, veri setine girmedi")
    with open(os.path.join(hedef, "veri.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(hedef)}\ntrain: images/train\nval: images/val\nnames:\n  0: ekmek\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("hedef")
    ap.add_argument("--sentetik", type=int, default=1500)
    ap.add_argument("--sentetik-val", type=int, default=150)
    ap.add_argument("--oi-klasor", default=None)
    ap.add_argument("--tohum", type=int, default=7)
    ap.add_argument("--yigin", type=int, default=0)
    ap.add_argument("--kesit-klasor", default=None)
    ap.add_argument("--lvis-klasor", default=None)
    a = ap.parse_args()
    hazirla(a.hedef, a.sentetik, a.sentetik_val, a.oi_klasor, a.tohum, yigin=a.yigin, kesit_klasoru=a.kesit_klasor,
            lvis_klasor=a.lvis_klasor)
    print("hazır:", a.hedef)
