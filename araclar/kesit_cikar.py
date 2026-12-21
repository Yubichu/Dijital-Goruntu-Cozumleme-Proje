"""Gerçek fotoğraflardaki ekmekleri arka plandan keser (GrabCut). 7. aşamanın yığın verisi için.

Open Images'ta her ekmeğin yalnız kutusu var, şekli (maskesi) yok. GrabCut, kutunun dışını
"kesin arka plan" kabul edip renk dağılımlarını (Gauss karışım modeli) öğrenir ve kutunun içinde
ekmek / arka plan ayrımını çizge kesme (graph cut) ile yapar. Sonuç PNG (BGR + alfa) olarak yazılır.

Yalnız tek başına, kesilmemiş, önü kapanmamış ve yeterince büyük ekmekler kullanılır.
Kötü kesitler atılır: maske kutunun çok azını ya da neredeyse tamamını kaplıyorsa.

    python -m araclar.kesit_cikar /yol/oi HEDEF_KLASOR
"""

import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

EN_KUCUK_KENAR = 100     # bundan küçük kutular atılır (piksel)
UZUN_KENAR = 400         # kesitler bu boya küçültülür


def kes(goruntu, kutu):
    """kutu = (x0, y0, x1, y1). Döndürür: (BGR parça, alfa 0-255) ya da None."""
    h, w = goruntu.shape[:2]
    x0, y0, x1, y1 = kutu
    pay = int(0.08 * max(x1 - x0, y1 - y0))
    ax0, ay0, ax1, ay1 = max(0, x0 - pay), max(0, y0 - pay), min(w, x1 + pay), min(h, y1 + pay)
    parca = goruntu[ay0:ay1, ax0:ax1].copy()
    maske = np.zeros(parca.shape[:2], np.uint8)
    dikdortgen = (x0 - ax0, y0 - ay0, x1 - x0, y1 - y0)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(parca, maske, dikdortgen, bg, fg, 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    on = np.isin(maske, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    # en büyük parçayı tut, deliklerini doldur
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(on)
    if n < 2:
        return None
    en_buyuk = 1 + np.argmax(ist[1:, cv2.CC_STAT_AREA])
    on = (etiket == en_buyuk).astype(np.uint8)
    konturlar, _ = cv2.findContours(on, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    on = np.zeros_like(on)
    cv2.drawContours(on, konturlar, -1, 1, -1)
    # kalite: maske kutunun %45-%92'sini kaplamalı ve kutunun dört kenarına da yaklaşmalı
    kutu_alani = (x1 - x0) * (y1 - y0)
    oran = on.sum() / kutu_alani
    ys, xs = np.where(on)
    mx0, mx1, my0, my1 = xs.min() + ax0, xs.max() + ax0, ys.min() + ay0, ys.max() + ay0
    sapma = max(abs(mx0 - x0), abs(mx1 - x1), abs(my0 - y0), abs(my1 - y1)) / max(x1 - x0, y1 - y0)
    if not (0.45 < oran < 0.92) or sapma > 0.12:
        return None
    alfa = cv2.GaussianBlur(on.astype(np.float32) * 255, (5, 5), 0)
    ky0, ky1, kx0, kx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return parca[ky0:ky1, kx0:kx1], alfa[ky0:ky1, kx0:kx1].astype(np.uint8)


def _is(bilgi):
    resim_id, kutular, kaynak, hedef = bilgi
    g = cv2.imread(os.path.join(kaynak, resim_id + ".jpg"))
    if g is None:
        return 0
    h, w = g.shape[:2]
    say = 0
    for j, k in enumerate(kutular):
        if k["IsOccluded"] != "0" or k["IsTruncated"] != "0" or k["IsDepiction"] != "0":
            continue
        x0, x1 = int(float(k["XMin"]) * w), int(float(k["XMax"]) * w)
        y0, y1 = int(float(k["YMin"]) * h), int(float(k["YMax"]) * h)
        if min(x1 - x0, y1 - y0) < EN_KUCUK_KENAR:
            continue
        sonuc = kes(g, (x0, y0, x1, y1))
        if sonuc is None:
            continue
        parca, alfa = sonuc
        o = min(1.0, UZUN_KENAR / max(parca.shape[:2]))
        boyut = (int(parca.shape[1] * o), int(parca.shape[0] * o))
        rgba = np.dstack([cv2.resize(parca, boyut, interpolation=cv2.INTER_AREA),
                          cv2.resize(alfa, boyut, interpolation=cv2.INTER_AREA)])
        cv2.imwrite(os.path.join(hedef, f"{resim_id}_{j}.png"), rgba)
        say += 1
    return say


if __name__ == "__main__":
    oi, hedef = sys.argv[1], sys.argv[2]
    os.makedirs(hedef, exist_ok=True)
    d = json.load(open(os.path.join(oi, "oi_ekmek.json"), encoding="utf-8"))["train"]     # yalnız eğitim bölümü
    isler = [(i, k, os.path.join(oi, "img"), hedef) for i, k in d.items()]
    with Pool(4) as havuz:
        print("kesit sayısı:", sum(havuz.map(_is, isler, chunksize=8)))
