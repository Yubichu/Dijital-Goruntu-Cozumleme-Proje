"""Sıkışık ekmek yığını sahneleri (7. aşamadaki modelin eğitimi için).

Tepsi sahnelerinde (sentetik_veri.py) ekmekler az ve çoğu ayrık. Gerçek hayatta ise ekmekler
rafta, sepette, tezgâhta 10-40 tane üst üste ve iç içe durur. Bu dosya böyle sahneler üretir:

- Ekmeklerin çoğu gerçek fotoğraflardan GrabCut ile kesilmiş ekmeklerdir (kesit_cikar.py),
  bir kısmı sentetik_veri.py'deki Türk ekmekleridir (simit, pide, köy ekmeği ...).
- Ekmekler sırayla konur; sonra konan öncekinin üstüne biner. Her ekmeğin en az %30'u görünür.
- Etiket: her ekmeğin GÖRÜNEN kısmını saran kutu.
"""

import glob
import os

import cv2
import numpy as np

from araclar.sentetik_veri import TURLER, arka_plan, ekmek_uret, isik_boz

GEN, YUK = 960, 640
_kesitler = None


def _kesit_listesi(klasor):
    global _kesitler
    if _kesitler is None:
        _kesitler = sorted(glob.glob(os.path.join(klasor, "*.png")))
    return _kesitler


def _ekmek(rng, kesit_klasoru):
    """(renk float32, alfa 0-1) döndürür: %75 gerçek kesit, %25 çizilmiş Türk ekmeği."""
    if rng.random() < 0.75:
        p = cv2.imread(_kesit_listesi(kesit_klasoru)[rng.integers(len(_kesitler))], cv2.IMREAD_UNCHANGED)
        renk, alfa = p[..., :3].astype(np.float32), p[..., 3].astype(np.float32) / 255
        if rng.random() < 0.5:
            renk, alfa = renk[:, ::-1], alfa[:, ::-1]
        # döndür
        aci = rng.uniform(0, 360)
        h, w = alfa.shape
        s = int(np.hypot(h, w)) + 2
        M = cv2.getRotationMatrix2D((w / 2, h / 2), aci, 1.0)
        M[:, 2] += [(s - w) / 2, (s - h) / 2]
        renk = cv2.warpAffine(renk, M, (s, s))
        alfa = cv2.warpAffine(alfa, M, (s, s))
        ys, xs = np.where(alfa > 0.5)
        renk, alfa = renk[ys.min():ys.max() + 1, xs.min():xs.max() + 1], alfa[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    else:
        renk, alfa = ekmek_uret(rng, list(TURLER)[rng.integers(len(TURLER))])
    # renk / parlaklık oynat (ekmek başına)
    renk = renk * rng.uniform(0.8, 1.15) * rng.uniform(0.93, 1.07, 3)
    return np.clip(renk, 0, 255), alfa


def yigin_uret(rng, kesit_klasoru, adet=None):
    """Döndürür: (goruntu uint8 YUK x GEN, kutular [(x0, y0, x1, y1), ...])."""
    if adet is None:
        adet = int(rng.integers(6, 46))
    zemin, _ = arka_plan(rng)
    tuval = cv2.resize(zemin, (GEN, YUK)).astype(np.float32)
    sahip = np.zeros((YUK, GEN), np.int32)
    alanlar = []
    # ekmeklerin boyu: hepsinin toplam alanı karenin 'doluluk' katı olacak şekilde
    doluluk = rng.uniform(0.5, 1.5)
    boy = np.sqrt(doluluk * GEN * YUK / (0.55 * adet))
    merkezler = []
    for _ in range(adet):
        renk, alfa = _ekmek(rng, kesit_klasoru)
        o = boy * rng.uniform(0.7, 1.4) / max(alfa.shape)
        renk = cv2.resize(renk, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
        alfa = cv2.resize(alfa, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
        eh, ew = alfa.shape
        if eh < 12 or ew < 12:
            continue
        for _deneme in range(30):
            if merkezler and rng.random() < 0.7:
                # yığın: önceki bir ekmeğin hemen yanına
                my, mx = merkezler[rng.integers(len(merkezler))]
                aci, uz = rng.uniform(0, 2 * np.pi), boy * rng.uniform(0.35, 0.9)
                y, x = int(my + uz * np.sin(aci) - eh / 2), int(mx + uz * np.cos(aci) - ew / 2)
                if not (-eh // 3 <= y <= YUK - 2 * eh // 3 and -ew // 3 <= x <= GEN - 2 * ew // 3):
                    continue
            else:
                # kenardan taşabilir (fotoğrafın kenarında yarım ekmekler olur)
                y = int(rng.integers(-eh // 3, YUK - 2 * eh // 3))
                x = int(rng.integers(-ew // 3, GEN - 2 * ew // 3))
            y0, x0, y1, x1 = max(0, y), max(0, x), min(YUK, y + eh), min(GEN, x + ew)
            a = alfa[y0 - y:y1 - y, x0 - x:x1 - x]
            yeni = a > 0.5
            bolge = sahip[y0:y1, x0:x1]
            # üstüne bindiği ekmeklerin her birinin en az %30'u görünür kalmalı
            uygun = True
            for k in np.unique(bolge[yeni]):
                if k > 0 and (sahip == k).sum() - ((bolge == k) & yeni).sum() < 0.3 * alanlar[k - 1]:
                    uygun = False
                    break
            if not uygun:
                continue
            # yumuşak gölge (ekmeğin altına, biraz kayık)
            g = np.zeros((YUK, GEN), np.float32)
            g[y0:y1, x0:x1] = a
            g = cv2.GaussianBlur(np.roll(g, (int(0.05 * eh), int(0.04 * ew)), (0, 1)), (0, 0), max(2, 0.06 * eh))
            tuval *= (1 - 0.5 * g)[..., None]
            a3 = a[..., None]
            tuval[y0:y1, x0:x1] = tuval[y0:y1, x0:x1] * (1 - a3) + renk[y0 - y:y1 - y, x0 - x:x1 - x] * a3
            sahip[y0:y1, x0:x1][yeni] = len(alanlar) + 1
            alanlar.append(int(yeni.sum()))
            merkezler.append((y + eh / 2, x + ew / 2))
            break
    kutular = []
    for k in range(1, len(alanlar) + 1):
        ys, xs = np.where(sahip == k)
        if len(xs) > 60:
            kutular.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    goruntu, _ = isik_boz(rng, tuval)
    return np.clip(goruntu, 0, 255).astype(np.uint8), kutular
