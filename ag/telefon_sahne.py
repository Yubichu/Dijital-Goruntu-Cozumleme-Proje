"""Telefonla çekilmiş gibi görünen yapay tepsi sahneleri (yoğunluk ağının eğitimi için).

araclar/sentetik_veri.py sahnelerinde tepsi bütün görüntüyü kaplar, kamera tam tepededir ve boş
tepsi fotoğrafı piksel piksel aynı yerdedir. Telefonla çekilen fotoğraf böyle değildir. Burada:

  - tepsi bir zeminin (fayans, tahta, örtü) üstünde durur ve görüntünün bir bölümünü kaplar,
  - kamera biraz yandan bakar (perspektif),
  - boş tepsi fotoğrafı birkaç piksel kayıktır, ışığı da farklıdır (hizalamadan sonra kalan hata),
  - parlama lekesi iki fotoğrafta farklı yerdedir (yansıma bakış açısına bağlıdır),
  - tepside kırıntı ve leke olabilir (iki fotoğrafta da vardır, ekmek değildir),
  - ekmek boyu çok değişir: tepsiyi kaplayan tek somundan küçük poğaçalara kadar,
  - sahnelerin bir bölümü boştur.

Ekmekler araclar/sentetik_veri.py'deki türlerden üretilir. Gerçek deneme fotoğrafları ve videosu
(veri/gercek) burada kullanılmaz; onlar yalnız test içindir.
"""

import cv2
import numpy as np

from araclar.sentetik_veri import TURLER, arka_plan, ekmek_uret, gurultu, isik_boz, lab_renk, _tahta_dokusu

TW, TH = 768, 512            # tepsi tuvali
CW, CH = 960, 640            # çıktı görüntüsü (3:2)
BOS_ORANI = 0.22             # boş tepsi sahnelerinin oranı


def _zemin(rng):
    """Tepsinin altındaki zemin (CH x CW x 3)."""
    secim = rng.integers(4)
    if secim <= 1:      # fayans / mermer
        renk = lab_renk(rng.uniform(45, 88), rng.uniform(-2, 4), rng.uniform(-3, 12))
        z = np.ones((CH, CW, 3), np.float32) * renk
        z *= 1 + rng.uniform(0.03, 0.12) * gurultu(rng, CH, CW, int(rng.choice([64, 128])), 4)[..., None]
        ara = int(rng.uniform(250, 700))
        ton = rng.uniform(0.35, 0.85)
        kal = int(rng.integers(2, 6))
        for x in range(int(rng.integers(0, ara)), CW, ara):
            z[:, x:x + kal] *= ton
        for y in range(int(rng.integers(0, ara)), CH, ara):
            z[y:y + kal] *= ton
    elif secim == 2:    # tahta masa
        L = rng.uniform(25, 60)
        z = _tahta_dokusu(rng, CH, CW, lab_renk(L - 10, 10, 22), lab_renk(L + 8, 9, 27))
    else:               # örtü / tezgâh
        z = np.ones((CH, CW, 3), np.float32) * lab_renk(rng.uniform(15, 92), rng.uniform(-15, 15), rng.uniform(-15, 15))
        z = z * (1 + 0.05 * gurultu(rng, CH, CW, 8, 2)[..., None])
    return np.clip(z, 0, 255)


def _tepsi(rng):
    """Boş tepsi (TH x TW x 3)."""
    if rng.random() < 0.4:
        g, _ = arka_plan(rng)
        g = cv2.resize(g, (TW, TH), interpolation=cv2.INTER_AREA)
    else:               # fırın tepsisi: koyu ya da metal, kenarı kalkık, bazen delikli
        L = rng.uniform(5, 30) if rng.random() < 0.75 else rng.uniform(45, 75)
        g = np.ones((TH, TW, 3), np.float32) * lab_renk(L, rng.uniform(-1, 2), rng.uniform(-5, 4))
        g *= 1 + 0.15 * gurultu(rng, TH, TW, 128, 3)[..., None]
        k = int(rng.uniform(22, 48))
        g[:k] *= rng.uniform(0.6, 1.3)
        g[-k:] *= rng.uniform(0.6, 1.3)
        g[k:-k, :k] *= rng.uniform(0.6, 1.3)
        g[k:-k, -k:] *= rng.uniform(0.6, 1.3)
        ton = [float(v) for v in lab_renk(min(95, L + rng.uniform(15, 45)), 0, 0)]
        cv2.rectangle(g, (k, k), (TW - k, TH - k), ton, int(rng.integers(1, 4)))
        if rng.random() < 0.5:
            delik = [float(v) for v in lab_renk(rng.uniform(50, 90), 0, 5)]
            adim = int(rng.uniform(35, 80))
            for x in range(adim, TW - adim, adim):
                for y in (k // 3, TH - k // 3):
                    cv2.ellipse(g, (x, y), (adim // 4, max(2, k // 7)), 0, 0, 360, delik, -1)
    # kırıntılar ve lekeler
    if rng.random() < 0.6:
        for _ in range(int(rng.integers(3, 40))):
            x, y = int(rng.integers(50, TW - 50)), int(rng.integers(50, TH - 50))
            renk = [float(v) for v in lab_renk(rng.uniform(35, 80), 8, 30)]
            cv2.ellipse(g, (x, y), (int(rng.integers(1, 6)), int(rng.integers(1, 5))),
                        float(rng.uniform(0, 180)), 0, 360, renk, -1)
    if rng.random() < 0.5:
        leke = np.clip(gurultu(rng, TH, TW, 48, 3) - rng.uniform(0.4, 0.9), 0, 1)[..., None]
        g = g + leke * rng.uniform(20, 90)
    return np.clip(g, 0, 255).astype(np.float32)


def _kirp(renk, alfa):
    ys, xs = np.where(alfa > 0.5)
    if len(xs) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return renk[y0:y1, x0:x1], alfa[y0:y1, x0:x1]


def _ekmekleri_koy(rng, tepsi):
    """Tepsiye ekmek yerleştirir. Döndürür: (tuval, merkezler [tepsi tuvalinde])."""
    tuval = tepsi.copy()
    sahip = np.zeros((TH, TW), np.int32)
    alanlar = []
    buyuk = rng.random() < 0.5
    hedef = int(rng.integers(1, 4)) if buyuk else int(rng.integers(1, 13))
    karisik = rng.random() < 0.25
    tur = list(TURLER)[rng.integers(len(TURLER))]
    ust = {1: 0.95, 2: 0.7, 3: 0.55}.get(hedef, 0.42)
    boy = rng.uniform(0.35 if hedef <= 3 else 0.16, ust) * (TW - 60)
    ortusme = rng.choice([0.0, 0.06, 0.35], p=[0.35, 0.35, 0.3])
    for _ in range(hedef):
        t = list(TURLER)[rng.integers(len(TURLER))] if karisik else tur
        for deneme in range(30):
            if deneme % 10 == 0:
                parca = _kirp(*ekmek_uret(rng, t))
                if parca is None:
                    continue
                renk, alfa = parca
                s = boy * rng.uniform(0.85, 1.12) / max(alfa.shape)
                s = min(s, (TH - 30) / alfa.shape[0], (TW - 30) / alfa.shape[1])
                olcu = (max(8, int(alfa.shape[1] * s)), max(8, int(alfa.shape[0] * s)))
                yontem = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
                renk = cv2.resize(renk.astype(np.float32), olcu, interpolation=yontem)
                alfa = cv2.resize(alfa.astype(np.float32), olcu, interpolation=yontem)
                # gerçek ekmek kabuğu düz değildir: kızarıklık ve doku farkı
                renk = renk * (1 + rng.uniform(0, 0.18) * gurultu(rng, *alfa.shape, 32, 4)[..., None])
                renk = np.clip(renk * rng.uniform(0.8, 1.2), 0, 255)
            eh, ew = alfa.shape
            y, x = int(rng.integers(10, TH - eh - 9)), int(rng.integers(10, TW - ew - 9))
            yeni = alfa > 0.5
            bolge = sahip[y:y + eh, x:x + ew]
            uygun = True
            for k in np.unique(bolge[yeni]):
                if k > 0 and ((sahip == k).sum() - ((bolge == k) & yeni).sum()) < (1 - ortusme) * alanlar[k - 1]:
                    uygun = False
                    break
            if not uygun:
                continue
            golge = np.zeros((TH, TW), np.float32)
            golge[y:y + eh, x:x + ew] = alfa
            dx, dy = rng.uniform(-9, 9, 2)
            golge = cv2.warpAffine(golge, np.float32([[1, 0, dx], [0, 1, dy]]), (TW, TH))
            golge = cv2.GaussianBlur(golge, (0, 0), float(rng.uniform(3, 9)))
            tuval *= (1 - rng.uniform(0.2, 0.55) * golge)[..., None]
            a = alfa[..., None]
            tuval[y:y + eh, x:x + ew] = tuval[y:y + eh, x:x + ew] * (1 - a) + renk * a
            bolge[yeni] = len(alanlar) + 1
            alanlar.append(int(yeni.sum()))
            break
    merkezler = []
    for k in range(len(alanlar)):
        ys, xs = np.where(sahip == k + 1)
        merkezler.append((float(xs.mean()), float(ys.mean())))
    return tuval, merkezler


def _parlama(rng, g):
    """Lamba yansıması: yumuşak kenarlı, parlak leke."""
    h, w = g.shape[:2]
    cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
    s = rng.uniform(0.015, 0.09) * w
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = ((xx - cx) ** 2 + ((yy - cy) * rng.uniform(0.6, 1.6)) ** 2) / (2 * s * s)
    leke = np.exp(-d) + 0.25 * np.exp(-d / 9)
    return g + (leke * rng.uniform(60, 260))[..., None]


def _cek(rng, tuval, zemin, H, parlama_var, ayar):
    """Tepsiyi H ile zemine oturtur, parlama ve ışık bozulması ekler."""
    maske = np.ones((TH, TW), np.float32)
    m = cv2.warpPerspective(maske, H, (CW, CH))
    golge = cv2.GaussianBlur(cv2.warpAffine(m, np.float32([[1, 0, 6], [0, 1, 8]]), (CW, CH)), (0, 0), 8)
    g = zemin * (1 - 0.45 * golge)[..., None]
    t = cv2.warpPerspective(tuval.astype(np.float32), H, (CW, CH), flags=cv2.INTER_AREA)
    g = g * (1 - m[..., None]) + t * m[..., None]
    if parlama_var:
        g = _parlama(rng, g)
    return isik_boz(rng, g, ayar)


def telefon_sahnesi(rng, bos_mu=None):
    """Döndürür: (goruntu uint8, bos_tepsi uint8, merkezler [(x, y)]). İkisi de CH x CW."""
    if bos_mu is None:
        bos_mu = rng.random() < BOS_ORANI
    zemin = _zemin(rng)
    tepsi = _tepsi(rng)
    dolu, merkezler = (tepsi, []) if bos_mu else _ekmekleri_koy(rng, tepsi)

    # tepsinin görüntüdeki dört köşesi: boy, yer, dönüklük, en/boy oranı ve perspektif değişir
    olcek = rng.uniform(0.45, 1.05)
    gw = CW * olcek * rng.uniform(0.8, 1.0)
    gh = CH * olcek * rng.uniform(0.8, 1.0)
    if rng.random() < 0.25:
        gw, gh = CH * olcek * rng.uniform(0.75, 1.0), CH * olcek * rng.uniform(0.75, 1.0)
    cx = CW / 2 + rng.uniform(-1, 1) * max(10, (CW - gw) / 2)
    cy = CH / 2 + rng.uniform(-1, 1) * max(10, (CH - gh) / 2)
    aci = np.deg2rad(rng.normal(0, 5))
    k = np.float32([[-gw, -gh], [gw, -gh], [gw, gh], [-gw, gh]]) / 2
    k += rng.uniform(-0.07, 0.07, (4, 2)) * [gw, gh]
    R = np.float32([[np.cos(aci), -np.sin(aci)], [np.sin(aci), np.cos(aci)]])
    hedef = np.float32(k @ R.T + [cx, cy])
    kaynak = np.float32([[0, 0], [TW, 0], [TW, TH], [0, TH]])
    H = cv2.getPerspectiveTransform(kaynak, hedef)

    # boş tepsi fotoğrafı: aynı sahne, hizalamadan sonra kalan küçük kaymayla
    kayma = rng.choice([0.0, 2.0, 6.0], p=[0.3, 0.45, 0.25])
    kose = np.float32([[0, 0], [CW, 0], [CW, CH], [0, CH]])
    K = cv2.getPerspectiveTransform(kose, np.float32(kose + rng.normal(0, kayma + 1e-6, (4, 2))))
    parlak = rng.random() < 0.6
    goruntu, ayar = _cek(rng, dolu, zemin, H, parlak, None)
    ayar_b = dict(ayar)     # aynı ortam, telefonun ışığı biraz farklı ayarlaması
    ayar_b["parlaklik"] = float(ayar["parlaklik"] * rng.uniform(0.85, 1.18))
    ayar_b["sicaklik"] = float(ayar["sicaklik"] + rng.uniform(-0.05, 0.05))
    ayar_b["tohum"] = int(rng.integers(1 << 30))
    bos, _ = _cek(rng, tepsi, zemin, H, parlak, ayar_b)
    bos = cv2.warpPerspective(bos.astype(np.float32), K, (CW, CH), borderMode=cv2.BORDER_REPLICATE)

    if merkezler:
        m = cv2.perspectiveTransform(np.float32(merkezler).reshape(-1, 1, 2), H).reshape(-1, 2)
        merkezler = [(float(x), float(y)) for x, y in m]
        if any(not (8 < x < CW - 8 and 8 < y < CH - 8) for x, y in merkezler):
            return telefon_sahnesi(rng, bos_mu)      # ortası görüntü dışında kalan ekmek sayılamaz: yeniden
    return np.clip(goruntu, 0, 255).astype(np.uint8), np.clip(bos, 0, 255).astype(np.uint8), merkezler
