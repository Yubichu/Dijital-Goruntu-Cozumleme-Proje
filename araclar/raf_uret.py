"""Arka arkaya birkaç sıra ekmek dizilen raf için yapay görüntü ve video üretir.

Kamera rafa önden ve yukarıdan, eğik bakar. Raf tabanı görüntüde bir yamuktur (önü geniş, arkası
dar). Raf 'şerit'lere bölünmüştür: her şeritte ekmekler arka arkaya 'sira' kadar dizilir.
Müşteri hep en öndekini alır; öndeki ekmek alınınca arkadaki görünür hale gelir.

    from araclar.raf_uret import Raf, raf_video_uret
    raf = Raf(rng, "beyaz_somun", seritler=4, siralar=4)
    raf.doluluk = [4, 2, 3, 0]            # her şeritte kaç ekmek (arkadan öne dolu)
    goruntu = raf.ciz()

Raf tabanının dört köşesi raf.koseler'dedir (ön sol, ön sağ, arka sağ, arka sol). Sayaç bu
köşelerle görüntüyü kuş bakışına çevirir (perspektif düzeltme).
"""

import cv2
import numpy as np

from araclar.sentetik_veri import TURLER, arka_plan, gurultu, lab_renk
from araclar.video_uret import _kol_ciz

GEN, YUK = 768, 512
SERIT_EN, SIRA_DERIN = 120, 120             # kuş bakışı düzlemde bir yuvanın boyu (piksel)
YUVARLAK_TURLER = ["beyaz_somun", "kepekli_somun", "tam_bugday", "cavdar", "ciziksiz_somun",
                   "koy_ekmegi", "eksi_mayali", "misir_ekmegi", "tost_ekmegi", "pogaca"]


class Raf:
    def __init__(self, rng, tur=None, seritler=4, siralar=4, arka=None):
        self.rng = rng
        self.tur = tur or YUVARLAK_TURLER[rng.integers(len(YUVARLAK_TURLER))]
        self.L, self.R = seritler, siralar
        self.Wr, self.Dr = seritler * SERIT_EN, siralar * SIRA_DERIN
        j = lambda: rng.uniform(-12, 12)
        # raf tabanının görüntüdeki köşeleri: ön sol, ön sağ, arka sağ, arka sol
        self.koseler = np.float32([[50 + j(), 490 + j()], [718 + j(), 490 + j()],
                                   [600 + j(), 200 + j()], [168 + j(), 200 + j()]])
        # kuş bakışı düzlem: x sağa, y arkadan öne (y = Dr en ön)
        self.duz = np.float32([[0, self.Dr], [self.Wr, self.Dr], [self.Wr, 0], [0, 0]])
        self.H = cv2.getPerspectiveTransform(self.duz, self.koseler)
        self.zemin = self._zemin(arka)
        self.doluluk = [self.R] * self.L
        self.parcalar = {}                    # (şerit, sıra) -> (renk, alfa)  yuva başına sabit
        self._onbellek = None

    def _zemin(self, arka):
        rng = self.rng
        # arka duvar: koyu, hafif dokulu
        duvar = lab_renk(rng.uniform(25, 45), rng.uniform(-3, 6), rng.uniform(0, 12))
        tuval = np.ones((YUK, GEN, 3), np.float32) * duvar
        tuval *= (0.85 + 0.3 * gurultu(rng, YUK, GEN, 64, 3))[..., None]
        # raf tabanı: tahta / metal dokusu, perspektifle yamuğa çevrilir
        doku, _ = arka_plan(rng, arka or ["tahta", "tahta_koyu", "metal", "kagit"][rng.integers(4)])
        doku = cv2.resize(doku, (self.Wr, self.Dr), interpolation=cv2.INTER_AREA)
        taban = cv2.warpPerspective(doku, self.H, (GEN, YUK), flags=cv2.INTER_LINEAR)
        m = np.zeros((YUK, GEN), np.float32)
        cv2.fillConvexPoly(m, self.koseler.astype(np.int32), 1.0, cv2.LINE_AA)
        # arkaya doğru biraz kararır (ışık önden gelir)
        yy = np.linspace(0, 1, YUK, dtype=np.float32)[:, None, None]
        taban *= 0.75 + 0.25 * yy
        tuval = tuval * (1 - m[..., None]) + taban * m[..., None]
        # rafın ön kenarı (dudak): tabanın önünde koyu bir şerit
        on = self.koseler[:2].astype(np.int32)
        cv2.fillConvexPoly(tuval, np.array([on[0], on[1], on[1] + [0, 22], on[0] + [0, 22]]),
                           (duvar * 1.4).tolist(), cv2.LINE_AA)
        return tuval

    # -- geometri ----------------------------------------------------------------------------
    def duz_to_img(self, x, y):
        p = cv2.perspectiveTransform(np.float32([[[x, y]]]), self.H)[0, 0]
        return float(p[0]), float(p[1])

    def yuva_merkezi(self, serit, sira):
        """sira 0 en ön. Kuş bakışı koordinatta yuvanın merkezi."""
        return (serit + 0.5) * SERIT_EN, self.Dr - (sira + 0.5) * SIRA_DERIN

    def _parca(self, serit, sira):
        anahtar = (serit, sira)
        if anahtar not in self.parcalar:
            renk, alfa = TURLER[self.tur](self.rng)
            renk = np.clip(renk, 0, 255)
            if alfa.shape[0] > alfa.shape[1]:          # uzun eksen yatay olsun
                renk, alfa = np.ascontiguousarray(np.rot90(renk)), np.ascontiguousarray(np.rot90(alfa))
            self.parcalar[anahtar] = (renk.astype(np.float32), alfa.astype(np.float32))
        return self.parcalar[anahtar]

    def ekmek_ciz(self, tuval, serit, sira, golge=True):
        cx, cy = self.yuva_merkezi(serit, sira)
        ix, iy = self.duz_to_img(cx, cy)
        sx0, _ = self.duz_to_img(cx - SERIT_EN / 2, cy)
        sx1, _ = self.duz_to_img(cx + SERIT_EN / 2, cy)
        en = 0.92 * (sx1 - sx0)                        # ekmek şeridin %92'si genişliğinde
        renk, alfa = self._parca(serit, sira)
        oran = alfa.shape[0] / alfa.shape[1]
        # eğik bakış: ekmeğin üstü ve önü birlikte görünür; kubbe yüksekliği yüzünden görüntüdeki boyu
        # yuva derinliğinden büyüktür, bu yüzden öndeki ekmek arkadakinin alt kısmını örter
        boy = en * max(oran, 0.55) * 0.95
        ew, eh = max(4, int(en)), max(4, int(boy))
        r = cv2.resize(renk, (ew, eh), interpolation=cv2.INTER_AREA)
        a = cv2.resize(alfa, (ew, eh), interpolation=cv2.INTER_AREA)
        # ekmeğin ön kenarı (tabana değdiği en ön nokta) yuvanın ön kenarına yakındır; ekmeğin
        # yüksekliği görüntüde yukarı (arkaya) doğru uzanır
        _, on_y = self.duz_to_img(cx, cy + 0.42 * SIRA_DERIN)
        x0, y0 = int(ix - ew / 2), int(on_y - eh)
        if golge:                                       # altına düşen yumuşak gölge
            g = np.zeros((YUK, GEN), np.float32)
            cv2.ellipse(g, (int(ix), int(on_y - eh * 0.2)), (int(ew * 0.5), int(eh * 0.25)), 0, 0, 360, 1, -1)
            g = cv2.GaussianBlur(g, (0, 0), 6)
            tuval *= (1 - 0.5 * g)[..., None]
        ya, yb = max(0, y0), min(YUK, y0 + eh)
        xa, xb = max(0, x0), min(GEN, x0 + ew)
        if yb > ya and xb > xa:
            aa = a[ya - y0:yb - y0, xa - x0:xb - x0][..., None]
            # yukarıdan gelen ışık: ekmeğin üst yarısı biraz daha parlak
            parlak = np.linspace(1.12, 0.88, eh, dtype=np.float32)[ya - y0:yb - y0, None, None]
            tuval[ya:yb, xa:xb] = tuval[ya:yb, xa:xb] * (1 - aa) + r[ya - y0:yb - y0, xa - x0:xb - x0] * parlak * aa
        return tuval

    def ciz(self):
        anahtar = tuple(self.doluluk)
        if self._onbellek is not None and self._onbellek[0] == anahtar:
            return self._onbellek[1].copy()
        tuval = self.zemin.copy()
        for sira in range(self.R - 1, -1, -1):          # arkadan öne: öndekiler arkadakileri örter
            for serit in range(self.L):
                # şerit arkadan öne dolu: doluluk=d ise sıra R-d ... R-1 dolu
                if sira >= self.R - self.doluluk[serit]:
                    tuval = self.ekmek_ciz(tuval, serit, sira)
        self._onbellek = (anahtar, tuval)
        return tuval.copy()

    def on_ekmek_konumu(self, serit):
        """Şeritteki en öndeki ekmeğin görüntüdeki yeri (elin uzanacağı yer)."""
        sira = self.R - self.doluluk[serit]
        return self.duz_to_img(*self.yuva_merkezi(serit, min(sira, self.R - 1)))

    def bos(self):
        return np.clip(self.zemin, 0, 255).astype(np.uint8)


def _el_kareleri(rng, raf, hedef, ten, kalinlik, n, geri=False, ust=False):
    x, y = hedef
    kareler = []
    for i in range(n):
        t = (i + 1) / n
        if geri:
            t = 1 - t
        if ust:
            uy = -60 + (y + 60) * (1 - (1 - t) ** 2)
        else:
            uy = YUK + 60 + (y - YUK - 60) * (1 - (1 - t) ** 2)
        k = _kol_ciz(rng, raf.ciz(), (x + rng.normal(0, 1.5), uy), ten, kalinlik, ust=ust)
        kareler.append(np.clip(k, 0, 255).astype(np.uint8))
    return kareler


def raf_video_uret(rng, tur=None, seritler=4, siralar=4, olay_sayisi=14, firinci_ust=True,
                   isik_titresimi=0.03):
    """Çok sıralı raf videosu. Döndürür: (kareler, olaylar, bilgi).
    olaylar: [(kare_no, 'alindi'/'birakildi'/'eklendi'/'dokundu', adet)]"""
    raf = Raf(rng, tur, seritler, siralar)
    raf.doluluk = [int(rng.integers(1, siralar + 1)) for _ in range(seritler)]
    baslangic = list(raf.doluluk)
    ten = lab_renk(rng.uniform(45, 75), rng.uniform(8, 18), rng.uniform(12, 25))
    kalinlik = int(rng.uniform(30, 40))
    ham, olaylar = [], []
    elde = 0

    def bekle(n):
        ham.extend([np.clip(raf.ciz(), 0, 255).astype(np.uint8)] * n)

    bekle(int(rng.integers(8, 14)))
    for _ in range(olay_sayisi):
        dolu = [i for i in range(seritler) if raf.doluluk[i] > 0]
        bos_yer = [i for i in range(seritler) if raf.doluluk[i] < siralar]
        secim = rng.choice(["al", "birak", "dokun", "ekle"], p=[0.55, 0.17, 0.15, 0.13])
        if secim == "birak" and (not elde or not bos_yer):
            secim = "al"
        if secim == "al" and not dolu:
            secim = "ekle"
        if secim == "ekle" and not bos_yer:
            secim = "al"
        hiz = int(rng.integers(5, 9))
        if secim == "al":
            s = dolu[rng.integers(len(dolu))]
            hedef = raf.on_ekmek_konumu(s)
            ham += _el_kareleri(rng, raf, hedef, ten, kalinlik, hiz)
            raf.doluluk[s] -= 1
            ham += _el_kareleri(rng, raf, hedef, ten, kalinlik, hiz, geri=True)
            olaylar.append((len(ham) - 1, "alindi", 1))
            elde += 1
        elif secim == "birak":
            s = bos_yer[rng.integers(len(bos_yer))]
            raf.doluluk[s] += 1
            hedef = raf.on_ekmek_konumu(s)
            raf.doluluk[s] -= 1
            ham += _el_kareleri(rng, raf, hedef, ten, kalinlik, hiz)
            raf.doluluk[s] += 1
            ham += _el_kareleri(rng, raf, hedef, ten, kalinlik, hiz, geri=True)
            olaylar.append((len(ham) - 1, "birakildi", 1))
            elde -= 1
        elif secim == "dokun":
            s = int(rng.integers(seritler))
            hedef = raf.on_ekmek_konumu(s)
            ham += _el_kareleri(rng, raf, hedef, ten, kalinlik, hiz)
            ham += _el_kareleri(rng, raf, hedef, ten, kalinlik, hiz, geri=True)
            olaylar.append((len(ham) - 1, "dokundu", 0))
        else:  # fırıncı bir şeridi tamamen doldurur
            s = bos_yer[rng.integers(len(bos_yer))]
            hedef = raf.duz_to_img(*raf.yuva_merkezi(s, siralar - 1))
            ham += _el_kareleri(rng, raf, hedef, ten * 0.9, kalinlik + 8, hiz, ust=firinci_ust)
            adet = siralar - raf.doluluk[s]
            raf.doluluk[s] = siralar
            ham += _el_kareleri(rng, raf, hedef, ten * 0.9, kalinlik + 8, hiz, geri=True, ust=firinci_ust)
            olaylar.append((len(ham) - 1, "eklendi", adet))
        bekle(int(rng.integers(6, 16)))

    kareler = []
    yavas = 1 + 0.08 * np.sin(np.linspace(0, rng.uniform(1, 3) * np.pi, len(ham)))
    for i, k in enumerate(ham):
        k = k.astype(np.float32) * yavas[i] * (1 + rng.normal(0, isik_titresimi)) + rng.normal(0, 2.5, k.shape)
        kareler.append(np.clip(k, 0, 255).astype(np.uint8))
    bilgi = {"tur": raf.tur, "seritler": seritler, "siralar": siralar, "koseler": raf.koseler.tolist(),
             "baslangic": baslangic, "son": list(raf.doluluk), "bos": raf.bos()}
    return kareler, olaylar, bilgi
