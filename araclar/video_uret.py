"""Alma / geri bırakma sayacını denemek için yapay raf videoları üretir.

Tepsiye üstten bakan sabit bir kamera düşünülür. Videoda:
- müşterinin eli alttan girer, bir ekmek alıp çıkar           -> "alindi"  (+1)
- elinde ekmekle girer, ekmeği boş bir yere bırakıp çıkar     -> "birakildi" (-1)
- eli girer, hiçbir şeye dokunmadan çıkar                       -> olay yok
- bir ekmeği biraz kaydırıp çıkar                               -> olay yok
- fırıncı birkaç ekmeği birden ekler                            -> "eklendi"
- aynı anda iki ekmek alınır                                    -> "alindi" x2
Her karede ışık biraz titrer ve kamera gürültüsü eklenir.

    from araclar.video_uret import video_uret
    kareler, olaylar, bilgi = video_uret(np.random.default_rng(1), tur="simit")

olaylar: [(kare_no, "alindi"/"birakildi"/"eklendi"/"dokundu"/"kaydirdi", adet), ...]
kare_no, elin tepsiden tamamen çıktığı karedir.
"""

import cv2
import numpy as np

from araclar.sentetik_veri import arka_plan, ekmek_uret, lab_renk, TURLER

OLCEK = 0.5            # videolar 768 x 512 üretilir (hız için)


class Tepsi:
    """Tepsideki ekmekleri tutar ve kareyi çizer."""

    def __init__(self, rng, zemin, tur, karisik=False):
        self.rng = rng
        self.zemin = zemin
        self.tur = tur
        self.karisik = karisik
        self.ekmekler = []          # her biri: {"renk", "alfa", "x", "y"}
        self.h, self.w = zemin.shape[:2]

    def _yeni_ekmek(self):
        t = list(TURLER)[self.rng.integers(len(TURLER))] if self.karisik else self.tur
        renk, alfa = ekmek_uret(self.rng, t)
        renk = cv2.resize(renk, None, fx=OLCEK, fy=OLCEK, interpolation=cv2.INTER_AREA)
        alfa = cv2.resize(alfa, None, fx=OLCEK, fy=OLCEK, interpolation=cv2.INTER_AREA)
        return renk, alfa

    def bos_yer_bul(self, renk, alfa, deneme=200, aralik=8):
        """Ekmeği başka ekmeklere değmeyecek bir yere koymaya çalışır; bulamazsa None."""
        eh, ew = alfa.shape
        kenar = 24
        dolu = self.doluluk(aralik)
        for _ in range(deneme):
            if eh >= self.h - 2 * kenar or ew >= self.w - 2 * kenar:
                return None
            y = int(self.rng.integers(kenar, self.h - kenar - eh))
            x = int(self.rng.integers(kenar, self.w - kenar - ew))
            if not (dolu[y:y + eh, x:x + ew] & (alfa > 0.3)).any():
                return x, y
        return None

    def doluluk(self, aralik=0):
        m = np.zeros((self.h, self.w), np.uint8)
        for e in self.ekmekler:
            eh, ew = e["alfa"].shape
            m[e["y"]:e["y"] + eh, e["x"]:e["x"] + ew] |= (e["alfa"] > 0.3).astype(np.uint8)
        if aralik:
            m = cv2.dilate(m, np.ones((aralik, aralik), np.uint8))
        return m > 0

    def ekle(self, adet):
        eklenen = 0
        for _ in range(adet):
            renk, alfa = self._yeni_ekmek()
            yer = self.bos_yer_bul(renk, alfa)
            if yer is None:
                continue
            self.ekmekler.append({"renk": renk, "alfa": alfa, "x": yer[0], "y": yer[1]})
            eklenen += 1
        return eklenen

    def ciz(self, golge=True):
        tuval = self.zemin.copy()
        for e in self.ekmekler:
            eh, ew = e["alfa"].shape
            x, y = e["x"], e["y"]
            if golge:
                p, dx, dy = 20, 5, 7
                gy0, gx0 = max(0, y - p), max(0, x - p)
                gy1, gx1 = min(self.h, y + eh + p), min(self.w, x + ew + p)
                g = np.zeros((gy1 - gy0, gx1 - gx0), np.float32)
                oy, ox = y + dy - gy0, x + dx - gx0
                yy, xx = min(g.shape[0], oy + eh), min(g.shape[1], ox + ew)
                g[oy:yy, ox:xx] = e["alfa"][:yy - oy, :xx - ox]
                g = cv2.GaussianBlur(g, (0, 0), 5)
                tuval[gy0:gy1, gx0:gx1] *= (1 - 0.45 * g)[..., None]
            a = e["alfa"][..., None]
            tuval[y:y + eh, x:x + ew] = tuval[y:y + eh, x:x + ew] * (1 - a) + e["renk"] * a
        return tuval


def _kol_ciz(rng, tuval, uc, ten, kalinlik, golge=True, ust=False):
    """Alttan (ust=True ise üstten) uzanan bir kol ve el çizer. uc: elin tepsideki ucu (x, y)."""
    h, w = tuval.shape[:2]
    x, y = uc
    if ust:                       # üstten gelen kol: görüntüyü ters çevirip alttan çiz, geri çevir
        tuval = np.ascontiguousarray(tuval[::-1])
        y = h - 1 - y
    taban = (int(np.clip(x + rng.normal(0, 3), 0, w - 1)), h + 40)
    m = np.zeros((h, w), np.float32)
    cv2.line(m, taban, (int(x), int(y) + kalinlik // 2), 1, kalinlik, cv2.LINE_AA)
    cv2.ellipse(m, (int(x), int(y) + kalinlik // 3), (int(kalinlik * 0.75), int(kalinlik * 0.9)), 0, 0, 360, 1, -1,
                cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), 1.2)
    if golge:
        # kaydırma warpAffine ile: np.roll alt kenardaki kolu karşı kenara sarar, orada sahte gölge olurdu
        gm = cv2.GaussianBlur(cv2.warpAffine(m, np.float32([[1, 0, 8], [0, 1, 10]]), (w, h)), (0, 0), 8)
        tuval *= (1 - 0.35 * gm)[..., None]
    # kolun ortası daha açık (silindir gölgelemesi)
    sekil = cv2.GaussianBlur(m, (0, 0), kalinlik / 4)
    renk = ten[None, None, :] * (0.75 + 0.35 * sekil[..., None])
    a = m[..., None]
    tuval = tuval * (1 - a) + renk * a
    return np.ascontiguousarray(tuval[::-1]) if ust else tuval


def _hareket(rng, tepsi, hedef, ekmek_elde, ten, kalinlik, kare_sayisi, geri=False, ust=False):
    """Elin alttan (ust=True: üstten, fırıncı tarafı) hedefe gidişi (geri=True ise hedeften dışarı
    çıkışı) için kareler."""
    h = tepsi.h
    x, y = hedef
    if ust:
        y = h - 1 - y
    kareler = []
    for i in range(kare_sayisi):
        t = (i + 1) / kare_sayisi
        if geri:
            t = 1 - t
        uy = h + 60 + (y - h - 60) * (1 - (1 - t) ** 2)
        if ust:
            uy = h - 1 - uy
        ux = x + rng.normal(0, 1.5)
        tuval = tepsi.ciz()
        if ekmek_elde is not None:
            renk, alfa = ekmek_elde
            eh, ew = alfa.shape
            ex, ey = int(ux - ew / 2), int(uy - eh / 2)
            # elde taşınan ekmek (görüntünün dışına taşan kısmı kesilir)
            y0, y1 = max(0, ey), min(h, ey + eh)
            x0, x1 = max(0, ex), min(tepsi.w, ex + ew)
            if y1 > y0 and x1 > x0:
                a = alfa[y0 - ey:y1 - ey, x0 - ex:x1 - ex][..., None]
                tuval[y0:y1, x0:x1] = tuval[y0:y1, x0:x1] * (1 - a) + renk[y0 - ey:y1 - ey, x0 - ex:x1 - ex] * a
        tuval = _kol_ciz(rng, tuval, (ux, uy), ten, kalinlik, ust=ust)
        kareler.append(np.clip(tuval, 0, 255).astype(np.uint8))   # bellek: kareler uint8 tutulur
    return kareler


def video_uret(rng, tur=None, karisik=False, olay_sayisi=14, arka=None, baslangic=None, isik_titresimi=0.03,
               firinci_ust=True):
    """Yapay bir raf videosu üretir. Döndürür: (kareler [uint8], olaylar, bilgi).
    firinci_ust: fırıncının kolu görüntünün üstünden (tezgâhın arkasından) girer; müşterininki alttan."""
    if tur is None and not karisik:
        tur = list(TURLER)[rng.integers(len(TURLER))]
    zemin, arka_tur = arka_plan(rng, arka)
    zemin = cv2.resize(zemin, None, fx=OLCEK, fy=OLCEK, interpolation=cv2.INTER_AREA)
    tepsi = Tepsi(rng, zemin, tur, karisik)
    if baslangic is None:
        baslangic = int(rng.integers(5, 11))
    baslangic = tepsi.ekle(baslangic)      # sığmayanlar sayılmaz

    ten = lab_renk(rng.uniform(45, 75), rng.uniform(8, 18), rng.uniform(12, 25))
    kalinlik = int(rng.uniform(34, 46))
    ham_kareler = []
    olaylar = []
    elde_ekmek = []          # müşterinin elindeki (alınmış) ekmekler: geri bırakılabilir

    def bekle(n):
        for _ in range(n):
            ham_kareler.append(np.clip(tepsi.ciz(), 0, 255).astype(np.uint8))

    bekle(int(rng.integers(8, 14)))
    for _ in range(olay_sayisi):
        secim = rng.choice(["al", "al", "al", "birak", "dokun", "kaydir", "ekle", "iki_al"],
                           p=[0.2, 0.15, 0.1, 0.17, 0.1, 0.1, 0.08, 0.1])
        if secim == "birak" and not elde_ekmek:
            secim = "al"
        if secim in ("al", "iki_al") and not tepsi.ekmekler:
            secim = "ekle"
        hiz = int(rng.integers(5, 9))          # elin giriş / çıkış kare sayısı
        if secim in ("al", "iki_al"):
            adet = 2 if (secim == "iki_al" and len(tepsi.ekmekler) >= 2) else 1
            secilen = [tepsi.ekmekler[i] for i in rng.choice(len(tepsi.ekmekler), adet, replace=False)]
            e = secilen[0]
            hedef = (e["x"] + e["alfa"].shape[1] / 2, e["y"] + e["alfa"].shape[0] / 2)
            ham_kareler += _hareket(rng, tepsi, hedef, None, ten, kalinlik, hiz)
            tepsi.ekmekler = [x for x in tepsi.ekmekler if not any(x is s for s in secilen)]
            ham_kareler += _hareket(rng, tepsi, hedef, (e["renk"], e["alfa"]), ten, kalinlik, hiz, geri=True)
            olaylar.append((len(ham_kareler) - 1, "alindi", adet))
            for e in secilen:
                elde_ekmek.append((e["renk"], e["alfa"]))
        elif secim == "birak":
            renk, alfa = elde_ekmek.pop()
            yer = tepsi.bos_yer_bul(renk, alfa)
            if yer is None:
                elde_ekmek.append((renk, alfa))
                continue
            hedef = (yer[0] + alfa.shape[1] / 2, yer[1] + alfa.shape[0] / 2)
            ham_kareler += _hareket(rng, tepsi, hedef, (renk, alfa), ten, kalinlik, hiz)
            tepsi.ekmekler.append({"renk": renk, "alfa": alfa, "x": yer[0], "y": yer[1]})
            ham_kareler += _hareket(rng, tepsi, hedef, None, ten, kalinlik, hiz, geri=True)
            olaylar.append((len(ham_kareler) - 1, "birakildi", 1))
        elif secim == "dokun":
            hedef = (rng.uniform(80, tepsi.w - 80), rng.uniform(80, tepsi.h - 80))
            ham_kareler += _hareket(rng, tepsi, hedef, None, ten, kalinlik, hiz)
            ham_kareler += _hareket(rng, tepsi, hedef, None, ten, kalinlik, hiz, geri=True)
            olaylar.append((len(ham_kareler) - 1, "dokundu", 0))
        elif secim == "kaydir":
            if not tepsi.ekmekler:
                continue
            e = tepsi.ekmekler[rng.integers(len(tepsi.ekmekler))]
            hedef = (e["x"] + e["alfa"].shape[1] / 2, e["y"] + e["alfa"].shape[0] / 2)
            ham_kareler += _hareket(rng, tepsi, hedef, None, ten, kalinlik, hiz)
            eh, ew = e["alfa"].shape
            e["x"] = int(np.clip(e["x"] + rng.integers(-12, 13), 24, tepsi.w - ew - 24))
            e["y"] = int(np.clip(e["y"] + rng.integers(-12, 13), 24, tepsi.h - eh - 24))
            ham_kareler += _hareket(rng, tepsi, hedef, None, ten, kalinlik, hiz, geri=True)
            olaylar.append((len(ham_kareler) - 1, "kaydirdi", 0))
        else:  # fırıncı ekler: kol birkaç kez girip çıkar gibi tek seferde birkaç ekmek
            adet = int(rng.integers(3, 7))
            hedef = (tepsi.w / 2, tepsi.h / 2)
            ham_kareler += _hareket(rng, tepsi, hedef, None, ten * 0.9, kalinlik + 8, hiz, ust=firinci_ust)
            eklenen = tepsi.ekle(adet)
            ham_kareler += _hareket(rng, tepsi, hedef, None, ten * 0.9, kalinlik + 8, hiz, geri=True,
                                    ust=firinci_ust)
            if eklenen:
                olaylar.append((len(ham_kareler) - 1, "eklendi", eklenen))
        bekle(int(rng.integers(6, 16)))

    # ışık titremesi, yavaş ışık değişimi ve kamera gürültüsü
    kareler = []
    yavas = 1 + 0.08 * np.sin(np.linspace(0, rng.uniform(1, 3) * np.pi, len(ham_kareler)))
    for i, k in enumerate(ham_kareler):
        carpan = yavas[i] * (1 + rng.normal(0, isik_titresimi))
        k = k.astype(np.float32) * carpan + rng.normal(0, 2.5, k.shape)
        kareler.append(np.clip(k, 0, 255).astype(np.uint8))
    bos = np.clip(zemin, 0, 255).astype(np.uint8)
    bilgi = {"tur": tur if not karisik else "karisik", "arka": arka_tur, "baslangic": baslangic,
             "son": len(tepsi.ekmekler), "bos": bos}
    return kareler, olaylar, bilgi


def video_kaydet(kareler, yol, fps=5):
    h, w = kareler[0].shape[:2]
    yazici = cv2.VideoWriter(yol, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for k in kareler:
        yazici.write(k)
    yazici.release()
