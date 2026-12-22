"""Sıkışık ekmek yığını sahneleri (7. aşamadaki modelin eğitimi için).

Tepsi sahnelerinde (sentetik_veri.py) ekmekler az ve çoğu ayrık. Gerçek hayatta ise ekmekler
rafta, sepette, tezgâhta 10-40 tane üst üste ve iç içe durur. Bu dosya böyle sahneler üretir:

- Ekmeklerin çoğu gerçek fotoğraflardan GrabCut ile kesilmiş ekmeklerdir (kesit_cikar.py; ekmek
  olmayanlar renklerinden ayıklanır), bir kısmı sentetik_veri.py'deki Türk ekmekleridir (simit, pide ...).
- Ekmekler sırayla konur; sonra konan öncekinin üstüne biner. Alttaki ekmeğin görünür kalan
  en az payı: yığında %30, kalabalıkta %35, rafta %20.
- Üç dizilim var: "yigin" (rastgele üst üste), "kalabalik" (bütün kareyi dolduran sık yığın) ve
  "raf" (raf katları; her katta önde ve arkada sıralar, arkadakiler öndekilerin arkasında kısmen
  gizli). Bazen cam yansıması eklenir (vitrin camının arkasından çekilmiş gibi).
- Etiket: her ekmeğin GÖRÜNEN kısmını saran kutu.
"""

import glob
import os

import cv2
import numpy as np

from araclar.sentetik_veri import TURLER, arka_plan, ekmek_uret, isik_boz

GEN, YUK = 960, 640
_kesitler = {}            # klasör -> kesit dosyaları


def ekmek_rengi_mi(p):
    """Kesit gerçekten ekmek mi? Open Images'ın 'Bread' etiketinde sandviç, pizza, renkli şekerli
    çörek de var. Yeşil, mavi ya da çok canlı kırmızı (domates, marul, şeker) piksel oranı %2'yi
    geçen kesitler atılır. p: BGRA kesit."""
    h, s, v = cv2.cvtColor(p[..., :3], cv2.COLOR_BGR2HSV)[p[..., 3] > 127].astype(int).T
    yabanci = ((h >= 35) & (h <= 150) & (s > 50) & (v > 40)) | (((h <= 4) | (h >= 165)) & (s > 150) & (v > 110))
    return yabanci.mean() <= 0.02


def _kesit_listesi(klasor):
    if klasor not in _kesitler:
        _kesitler[klasor] = [f for f in sorted(glob.glob(os.path.join(klasor, "*.png")))
                             if ekmek_rengi_mi(cv2.imread(f, cv2.IMREAD_UNCHANGED))]
        if not _kesitler[klasor]:
            raise ValueError("klasörde ekmek kesiti (.png) yok: " + klasor)
    return _kesitler[klasor]


def _ekmek(rng, kesit_klasoru, aci_siniri=180, secim=None):
    """(renk float32, alfa 0-1) döndürür: %75 gerçek kesit, %25 çizilmiş Türk ekmeği.
    secim verilirse hep aynı ekmek kullanılır (rafta aynı türden bir sıra için):
    bir kesit numarası (int) ya da bir Türk ekmeği türünün adı (str).
    aci_siniri < 90 ise (raf) ekmek önce uzun kenarı yatay olacak şekilde çevrilir."""
    if secim is None:
        secim = _secim(rng, kesit_klasoru)
    if isinstance(secim, str):
        renk, alfa = ekmek_uret(rng, secim)
    else:
        p = cv2.imread(_kesit_listesi(kesit_klasoru)[secim], cv2.IMREAD_UNCHANGED)
        renk, alfa = p[..., :3].astype(np.float32), p[..., 3].astype(np.float32) / 255
    if rng.random() < 0.5:
        renk, alfa = renk[:, ::-1], alfa[:, ::-1]
    # döndür
    aci = rng.uniform(-aci_siniri, aci_siniri)
    if aci_siniri < 90:
        (_, _), (w_, h_), a_ = cv2.minAreaRect(cv2.findNonZero((alfa > 0.5).astype(np.uint8)))
        aci += a_ if w_ >= h_ else a_ - 90             # uzun kenar yatay olsun
    h, w = alfa.shape
    s = int(np.hypot(h, w)) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), aci, 1.0)
    M[:, 2] += [(s - w) / 2, (s - h) / 2]
    renk = cv2.warpAffine(np.ascontiguousarray(renk), M, (s, s))
    alfa = cv2.warpAffine(np.ascontiguousarray(alfa), M, (s, s))
    ys, xs = np.where(alfa > 0.5)
    renk, alfa = renk[ys.min():ys.max() + 1, xs.min():xs.max() + 1], alfa[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    # renk / parlaklık oynat (ekmek başına); bir yanı biraz gölgede kalsın (yapıştırma gibi durmasın)
    h, w = alfa.shape
    a_ = rng.uniform(0, 2 * np.pi)
    yon = (np.linspace(-1, 1, w)[None, :] * np.cos(a_) + np.linspace(-1, 1, h)[:, None] * np.sin(a_)) / 2
    renk = renk * (rng.uniform(0.8, 1.15) * (1 + rng.uniform(0, 0.3) * yon))[..., None] * rng.uniform(0.93, 1.07, 3)
    alfa = cv2.GaussianBlur(alfa, (0, 0), 0.8)            # kenar yumuşasın
    return np.clip(renk, 0, 255), alfa


def _koy(tuval, sahip, alanlar, renk, alfa, y, x, en_az=0.3):
    """Ekmeği (y, x) köşesine koymayı dener. Altında kalan her ekmeğin en az 'en_az' kadarı
    görünür kalmıyorsa koymaz ve False döndürür."""
    eh, ew = alfa.shape
    YUK_, GEN_ = sahip.shape
    y0, x0, y1, x1 = max(0, y), max(0, x), min(YUK_, y + eh), min(GEN_, x + ew)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return False
    a = alfa[y0 - y:y1 - y, x0 - x:x1 - x]
    yeni = a > 0.5
    bolge = sahip[y0:y1, x0:x1]
    for k in np.unique(bolge[yeni]):
        if k > 0 and (sahip == k).sum() - ((bolge == k) & yeni).sum() < en_az * alanlar[k - 1]:
            return False
    # yumuşak gölge (ekmeğin altına, biraz kayık)
    g = np.zeros(sahip.shape, np.float32)
    g[y0:y1, x0:x1] = a
    g = cv2.GaussianBlur(np.roll(g, (int(0.05 * eh), int(0.04 * ew)), (0, 1)), (0, 0), max(2, 0.06 * eh))
    tuval *= (1 - 0.5 * g)[..., None]
    a3 = a[..., None]
    tuval[y0:y1, x0:x1] = tuval[y0:y1, x0:x1] * (1 - a3) + renk[y0 - y:y1 - y, x0 - x:x1 - x] * a3
    sahip[y0:y1, x0:x1][yeni] = len(alanlar) + 1
    alanlar.append(int(yeni.sum()))
    return True


def _olcekle(renk, alfa, boy):
    o = boy / max(alfa.shape)
    return (cv2.resize(renk, None, fx=o, fy=o, interpolation=cv2.INTER_AREA),
            cv2.resize(alfa, None, fx=o, fy=o, interpolation=cv2.INTER_AREA))


def _yigin_diz(rng, kesit_klasoru, tuval, sahip, alanlar, adet):
    """Rastgele üst üste yığın."""
    doluluk = rng.uniform(0.5, 1.5)
    boy = np.sqrt(doluluk * GEN * YUK / (0.55 * adet))
    merkezler = []
    for _ in range(adet):
        renk, alfa = _olcekle(*_ekmek(rng, kesit_klasoru), boy * rng.uniform(0.7, 1.4))
        eh, ew = alfa.shape
        if eh < 12 or ew < 12:
            continue
        for _deneme in range(30):
            if merkezler and rng.random() < 0.7:
                # önceki bir ekmeğin hemen yanına
                my, mx = merkezler[rng.integers(len(merkezler))]
                aci, uz = rng.uniform(0, 2 * np.pi), boy * rng.uniform(0.35, 0.9)
                y, x = int(my + uz * np.sin(aci) - eh / 2), int(mx + uz * np.cos(aci) - ew / 2)
                if not (-eh // 3 <= y <= YUK - 2 * eh // 3 and -ew // 3 <= x <= GEN - 2 * ew // 3):
                    continue
            else:
                # kenardan taşabilir (fotoğrafın kenarında yarım ekmekler olur)
                y = int(rng.integers(-eh // 3, YUK - 2 * eh // 3))
                x = int(rng.integers(-ew // 3, GEN - 2 * ew // 3))
            if _koy(tuval, sahip, alanlar, renk, alfa, y, x):
                merkezler.append((y + eh / 2, x + ew / 2))
                break


def _kalabalik_diz(rng, kesit_klasoru, tuval, sahip, alanlar):
    """Bütün kareyi dolduran sık yığın (sepet, tezgâh, vitrin yakın çekimi): zemin neredeyse hiç görünmez,
    fotoğrafın kenarlarında yarım ekmekler olur. Yaklaşık 20-70 ekmek (ızgara yukarı yuvarlanır)."""
    adet = int(rng.integers(20, 71))
    boy = np.sqrt(GEN * YUK / (0.45 * adet))
    sut = int(np.ceil(np.sqrt(adet * GEN / YUK)))
    sat = int(np.ceil(adet / sut))
    hucreler = [(i, j) for i in range(sat) for j in range(sut)]
    for k in rng.permutation(len(hucreler)):
        i, j = hucreler[k]
        renk, alfa = _olcekle(*_ekmek(rng, kesit_klasoru), boy * rng.uniform(0.75, 1.35))
        eh, ew = alfa.shape
        for _deneme in range(10):
            cy = (i + 0.5 + rng.uniform(-0.4, 0.4)) * YUK / sat
            cx = (j + 0.5 + rng.uniform(-0.4, 0.4)) * GEN / sut
            if _koy(tuval, sahip, alanlar, renk, alfa, int(cy - eh / 2), int(cx - ew / 2), en_az=0.35):
                break


def _raf_diz(rng, kesit_klasoru, tuval, sahip, alanlar, bos, turk=False):
    """Raf katları: her katta 1-3 sıra; önce en arka sıra konur, öndekiler onu kısmen örter.
    Gerçek vitrinlerdeki gibi arka sıra çoğu zaman öndekiyle aynı ekmektir, biraz yana kaymıştır,
    hemen hemen aynı yükseklikte durur ve gölgede kaldığı için biraz daha koyudur. Arka sıradaki
    bir ekmeğin yalnız %20'si görünüyor olabilir."""
    katlar = int(rng.integers(1, 5))
    kat_yuk = YUK / katlar
    raf_renk = rng.uniform(90, 220, 3)
    tavan = 0                                      # bir üstteki rafın alt kenarı: ekmek onu geçemez
    for k in range(katlar):
        taban = int((k + 1) * kat_yuk) - int(0.06 * kat_yuk)
        # raf tahtası
        tahta = raf_renk * rng.uniform(0.8, 1.0)
        tuval[taban:taban + max(4, int(0.06 * kat_yuk))] = tahta
        bos[taban:taban + max(4, int(0.06 * kat_yuk))] = tahta
        boy = kat_yuk * rng.uniform(0.5, 0.8)
        sira = int(rng.integers(1, 4))
        # bütün kat aynı ekmek
        kat_secimi = _secim(rng, kesit_klasoru, turk) if (turk or rng.random() < 0.6) else None
        for s in range(sira - 1, -1, -1):          # s=0 en öndeki sıra
            olcek = 0.92 ** s
            secim = kat_secimi or (_secim(rng, kesit_klasoru) if rng.random() < 0.6 else None)
            if isinstance(kat_secimi, str) and turk and rng.random() < 0.3:
                secim = _secim(rng, kesit_klasoru, turk)        # Türk ekmeği katında başka bir sıra
            koyu = rng.uniform(0.7, 0.95) ** s
            x = int(rng.uniform(-0.3, 0.6) * boy)
            while x < GEN - 0.3 * boy:
                if rng.random() < 0.2:                       # boş yer
                    x += int(boy * rng.uniform(0.5, 1.0))
                    continue
                renk, alfa = _olcekle(*_ekmek(rng, kesit_klasoru, 15, secim), boy * olcek * rng.uniform(0.85, 1.1))
                eh, ew = alfa.shape
                y = taban - eh - int(s * rng.uniform(0.0, 0.12) * boy) + int(rng.uniform(-0.03, 0.03) * boy)
                y = max(y, tavan + 2)
                _koy(tuval, sahip, alanlar, renk * koyu, alfa, y, x, en_az=0.2)
                x += int(ew * rng.uniform(0.7, 1.05))
        tavan = taban + max(4, int(0.06 * kat_yuk))


def _secim(rng, kesit_klasoru, turk=False):
    """Rastgele bir ekmek: %75 bir kesit numarası, %25 bir Türk ekmeği türü (turk=True: hep Türk ekmeği)."""
    if not turk and rng.random() < 0.75:
        return int(rng.integers(len(_kesit_listesi(kesit_klasoru))))
    return list(TURLER)[rng.integers(len(TURLER))]


def cam_yansimasi(rng):
    """Vitrin camı: bulanık, soluk bir yansıma ve birkaç parlak çapraz şerit.
    Döndürür: görüntüye uygulanacak fonksiyon (aynı cam boş rafa da uygulanabilsin diye)."""
    yans, _ = arka_plan(rng)
    yans = cv2.resize(yans, (GEN, YUK)).astype(np.float32)
    for _ in range(int(rng.integers(2, 7))):          # yansıyan pencere / çerçeve gibi dikdörtgenler
        x0, y0 = int(rng.integers(0, GEN)), int(rng.integers(0, YUK))
        cv2.rectangle(yans, (x0, y0), (x0 + int(rng.integers(40, 400)), y0 + int(rng.integers(40, 400))),
                      rng.uniform(0, 255, 3).tolist(), -1)
    yans = cv2.GaussianBlur(yans[:, ::-1], (0, 0), rng.uniform(3, 15))
    a = rng.uniform(0.08, 0.35)
    serit = np.zeros((YUK, GEN), np.float32)
    for _ in range(int(rng.integers(0, 4))):
        x = int(rng.integers(-GEN // 2, GEN))
        cv2.line(serit, (x, 0), (x + int(rng.integers(100, 500)), YUK), 1.0, int(rng.integers(10, 80)))
    serit = cv2.GaussianBlur(serit, (0, 0), 15) * rng.uniform(40, 120)
    return lambda goruntu: goruntu * (1 - a) + yans * a + serit[..., None]


def yigin_uret(rng, kesit_klasoru, adet=None, dizilim=None, cam=None, bos_da=False, turk=False):
    """Döndürür: (goruntu uint8 YUK x GEN, kutular [(x0, y0, x1, y1), ...]).
    dizilim: "yigin", "kalabalik" ya da "raf" (None: rastgele). cam: True/False (None: %40 olasılıkla).
    bos_da=True ise üçüncü olarak aynı yerin ekmeksiz (başka ışıkta çekilmiş) fotoğrafını da döndürür
    (klasik yöntemin denenmesi için). turk=True: rafta yalnız çizilmiş Türk ekmekleri (somun, simit ...)."""
    if dizilim is None:
        dizilim = rng.choice(["raf", "yigin", "kalabalik"], p=[0.4, 0.3, 0.3])
    if cam is None:
        cam = rng.random() < 0.4
    zemin, _ = arka_plan(rng)
    tuval = cv2.resize(zemin, (GEN, YUK)).astype(np.float32)
    sahip = np.zeros((YUK, GEN), np.int32)
    alanlar = []
    bos = tuval.copy()                       # ekmeksiz hali (raf tahtaları buna da çizilir)
    if dizilim == "raf":
        _raf_diz(rng, kesit_klasoru, tuval, sahip, alanlar, bos, turk)
    elif dizilim == "kalabalik":
        _kalabalik_diz(rng, kesit_klasoru, tuval, sahip, alanlar)
    else:
        _yigin_diz(rng, kesit_klasoru, tuval, sahip, alanlar, adet or int(rng.integers(6, 46)))
    kutular = []
    for k in range(1, len(alanlar) + 1):
        ys, xs = np.where(sahip == k)
        if len(xs) > 60:
            kutular.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    if cam:
        camla = cam_yansimasi(rng)
        tuval, bos = camla(tuval), camla(bos)
    goruntu, _ = isik_boz(rng, np.clip(tuval, 0, 255))
    goruntu = np.clip(goruntu, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:                   # düşük çözünürlüklü fotoğraf (eski telefon, internetten)
        o = rng.uniform(0.3, 0.7)
        goruntu = cv2.resize(cv2.resize(goruntu, None, fx=o, fy=o, interpolation=cv2.INTER_AREA), (GEN, YUK))
    if not bos_da:
        return goruntu, kutular
    bos, _ = isik_boz(rng, np.clip(bos, 0, 255))      # boş fotoğraf başka bir ışıkta çekilmiş
    return goruntu, kutular, np.clip(bos, 0, 255).astype(np.uint8)
