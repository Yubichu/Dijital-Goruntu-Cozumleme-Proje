"""Sentetik test verisi üreticisi.

Elimizde yalnız beyaz somun fotoğrafları var. Yöntemleri başka ekmek türlerinde denemek için
bu dosya, gerçek sayısı (ve her ekmeğin maskesi) bilinen yapay tepsi görüntüleri üretir:

- Ekmekler: projenin 25 tepsi fotoğrafından (yapay zekâyla üretilmiş) kesilen somunlar (rengi / şekli / çiziği değiştirilerek)
  ve sıfırdan çizilen ekmekler (köy ekmeği, simit, pide, poğaça, baget ...).
- Arka plan: aynı fotoğraflardaki tepsi ya da yapay tahta, metal, kâğıt, koyu tepsi.
- Dizilim: ayrık, birbirine değen ya da üst üste binen (yığın).
- Işık: parlaklık, renk sıcaklığı, yandan gelen ışık, gürültü, bulanıklık.

Bu görüntüler gerçek fotoğrafların yerini tutmaz; yöntemi geniş bir çeşitlilikte denemek ve
hataları bulmak için kullanılır. Sonuçlar gerçek fırın fotoğraflarıyla yeniden doğrulanmalıdır.

Kullanım:
    from araclar.sentetik_veri import sahne_uret
    goruntu, bos, maskeler, turler, bilgi = sahne_uret(np.random.default_rng(1), tur="koy_ekmegi", adet=6)
"""

import glob
import os

import cv2
import numpy as np

KLASOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "veri", "sentetik")
GENISLIK, YUKSEKLIK = 1536, 1024          # tepsi fotoğraflarıyla aynı boyut

_somunlar = None


def _oku(dosya, bayrak=cv2.IMREAD_COLOR):
    """cv2.imread Windows'ta Türkçe karakterli yolu açamaz; dosya önce bayt olarak okunur."""
    return cv2.imdecode(np.fromfile(dosya, np.uint8), bayrak)


def _somun_parcalari():
    """Somun kesitlerini (BGR, alfa) listesi olarak yükler. Kesitler projenin 25 tepsi
    fotoğrafından (01-05'teki, yapay zekâyla üretilmiş fotoğraflar) GrabCut ile kesildi."""
    global _somunlar
    if _somunlar is None:
        _somunlar = []
        for dosya in sorted(glob.glob(os.path.join(KLASOR, "parcalar", "somun_*.png"))):
            p = _oku(dosya, cv2.IMREAD_UNCHANGED)
            _somunlar.append((p[..., :3].astype(np.float32), p[..., 3].astype(np.float32) / 255))
    return _somunlar


# ----------------------------------------------------------------------------------------------
# Yardımcılar
# ----------------------------------------------------------------------------------------------

def gurultu(rng, h, w, olcek=32, oktav=4):
    """0 ortalamalı, yaklaşık -1..1 arası, yumuşak (fraktal) gürültü."""
    toplam = np.zeros((h, w), np.float32)
    genlik = 1.0
    for _ in range(oktav):
        gh, gw = max(2, h // olcek), max(2, w // olcek)
        kucuk = rng.standard_normal((gh, gw)).astype(np.float32)
        toplam += genlik * cv2.resize(kucuk, (w, h), interpolation=cv2.INTER_CUBIC)
        olcek = max(1, olcek // 2)
        genlik *= 0.5
    return toplam / 1.9


def lab_renk(L, a, b):
    """Lab (L 0-100, a/b -128..127) rengini BGR (0-255 float) yapar."""
    lab = np.array([[[L * 255 / 100, a + 128, b + 128]]], np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0].astype(np.float32)


def _golgele(yukseklik, isik=(-0.5, -0.7, 0.9), sertlik=3.0):
    """Yükseklik haritasından basit Lambert gölgelemesi (0.35-1.15 arası çarpan)."""
    gy, gx = np.gradient(yukseklik * sertlik)
    n = np.dstack([-gx, -gy, np.ones_like(gx)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    l = np.array(isik, np.float32)
    l /= np.linalg.norm(l)
    return np.clip(0.35 + 0.8 * (n @ l), 0.35, 1.15).astype(np.float32)


def _kubbe(maske, yumusaklik=1.0):
    """Şekil maskesinden kubbe biçiminde yükseklik haritası (kenarda 0, ortada 1)."""
    u = cv2.distanceTransform((maske > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    if u.max() > 0:
        u = u / u.max()
    return np.sqrt(np.clip(1 - (1 - u) ** 2, 0, 1)) ** yumusaklik


def _yuzey(rng, maske, kabuk, ust, yukseklik, doku=0.10, isik=(-0.5, -0.7, 0.9)):
    """Kenarda 'kabuk', tepede 'ust' renkli, dokulu ve gölgeli ekmek yüzeyi."""
    h, w = maske.shape
    t = np.clip(yukseklik, 0, 1)[..., None]
    renk = kabuk * (1 - t) + ust * t
    renk = renk * (1 + doku * gurultu(rng, h, w, 24)[..., None] + 0.05 * gurultu(rng, h, w, 4)[..., None])
    olcek = 0.35 * min(h, w)              # yükseklik piksel cinsinden (kubbenin gerçek yüksekliği)
    renk = renk * _golgele(yukseklik * olcek / 3.0, isik)[..., None]
    return renk


def _dondur(renk, alfa, aci, olcek=1.0):
    """Ekmeği (renk, alfa) verilen açıyla döndürür; tuval taşmasın diye büyütür."""
    h, w = alfa.shape
    kosegen = int(np.ceil(np.hypot(h, w) * olcek)) + 4
    M = cv2.getRotationMatrix2D((w / 2, h / 2), aci, olcek)
    M[0, 2] += kosegen / 2 - w / 2
    M[1, 2] += kosegen / 2 - h / 2
    r = cv2.warpAffine(renk, M, (kosegen, kosegen), flags=cv2.INTER_LINEAR)
    a = cv2.warpAffine(alfa, M, (kosegen, kosegen), flags=cv2.INTER_LINEAR)
    ys, xs = np.where(a > 0.02)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return r[y0:y1, x0:x1], a[y0:y1, x0:x1]


def _elips_maske(h, w, pay=4):
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (w // 2, h // 2), (w // 2 - pay, h // 2 - pay), 0, 0, 360, 1, -1)
    return m


def _kenar_yumusat(maske):
    return cv2.GaussianBlur(maske, (5, 5), 0)


def _serpistir(rng, renk, alfa, adet, boy, renk_fn, yukseklik=None):
    """Susam, çörek otu, kepek gibi küçük taneleri yüzeye serpiştirir."""
    h, w = alfa.shape
    ys, xs = np.where(alfa > 0.9)
    if len(ys) == 0:
        return renk
    for _ in range(adet):
        i = rng.integers(len(ys))
        y, x = int(ys[i]), int(xs[i])
        aci = rng.uniform(0, 180)
        b = boy * rng.uniform(0.7, 1.3)
        cv2.ellipse(renk, (x, y), (max(1, int(b)), max(1, int(b * 0.45))), aci, 0, 360,
                    [float(c) for c in renk_fn(rng)], -1, cv2.LINE_AA)
    return renk


def _un_serp(rng, renk, alfa, yogunluk=0.5, tepe=None):
    """Yüzeye beyaz un lekeleri (yumuşak, tepe bölgesinde daha yoğun)."""
    h, w = alfa.shape
    g = gurultu(rng, h, w, 16, 3)
    esik = 1.0 - yogunluk
    un = np.clip((g - esik + 0.6) * 1.5, 0, 1)
    if tepe is not None:
        un = un * np.clip(tepe * 1.3, 0, 1)
    un = cv2.GaussianBlur(un, (0, 0), 1.5)[..., None] * 0.85
    beyaz = np.array([228, 232, 236], np.float32)
    return renk * (1 - un) + beyaz * un


def _kesik_ciz(rng, renk, yukseklik, noktalar, kalinlik, ic_rengi):
    """Ekmek üstünde açılmış kesik (çizik): açık renkli iç ve biraz çukur yüzey."""
    h, w = yukseklik.shape
    m = np.zeros((h, w), np.float32)
    pts = np.array(noktalar, np.int32).reshape(-1, 1, 2)
    cv2.polylines(m, [pts], False, 1.0, int(kalinlik), cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), kalinlik * 0.35 + 1)
    m = np.clip(m * 1.4, 0, 1)
    d = 1 + 0.15 * gurultu(rng, h, w, 6)[..., None]
    renk = renk * (1 - m[..., None]) + (ic_rengi * d) * m[..., None]
    return renk, yukseklik - 0.15 * m


# ----------------------------------------------------------------------------------------------
# Ekmek türleri. Her fonksiyon (renk BGR float32, alfa 0-1 float32) döndürür; ekmek dik durur
# (uzun ekseni düşey), sahneye konurken döndürülür. Boyutlar 1536 px genişlikteki tepsiye göre.
# ----------------------------------------------------------------------------------------------

def _gercek_somun(rng):
    parcalar = _somun_parcalari()
    renk, alfa = parcalar[rng.integers(len(parcalar))]
    return renk.copy(), alfa.copy()


def _renk_donustur(renk, alfa, L_carpan, L_kayma, a_hedef, b_hedef, karisim=0.8):
    """Dokuyu koruyarak ekmeğin rengini değiştirir (Lab uzayında)."""
    lab = cv2.cvtColor(np.clip(renk, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] = np.clip(lab[..., 0] * L_carpan + L_kayma, 0, 255)
    lab[..., 1] = lab[..., 1] * (1 - karisim) + (a_hedef + 128) * karisim + (lab[..., 1] - 128) * 0.3 * karisim
    lab[..., 2] = lab[..., 2] * (1 - karisim) + (b_hedef + 128) * karisim + (lab[..., 2] - 128) * 0.3 * karisim
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)


_ciziksiz_onbellek = {}


def _cizik_sil(renk, alfa):
    """Somunun üstündeki açık renkli çiziği kabuk dokusuyla kapatır (sonuç önbellekte tutulur)."""
    anahtar = (alfa.shape, float(alfa.sum()))
    if anahtar not in _ciziksiz_onbellek:
        _ciziksiz_onbellek[anahtar] = _cizik_sil_hesapla(renk, alfa)
    return _ciziksiz_onbellek[anahtar].copy()


def _cizik_sil_hesapla(renk, alfa):
    r8 = np.clip(renk, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(r8, cv2.COLOR_BGR2HSV).astype(np.float32)
    ic = alfa > 0.5
    # çizik, ekmeğin geri kalanından belirgin biçimde daha az doygun (soluk) bölge
    s_esik = np.percentile(hsv[..., 1][ic], 35)
    cizik = ((hsv[..., 1] < s_esik) & ic).astype(np.uint8) * 255
    cizik = cv2.morphologyEx(cizik, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cizik = cv2.dilate(cizik, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    cizik[~ic] = 0
    dolu = cv2.inpaint(r8, cizik, 15, cv2.INPAINT_TELEA).astype(np.float32)
    # inpaint düz bir leke bırakır: kabuğun dokusunu geri ekle
    h, w = alfa.shape
    rng = np.random.default_rng(int(alfa.sum()) % 1000)
    m = cv2.GaussianBlur(cizik.astype(np.float32) / 255, (0, 0), 3)[..., None]
    dolu = dolu * (1 + m * 0.12 * gurultu(rng, h, w, 6, 2)[..., None])
    return dolu


def beyaz_somun(rng):
    return _gercek_somun(rng)


def kepekli_somun(rng):
    renk, alfa = _gercek_somun(rng)
    renk = _renk_donustur(renk, alfa, 0.62, 5, 14, 26)
    renk = _serpistir(rng, renk, alfa, 260, 3, lambda r: lab_renk(r.uniform(25, 45), 10, 20))
    return renk, alfa


def tam_bugday(rng):
    renk, alfa = _gercek_somun(rng)
    renk = _cizik_sil(renk, alfa) if rng.random() < 0.5 else renk
    renk = _renk_donustur(renk, alfa, 0.72, 0, 16, 30)
    return renk, alfa


def cavdar(rng):
    renk, alfa = _gercek_somun(rng)
    renk = _cizik_sil(renk, alfa)
    renk = _renk_donustur(renk, alfa, 0.42, 0, 9, 13, 0.9)
    if rng.random() < 0.5:
        h, w = alfa.shape
        renk = _un_serp(rng, renk, alfa, 0.12, _kubbe(alfa))
    return renk, alfa


def ciziksiz_somun(rng):
    """Çiziği olmayan, şekli somuna benzeyen ekmek (ör. sandviç ekmeği)."""
    renk, alfa = _gercek_somun(rng)
    return _cizik_sil(renk, alfa), alfa


def koy_ekmegi(rng):
    r = int(rng.uniform(150, 200))
    h = w = 2 * r + 8
    m = _elips_maske(h, w)
    m = _kenar_yumusat(m)
    ys = _kubbe(m, 0.8)
    kabuk = lab_renk(rng.uniform(38, 50), 15, 32)
    ust = lab_renk(rng.uniform(48, 60), 14, 36)
    renk = _yuzey(rng, m, kabuk, ust, ys, 0.12)
    # artı ya da kare biçiminde kesikler
    ic = lab_renk(80, 6, 25)
    c = w // 2
    k = int(r * 0.6)
    if rng.random() < 0.5:
        for (x0, y0, x1, y1) in [(c - k, c, c + k, c), (c, c - k, c, c + k)]:
            renk, ys = _kesik_ciz(rng, renk, ys, [(x0, y0), (x1, y1)], 16, ic)
    else:
        for i in (-1, 1):
            renk, ys = _kesik_ciz(rng, renk, ys, [(c + i * k // 2, c - k), (c + i * k // 2, c + k)], 13, ic)
            renk, ys = _kesik_ciz(rng, renk, ys, [(c - k, c + i * k // 2), (c + k, c + i * k // 2)], 13, ic)
    renk = _un_serp(rng, renk, m, rng.uniform(0.05, 0.35), ys)
    return renk, m


def eksi_mayali(rng):
    rx, ry = int(rng.uniform(140, 170)), int(rng.uniform(170, 220))
    h, w = 2 * ry + 8, 2 * rx + 8
    m = _kenar_yumusat(_elips_maske(h, w))
    ys = _kubbe(m, 0.9)
    renk = _yuzey(rng, m, lab_renk(30, 16, 26), lab_renk(42, 18, 34), ys, 0.15)
    # tek kavisli 'kulak' kesiği
    pts = [(int(w * 0.45 + 30 * np.sin(t * 3)), int(h * (0.15 + 0.7 * t))) for t in np.linspace(0, 1, 12)]
    renk, ys = _kesik_ciz(rng, renk, ys, pts, 20, lab_renk(70, 10, 30))
    renk = _un_serp(rng, renk, m, 0.18, ys)
    return renk, m


def baget(rng):
    uzun, en = int(rng.uniform(520, 680)), int(rng.uniform(90, 120))
    h, w = uzun, en
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (w // 2, h // 2), (w // 2 - 3, h // 2 - 3), 0, 0, 360, 1, -1)
    # uçları sivri, gövdesi düz: elipsi dikdörtgenle birleştir
    cv2.rectangle(m, (3, int(h * 0.18)), (w - 4, int(h * 0.82)), 1, -1)
    m = _kenar_yumusat(m)
    ys = _kubbe(m, 0.8)
    renk = _yuzey(rng, m, lab_renk(52, 18, 45), lab_renk(64, 14, 48), ys, 0.10)
    ic = lab_renk(84, 2, 22)
    adet = rng.integers(4, 7)
    for i in range(adet):
        y = int(h * (0.12 + 0.76 * (i + 0.5) / adet))
        renk, ys = _kesik_ciz(rng, renk, ys, [(int(w * 0.25), y + 28), (int(w * 0.75), y - 28)], 11, ic)
    return renk, m


def simit(rng):
    R = int(rng.uniform(95, 125))
    h = w = 2 * R + 8
    m = np.zeros((h, w), np.float32)
    cv2.circle(m, (w // 2, h // 2), R, 1, -1)
    cv2.circle(m, (w // 2, h // 2), int(R * rng.uniform(0.38, 0.5)), 0, -1)
    m = _kenar_yumusat(m)
    ys = _kubbe(m, 1.0)
    renk = _yuzey(rng, m, lab_renk(35, 22, 30), lab_renk(45, 22, 38), ys, 0.08)
    renk = _serpistir(rng, renk, m, 420, 3.2, lambda r: lab_renk(r.uniform(68, 82), 4, 22))
    return renk, m


def pide(rng):
    rx, ry = int(rng.uniform(170, 210)), int(rng.uniform(250, 320))
    h, w = 2 * ry + 8, 2 * rx + 8
    m = _kenar_yumusat(_elips_maske(h, w))
    ys = _kubbe(m, 0.35) * 0.6
    # parmak çukurları (baklava deseni)
    cukur = np.zeros((h, w), np.float32)
    for y in range(40, h - 40, 42):
        for x in range(30 + (y // 42 % 2) * 21, w - 30, 42):
            cv2.ellipse(cukur, (x, y), (9, 14), 0, 0, 360, 1, -1)
    cukur = cv2.GaussianBlur(cukur, (0, 0), 4) * m
    ys = ys - 0.25 * cukur
    renk = _yuzey(rng, m, lab_renk(45, 22, 45), lab_renk(55, 20, 50), ys, 0.08)
    if rng.random() < 0.6:   # çörek otu
        renk = _serpistir(rng, renk, m, 300, 2.5, lambda r: lab_renk(r.uniform(5, 15), 0, 0))
    return renk, m


def pogaca(rng):
    r = int(rng.uniform(60, 85))
    h, w = 2 * r + 8, int(2 * r * rng.uniform(1.0, 1.25)) + 8
    m = _kenar_yumusat(_elips_maske(h, w))
    ys = _kubbe(m, 1.2)
    renk = _yuzey(rng, m, lab_renk(62, 10, 45), lab_renk(42, 25, 48), ys ** 0.7, 0.06)
    # parlak yumurta sürülmüş tepe
    parlak = np.clip(ys - 0.75, 0, 1)[..., None] * 1.6
    renk = renk + 80 * parlak
    sec = rng.random()
    if sec < 0.33:
        renk = _serpistir(rng, renk, m, 40, 2.2, lambda r: lab_renk(r.uniform(5, 15), 0, 0))
    elif sec < 0.66:
        renk = _serpistir(rng, renk, m, 40, 2.6, lambda r: lab_renk(r.uniform(70, 82), 4, 22))
    return renk, m


def tost_ekmegi(rng):
    h, w = int(rng.uniform(380, 440)), int(rng.uniform(200, 240))
    m = np.zeros((h, w), np.float32)
    cv2.rectangle(m, (4, 4), (w - 5, h - 5), 1, -1)
    m = cv2.GaussianBlur(m, (0, 0), 6)
    m = np.clip((m - 0.5) * 4 + 0.5, 0, 1)
    ys = _kubbe(m, 0.6)
    renk = _yuzey(rng, m, lab_renk(52, 18, 42), lab_renk(40, 22, 40), ys, 0.05)
    return renk, m


def orgu_corek(rng):
    uzun, en = int(rng.uniform(380, 460)), int(rng.uniform(140, 170))
    h, w = uzun, en
    m = np.zeros((h, w), np.float32)
    ys = np.zeros((h, w), np.float32)
    adet = 6
    for i in range(adet):
        cy = int(h * (0.1 + 0.8 * i / (adet - 1)))
        for taraf in (-1, 1):
            parca = np.zeros((h, w), np.float32)
            cv2.ellipse(parca, (w // 2 + taraf * int(w * 0.18), cy), (int(w * 0.30), int(h * 0.085)),
                        taraf * 35, 0, 360, 1, -1)
            yp = _kubbe(parca, 1.0)
            ys = np.maximum(ys, yp)
            m = np.maximum(m, parca)
    m = _kenar_yumusat(m)
    renk = _yuzey(rng, m, lab_renk(42, 26, 45), lab_renk(55, 22, 50), ys, 0.05)
    renk = renk + 50 * np.clip(ys - 0.7, 0, 1)[..., None]
    if rng.random() < 0.5:
        renk = _serpistir(rng, renk, m, 120, 2.6, lambda r: lab_renk(r.uniform(70, 82), 4, 22))
    return renk, m


def misir_ekmegi(rng):
    r = int(rng.uniform(140, 175))
    h = w = 2 * r + 8
    m = _kenar_yumusat(_elips_maske(h, w))
    ys = _kubbe(m, 0.5)
    renk = _yuzey(rng, m, lab_renk(55, 15, 55), lab_renk(68, 6, 62), ys, 0.14)
    # çatlaklar
    for _ in range(rng.integers(3, 7)):
        x0, y0 = rng.integers(r // 2, w - r // 2, 2)
        pts = [(int(x0 + rng.normal(0, 30) * t), int(y0 + rng.normal(0, 30) * t)) for t in range(4)]
        renk, ys = _kesik_ciz(rng, renk, ys, pts, 4, lab_renk(40, 15, 45))
    return renk, m


def bazlama(rng):
    r = int(rng.uniform(170, 210))
    h = w = 2 * r + 8
    m = _kenar_yumusat(_elips_maske(h, w))
    ys = _kubbe(m, 0.25) * 0.5
    renk = _yuzey(rng, m, lab_renk(76, 4, 22), lab_renk(80, 3, 20), ys, 0.05)
    # sacın bıraktığı kahverengi benekler
    g = gurultu(rng, h, w, 20, 3)
    benek = np.clip((g - 0.5) * 2.5, 0, 1)[..., None] * 0.7
    renk = renk * (1 - benek) + lab_renk(45, 15, 38) * benek
    return renk, m


TURLER = {
    "beyaz_somun": beyaz_somun,
    "kepekli_somun": kepekli_somun,
    "tam_bugday": tam_bugday,
    "cavdar": cavdar,
    "ciziksiz_somun": ciziksiz_somun,
    "koy_ekmegi": koy_ekmegi,
    "eksi_mayali": eksi_mayali,
    "baget": baget,
    "simit": simit,
    "pide": pide,
    "pogaca": pogaca,
    "tost_ekmegi": tost_ekmegi,
    "orgu_corek": orgu_corek,
    "misir_ekmegi": misir_ekmegi,
    "bazlama": bazlama,
}


def ekmek_uret(rng, tur):
    """Verilen türden bir ekmek: (renk, alfa), rastgele boyut ve açıyla."""
    renk, alfa = TURLER[tur](rng)
    renk = np.clip(renk, 0, 255)
    olcek = rng.uniform(0.88, 1.12)
    aci = rng.uniform(-90, 90) if rng.random() < 0.6 else rng.normal(0, 12)
    return _dondur(renk, alfa, aci, olcek)


# ----------------------------------------------------------------------------------------------
# Arka planlar
# ----------------------------------------------------------------------------------------------

def _tahta_dokusu(rng, h, w, koyu, acik):
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    bozulma = gurultu(rng, h, w, 128, 3) * 25 + gurultu(rng, h, w, 32, 2) * 4
    damar = np.sin((y + bozulma + 0.002 * x * rng.uniform(-5, 5)) * rng.uniform(0.25, 0.45))
    damar = 0.5 + 0.5 * damar
    damar = damar ** 3 * 0.6 + 0.4 * (0.5 + 0.5 * gurultu(rng, h, w, 8, 2))
    t = np.clip(damar, 0, 1)[..., None]
    return koyu * (1 - t) + acik * t


def arka_plan(rng, tur=None):
    """Boş tepsi görüntüsü (H x W x 3, float32). tur None ise rastgele seçilir."""
    turler = ["gercek_tepsi", "tahta", "tahta_koyu", "metal", "kagit", "siyah_tepsi", "hasir"]
    if tur is None:
        tur = turler[rng.integers(len(turler))]
    h, w = YUKSEKLIK, GENISLIK
    if tur == "gercek_tepsi":
        g = _oku(os.path.join(KLASOR, "bos_tepsi.jpg")).astype(np.float32)
        return g, tur     # sabit kamera: tepsi her zaman aynı yerde, aynalanmaz
    if tur in ("tahta", "tahta_koyu"):
        L = rng.uniform(45, 60) if tur == "tahta" else rng.uniform(18, 30)
        ic = _tahta_dokusu(rng, h, w, lab_renk(L - 12, 12, 25), lab_renk(L + 8, 10, 28))
    elif tur == "metal":
        L = rng.uniform(55, 78)
        ic = np.ones((h, w, 3), np.float32) * lab_renk(L, 0, -2)
        ic *= 1 + 0.04 * gurultu(rng, h, w, 64, 2)[..., None] + 0.03 * gurultu(rng, h, w, 2, 1)[..., None]
        x = np.linspace(-1, 1, w)[None, :, None]
        ic *= 1 + 0.12 * np.exp(-((x - rng.uniform(-0.5, 0.5)) ** 2) / 0.05)   # metal parlaması
    elif tur == "kagit":
        ic = np.ones((h, w, 3), np.float32) * lab_renk(rng.uniform(82, 93), 1, rng.uniform(3, 10))
        ic *= 1 + 0.03 * gurultu(rng, h, w, 16, 3)[..., None]
    elif tur == "siyah_tepsi":
        ic = np.ones((h, w, 3), np.float32) * lab_renk(rng.uniform(8, 16), 0, 0)
        ic *= 1 + 0.15 * gurultu(rng, h, w, 4, 1)[..., None]
    else:   # hasır sepet
        y = np.arange(h, dtype=np.float32)[:, None]
        x = np.arange(w, dtype=np.float32)[None, :]
        orgu = np.sin(x * 0.25) * np.sin(y * 0.25)
        t = (0.5 + 0.5 * np.sign(orgu) * np.abs(orgu) ** 0.5)[..., None]
        ic = lab_renk(45, 8, 35) * (1 - t) + lab_renk(65, 6, 40) * t
        ic = ic * (1 + 0.08 * gurultu(rng, h, w, 8, 2)[..., None])
    # tepsi çerçevesi
    cerceve = int(rng.uniform(25, 45))
    g = ic.copy()
    renk_c = ic.mean(axis=(0, 1)) * rng.uniform(0.75, 1.2)
    g[:cerceve] = g[-cerceve:] = renk_c
    g[:, :cerceve] = g[:, -cerceve:] = renk_c
    for i in range(6):   # çerçeve iç kenarında gölge
        a = 0.85 + 0.025 * i
        g[cerceve + i, cerceve:-cerceve] *= a
        g[cerceve:-cerceve, cerceve + i] *= a
    return np.clip(g, 0, 255), tur


# ----------------------------------------------------------------------------------------------
# Sahne
# ----------------------------------------------------------------------------------------------

def sahne_uret(rng, tur=None, adet=None, dizilim=None, arka=None, isik=True, karisik=False,
               bos_isik_ayni=False):
    """Bir tepsi sahnesi üretir.

    tur      : ekmek türü (TURLER'den) ya da None (rastgele). karisik=True ise her ekmek ayrı tür.
    adet     : ekmek sayısı (None: 1-12 arası rastgele)
    dizilim  : "ayrik" (birbirine değmez), "degen" (değebilir, biraz basabilir),
               "yigin" (üst üste biner, her ekmeğin en az yarısı görünür)
    arka     : arka plan türü ya da None
    isik     : True ise ışık / renk / gürültü bozulması uygulanır

    Döndürür: (goruntu uint8, bos_tepsi uint8, maskeler [her ekmeğin görünen kısmı, bool],
               turler [her ekmeğin türü], bilgi sözlüğü)
    bos_tepsi: aynı tepsinin, aynı kamera ayarıyla ama ışık bozulması OLMADAN çekilmiş hali
               (kurulum fotoğrafı). bos_isik_ayni=True ise aynı ışık bozulması ona da uygulanır.
    """
    if tur is None and not karisik:
        tur = list(TURLER)[rng.integers(len(TURLER))]
    if adet is None:
        adet = int(rng.integers(1, 13))
    if dizilim is None:
        dizilim = ["ayrik", "degen", "yigin"][rng.integers(3)]

    zemin, arka_tur = arka_plan(rng, arka)
    tuval = zemin.copy()
    h, w = YUKSEKLIK, GENISLIK
    kenar = 45
    sahip = np.zeros((h, w), np.int32)        # her pikselde en üstteki ekmeğin numarası (0: yok)
    yerlesen = []
    turler = []

    for i in range(adet):
        t = list(TURLER)[rng.integers(len(TURLER))] if karisik else tur
        for deneme in range(60):
            if deneme % 15 == 0:       # aynı ekmeği birkaç yerde dene, olmazsa yenisini üret
                renk, alfa = ekmek_uret(rng, t)
            eh, ew = alfa.shape
            if eh > h - 2 * kenar or ew > w - 2 * kenar:
                continue
            y = int(rng.integers(kenar, h - kenar - eh + 1))
            x = int(rng.integers(kenar, w - kenar - ew + 1))
            bolge = sahip[y:y + eh, x:x + ew]
            yeni = alfa > 0.5
            alan = yeni.sum()
            if dizilim == "ayrik":
                genis = cv2.dilate(yeni.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
                if (bolge[genis] > 0).any():
                    continue
            elif dizilim == "degen":
                ortak = (bolge[yeni] > 0).sum()
                if ortak > 0.06 * alan:
                    continue
                # en az bir komşuya yakın olsun ki değme durumu sık çıksın
                if yerlesen and deneme < 40:
                    genis = cv2.dilate(yeni.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
                    if not (bolge[genis] > 0).any():
                        continue
            else:  # yigin
                kapanan = {}
                for k in np.unique(bolge[yeni]):
                    if k > 0:
                        kapanan[k] = ((bolge == k) & yeni).sum()
                bozuldu = False
                for k, adet_k in kapanan.items():
                    gorunen_k = (sahip == k).sum() - adet_k
                    if gorunen_k < 0.5 * yerlesen[k - 1]:
                        bozuldu = True
                if bozuldu:
                    continue
            # gölge: ekmeğin altına, ışığın tersine kayık, yumuşak
            # (yalnız ekmeğin çevresindeki pencerede hesaplanır, hızlı olsun diye)
            p, dx, dy = 40, 10, 14
            gy0, gx0 = max(0, y - p), max(0, x - p)
            gy1, gx1 = min(h, y + eh + p), min(w, x + ew + p)
            golge = np.zeros((gy1 - gy0, gx1 - gx0), np.float32)
            oy, ox = y + dy - gy0, x + dx - gx0
            yy, xx = min(golge.shape[0], oy + eh), min(golge.shape[1], ox + ew)
            golge[oy:yy, ox:xx] = alfa[:yy - oy, :xx - ox]
            golge = cv2.GaussianBlur(golge, (0, 0), 9)
            tuval[gy0:gy1, gx0:gx1] *= (1 - 0.45 * golge)[..., None]
            a3 = alfa[..., None]
            tuval[y:y + eh, x:x + ew] = tuval[y:y + eh, x:x + ew] * (1 - a3) + renk * a3
            sahip[y:y + eh, x:x + ew][yeni] = len(yerlesen) + 1
            yerlesen.append(alan)
            turler.append(t)
            break

    maskeler = [sahip == (k + 1) for k in range(len(yerlesen))]
    # tamamen kapanmış ekmek olmasın (yığında görünür alan kontrolü yukarıda yapıldı)
    bos = zemin.copy()
    goruntu = tuval
    bilgi = {"tur": tur if not karisik else "karisik", "dizilim": dizilim, "arka": arka_tur}
    if isik:
        goruntu, ayar = isik_boz(rng, goruntu)
        bilgi["isik"] = ayar
        if bos_isik_ayni:
            bos, _ = isik_boz(np.random.default_rng(0), bos, ayar)
    goruntu = np.clip(goruntu, 0, 255).astype(np.uint8)
    bos = np.clip(bos, 0, 255).astype(np.uint8)
    return goruntu, bos, maskeler, turler, bilgi


def isik_boz(rng, g, ayar=None):
    """Işık / kamera bozulması: parlaklık, renk sıcaklığı, yandan ışık, gama, gürültü, bulanıklık."""
    h, w = g.shape[:2]
    if ayar is None:
        ayar = {
            "parlaklik": float(rng.uniform(0.6, 1.3)),
            "sicaklik": float(rng.uniform(-0.12, 0.15)),       # + sarı lamba, - soğuk ışık
            "yan": float(rng.uniform(-0.35, 0.35)),            # bir yan karanlık
            "dikey": float(rng.uniform(-0.2, 0.2)),
            "gama": float(rng.uniform(0.8, 1.3)),
            "gurultu": float(rng.uniform(0, 6)),
            "bulanik": float(rng.choice([0, 0, 0.8, 1.5])),
            "tohum": int(rng.integers(1 << 30)),
        }
    r2 = np.random.default_rng(ayar["tohum"])
    x = np.linspace(-1, 1, w)[None, :, None]
    y = np.linspace(-1, 1, h)[:, None, None]
    carpan = ayar["parlaklik"] * (1 + ayar["yan"] * x) * (1 + ayar["dikey"] * y)
    renk = np.array([1 - ayar["sicaklik"], 1.0, 1 + ayar["sicaklik"]], np.float32)
    g = g * carpan * renk
    g = 255 * (np.clip(g, 0, 255) / 255) ** ayar["gama"]
    if ayar["bulanik"] > 0:
        g = cv2.GaussianBlur(g, (0, 0), ayar["bulanik"])
    g = g + r2.normal(0, ayar["gurultu"] + 1e-6, g.shape)
    return np.clip(g, 0, 255), ayar


def jpeg(goruntu, kalite=90):
    ok, b = cv2.imencode(".jpg", goruntu, [cv2.IMWRITE_JPEG_QUALITY, kalite])
    return cv2.imdecode(b, cv2.IMREAD_COLOR)
