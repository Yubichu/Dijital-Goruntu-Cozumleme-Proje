"""Tüm ekmek türleri için klasik (öğrenmesiz) sayım: 6. aşama.

1-5. aşamalardaki yöntem ekmeği PARLAKLIĞINDAN buluyor (V >= 180) ve yapışık ekmekleri
üstlerindeki ÇİZİKTEN ayırıyordu. İkisi de beyaz somuna özel: kepekli, çavdar gibi koyu
ekmekler tahta kadar koyu olduğu için görünmez; köy ekmeği, simit, pide gibi ekmeklerde çizik yok.

Bu dosyadaki yöntem ekmeğin rengine ya da çiziğine bakmaz:

1. BOŞ TEPSİDEN FARK: Kamera sabit. Kurulumda boş tepsinin bir fotoğrafı çekilir. Sonraki her
   fotoğrafta boş tepsiden farklı olan yer ekmektir: ekmek ister açık ister koyu renkli olsun.
2. IŞIK EŞLEME: Kurulum fotoğrafıyla şimdiki fotoğrafın ışığı farklı olabilir (loş, sarı lamba,
   yandan ışık). Tepsinin çerçevesinde hiç ekmek olmadığı için ışık farkını oradan öğrenip boş
   tepsi fotoğrafını şimdiki ışığa getiriyoruz.
3. İKİ TÜR FARK: renk farkı (Lab renk uzayında) ve doku farkı (tahtanın deseni yerinde mi?).
   Koyu ekmek koyu tahtanın üstünde renkçe az farklıdır ama tahtanın desenini kapatır.
4. SAYMA: Her beyaz bölge (blok) için:
   - bölge düzgün, dışbükey bir şekilse (solidity yüksek) ve alanı bir ekmekten çok büyük
     değilse -> 1 ekmek
   - değilse -> alan / bir ekmeğin alanı ve şekildeki girinti (boğum) sayısından büyük olanı.
   "Bir ekmeğin alanı" ekmek türüne göre değişir (poğaça küçük, pide büyük). Kurulumda her tür
   için bir kez ölçülür: birim_alan_olc(). Bilinmiyorsa fotoğraftaki tek ekmeklerden tahmin edilir.

Sınırlamalar:
- Boş tepsi fotoğrafı gerekir ve kamera kıpırdamamalıdır.
- Üst üste binmiş ekmeklerde alttaki ekmeğin görünmeyen kısmı ölçülemez; sayım eksik çıkabilir.
- Aynı tepside farklı boyda ekmekler karışık duruyorsa "bir ekmeğin alanı" tek bir sayı olamaz;
  bu durumda yöntem zayıftır (7. aşamadaki eğitilmiş model bunun için).
"""

import cv2
import numpy as np

GENISLIK = 800          # bütün hesaplar bu genişliğe küçültülmüş görüntüde yapılır
KENAR_PAYI = 0.035      # görüntünün kenarından bu oranda şerit: tepsi çerçevesi (ekmek yok)
EN_KUCUK_ALAN = 800     # bundan küçük bölgeler gürültüdür


def kucult(goruntu):
    """Görüntüyü GENISLIK piksel genişliğe küçültür."""
    h, w = goruntu.shape[:2]
    return cv2.resize(goruntu, (GENISLIK, int(h * GENISLIK / w)), interpolation=cv2.INTER_AREA)


def kenar_seridi(h, w):
    """Görüntünün kenarındaki şerit (tepsi çerçevesi) için True/False maskesi."""
    kx, ky = int(w * KENAR_PAYI), int(h * KENAR_PAYI)
    m = np.zeros((h, w), bool)
    m[:ky] = True
    m[-ky:] = True
    m[:, :kx] = True
    m[:, -kx:] = True
    return m


# ----------------------------------------------------------------------------------------------
# 1-2. Işık eşleme
# ----------------------------------------------------------------------------------------------

def isik_esle(goruntu, bos, adim=4, tur=4):
    """Boş tepsi fotoğrafını, şimdiki fotoğrafın ışığına getirir.

    Her renk kanalı için şu model kurulur (log: logaritma):
        log(şimdiki) = a(x, y) + gama * log(boş)
    a(x, y) görüntü üzerinde yavaş değişen bir yüzey (ikinci dereceden: 1, x, y, x², y², xy).
    Böylece genel parlaklık, renk sıcaklığı, yandan gelen ışık ve kameranın ton eğrisi (gama)
    birlikte düzeltilir. Katsayılar en küçük kareler yöntemiyle bulunur.

    Başlangıçta yalnız kenar şeridi kullanılır (orada ekmek olmadığını biliyoruz). Sonra modele
    iyi uyan bütün pikseller (yani ekmek olmayan yerler) eklenip model yeniden kurulur.
    """
    g = goruntu.astype(np.float32) + 1          # log(0) olmasın diye +1
    b = bos.astype(np.float32) + 1
    h, w = g.shape[:2]

    # hız için her 'adim' pikselden birini kullan
    ys, xs = np.mgrid[0:h:adim, 0:w:adim]
    x = (xs / w * 2 - 1).ravel()                 # -1 (sol) ... +1 (sağ)
    y = (ys / h * 2 - 1).ravel()                 # -1 (üst) ... +1 (alt)
    log_g = np.log(g[::adim, ::adim].reshape(-1, 3))
    log_b = np.log(b[::adim, ::adim].reshape(-1, 3))
    ort_b = log_b.mean(axis=0)

    secili = kenar_seridi(h, w)[::adim, ::adim].ravel()
    katsayilar = []
    for _ in range(tur):
        katsayilar = []
        hata = np.zeros((len(x), 3), np.float32)
        for c in range(3):
            A = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y, log_b[:, c] - ort_b[c]], axis=1)
            k, *_ = np.linalg.lstsq(A[secili], log_g[secili, c], rcond=None)
            if not 0.6 <= k[6] <= 1.6:
                # gama saçma bir değer çıktıysa (ör. tepsi düz renkliyse gama belirlenemez)
                # gamayı 1 kabul edip yalnız ışık yüzeyini kur
                k6, *_ = np.linalg.lstsq(A[secili][:, :6], log_g[secili, c] - (log_b[secili, c] - ort_b[c]),
                                         rcond=None)
                k = np.append(k6, 1.0)
            hata[:, c] = log_g[:, c] - A @ k
            katsayilar.append(k)
        secili = np.abs(hata).max(axis=1) < 0.10    # modelle %10'dan az farklı: arka plan

    tx = np.mgrid[0:h, 0:w][1] / w * 2 - 1
    ty = np.mgrid[0:h, 0:w][0] / h * 2 - 1
    sonuc = np.zeros_like(g)
    for c in range(3):
        k = katsayilar[c]
        sonuc[..., c] = np.exp(k[0] + k[1] * tx + k[2] * ty + k[3] * tx ** 2 + k[4] * ty ** 2
                               + k[5] * tx * ty + k[6] * (np.log(b[..., c]) - ort_b[c])) - 1
    return np.clip(sonuc, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------------------------
# 3. Fark ve maske
# ----------------------------------------------------------------------------------------------

def renk_farki(goruntu, bos_eslenmis):
    """Her pikselde iki görüntünün Lab renk uzayındaki uzaklığı.
    Parlaklık (L) farkı yarı ağırlıkla sayılır: gölge yalnız parlaklığı düşürür, rengi az değiştirir."""
    a = cv2.cvtColor(cv2.GaussianBlur(goruntu, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(cv2.GaussianBlur(bos_eslenmis, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    d = a - b
    return np.sqrt((0.5 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def doku_farki(goruntu, bos_eslenmis, pencere=15):
    """Tepsinin deseni (ör. tahta damarı) yerinde mi? 15x15'lik pencerelerde iki görüntünün
    normalize çapraz ilintisi (NCC) hesaplanır: desen aynıysa NCC ~ 1, ekmek deseni kapattıysa ~ 0.
    Sonuç 1 - NCC. Tepsinin düz olduğu yerlerde (kâğıt, metal) desen yoktur, orada 0 döner."""
    a = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(bos_eslenmis, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = (pencere, pencere)
    ort_a, ort_b = cv2.blur(a, k), cv2.blur(b, k)
    var_a = cv2.blur(a * a, k) - ort_a * ort_a
    var_b = cv2.blur(b * b, k) - ort_b * ort_b
    kov = cv2.blur(a * b, k) - ort_a * ort_b
    ncc = kov / np.sqrt(np.maximum(var_a, 1e-3) * np.maximum(var_b, 1e-3))
    desenli = np.clip((np.sqrt(np.maximum(var_b, 0)) - 2.0) / 4.0, 0, 1)   # tepsi burada desenli mi?
    return np.clip(1 - ncc, 0, 2) * desenli


def _esik(degerler, en_az):
    """Boş olduğu bilinen yerdeki değerlerden eşik: ortanca + 8 * (gürbüz standart sapma)."""
    ortanca = np.median(degerler)
    mad = np.median(np.abs(degerler - ortanca)) + 1e-6     # ortanca mutlak sapma
    return max(en_az, ortanca + 8 * 1.4826 * mad)


def ekmek_maskesi(goruntu, bos_eslenmis):
    """Ekmek olan yerler 255, olmayan yerler 0. Ayrıca birleşik fark skorunu da döndürür."""
    h, w = goruntu.shape[:2]
    rf = renk_farki(goruntu, bos_eslenmis)
    df = doku_farki(goruntu, bos_eslenmis)
    serit = kenar_seridi(h, w)

    # Eşikler sabit değil: her fotoğrafta, boş olduğunu bildiğimiz kenar şeridindeki gürültüye göre
    skor = np.maximum(rf / _esik(rf[serit], 6.0), df / _esik(df[serit], 0.35))
    skor = cv2.GaussianBlur(skor, (0, 0), 2)

    # Histerezis eşikleme: skoru 1.6'yı geçen kesin yerlerden başla, onlara bağlı olup skoru
    # 0.8'i geçen yerleri de ekle (ekmeğin zayıf kenarları kopmasın, tek tük gürültü gelmesin)
    guclu = skor > 1.6
    zayif = (skor > 0.8).astype(np.uint8)
    n, etiket = cv2.connectedComponents(zayif)
    tutulan = np.unique(etiket[guclu])
    maske = np.isin(etiket, tutulan[tutulan > 0]).astype(np.uint8) * 255
    maske[serit] = 0                               # tepsi çerçevesinin üstünde ekmek olmaz

    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek, iterations=2)    # küçük noktaları sil
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek, iterations=1)   # küçük çatlakları kapa

    # Dış konturları içi dolu çizerek ekmeklerin içindeki boşlukları (un, susam, çizik) doldur
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    temiz = np.zeros_like(maske)
    konturlar = [c for c in konturlar if cv2.contourArea(c) > EN_KUCUK_ALAN]
    cv2.drawContours(temiz, konturlar, -1, 255, -1)
    return temiz, skor


# ----------------------------------------------------------------------------------------------
# 4. Sayma
# ----------------------------------------------------------------------------------------------

CEKIRDEK_ESIGI = 2.0     # alan ölçümünde yalnız farkı belirgin pikseller sayılır (bkz. bloklari_bul)


def bloklari_bul(maske, skor=None):
    """Maskedeki her ayrı beyaz bölge için alan, solidity ve kontur.
    skor verilirse alan, bölgenin içindeki 'çekirdek' piksellerden (skor > CEKIRDEK_ESIGI) ölçülür:
    ekmeğin çevresindeki yumuşak gölge maskeye girer ama farkı zayıftır, çekirdeğe girmez.
    Böylece sık dizilmiş ekmeklerin gölgeleri üst üste binince alan hesabı bozulmaz."""
    n, etiket, istatistik, _ = cv2.connectedComponentsWithStats((maske > 0).astype(np.uint8))
    cekirdek = None if skor is None else (skor > CEKIRDEK_ESIGI)
    bloklar = []
    for i in range(1, n):
        alan = istatistik[i, cv2.CC_STAT_AREA]
        if alan < EN_KUCUK_ALAN:
            continue
        if cekirdek is not None:
            x, y, w, h = istatistik[i, :4]
            parca = etiket[y:y + h, x:x + w] == i
            alan = int((cekirdek[y:y + h, x:x + w] & parca).sum())
            if alan < EN_KUCUK_ALAN // 2:
                continue
        konturlar, _ = cv2.findContours((etiket == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        kontur = max(konturlar, key=cv2.contourArea)
        # solidity: şeklin alanı / şekli saran dışbükey zarfın alanı. Tek bir ekmek (elips, daire)
        # ~1'e yakındır; iki ekmek yan yana durunca aralarındaki boğum yüzünden düşer.
        zarf_alani = cv2.contourArea(cv2.convexHull(kontur))
        solidity = cv2.contourArea(kontur) / max(zarf_alani, 1)
        bloklar.append({"no": i, "alan": int(alan), "solidity": solidity, "kontur": kontur})
    return bloklar, etiket


def girinti_say(kontur, yaricap):
    """Konturdaki derin girintiler (iki ekmeğin birleştiği boğumlar).
    convexityDefects: kontur ile dışbükey zarfı arasındaki her boşluğun derinliğini verir.
    Derinliği ekmek yarıçapının %22'sinden fazla olanlar sayılır."""
    zarf = cv2.convexHull(kontur, returnPoints=False)
    try:
        kusurlar = cv2.convexityDefects(kontur, zarf)
    except cv2.error:
        return 0
    if kusurlar is None:
        return 0
    derinlik = kusurlar.reshape(-1, 4)[:, 3] / 256.0      # OpenCV derinliği 256 ile çarpılmış verir
    return int((derinlik > 0.22 * yaricap).sum())


def birim_alan_tahmin(bloklar):
    """Kalibrasyon yoksa: fotoğraftaki tek başına duran (düzgün şekilli) ekmeklerin ortanca alanı."""
    tekler = [b["alan"] for b in bloklar if b["solidity"] > 0.93 and b["alan"] > 4000]
    if len(tekler) >= 1:
        return float(np.median(tekler))
    return None


def blok_say(blok, birim_alan):
    """Bir bloğun içinde kaç ekmek olduğu."""
    if birim_alan is None:
        # bir ekmeğin alanını bilmiyoruz: yalnız şekle bak
        if blok["solidity"] > 0.93:
            return 1
        yaricap = np.sqrt(blok["alan"] / np.pi) / 2
        return girinti_say(blok["kontur"], yaricap) // 2 + 1
    oran = blok["alan"] / birim_alan
    if blok["solidity"] > 0.93 and oran < 1.7:
        return 1
    alandan = max(1, int(round(oran)))
    # iki ekmeğin arasında iki boğum olur (üstte ve altta): girinti // 2 + 1 ekmek
    girintiden = girinti_say(blok["kontur"], np.sqrt(birim_alan / np.pi)) // 2 + 1
    return max(alandan, girintiden)


def ekmek_say(goruntu, bos, birim_alan=None, ayrinti=False):
    """Fotoğraftaki ekmekleri sayar.

    goruntu    : kameranın şimdi çektiği fotoğraf
    bos        : aynı kameranın kurulumda çektiği boş tepsi fotoğrafı
    birim_alan : bir ekmeğin 800 piksel genişlikteki görüntüdeki alanı (birim_alan_olc ile).
                 None ise fotoğraftan tahmin edilir.
    Döndürür: (sayı, çizim) ya da ayrinti=True ise (sayı, çizim, sözlük)
    """
    g = kucult(goruntu)
    b = kucult(bos)
    b_eslenmis = isik_esle(g, b)
    maske, skor = ekmek_maskesi(g, b_eslenmis)
    bloklar, etiket = bloklari_bul(maske)

    if birim_alan is None:
        birim_alan = birim_alan_tahmin(bloklar)
    if birim_alan is not None:
        bloklar = [bl for bl in bloklar if bl["alan"] >= 0.25 * birim_alan]   # ekmekten çok küçük parçalar

    toplam = 0
    cizim = g.copy()
    for bl in bloklar:
        adet = blok_say(bl, birim_alan)
        toplam += adet
        renk = (0, 200, 0) if adet == 1 else (0, 140, 255)
        cv2.drawContours(cizim, [bl["kontur"]], -1, renk, 2)
        x, y, w, h = cv2.boundingRect(bl["kontur"])
        cv2.putText(cizim, str(adet), (x + w // 2 - 8, y + h // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 3)
        cv2.putText(cizim, str(adet), (x + w // 2 - 8, y + h // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    renk, 2)
    cv2.putText(cizim, "Ekmek sayisi: " + str(toplam), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    if ayrinti:
        return toplam, cizim, {"maske": maske, "skor": skor, "bos_eslenmis": b_eslenmis,
                               "bloklar": bloklar, "birim_alan": birim_alan}
    return toplam, cizim


def birim_alan_olc(goruntu, bos, adet):
    """Kurulum: tepsiye birbirine DEĞMEYEN 'adet' tane ekmek konup çekilen fotoğraftan
    bir ekmeğin ortalama alanını ölçer. Her ekmek türü için bir kez yapılır."""
    g = kucult(goruntu)
    maske, skor = ekmek_maskesi(g, isik_esle(g, kucult(bos)))
    bloklar, _ = bloklari_bul(maske)
    return float(sum(b["alan"] for b in bloklar)) / adet
