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
3. RENK FARKI: her pikselde şimdiki fotoğrafla (ışığı eşlenmiş) boş tepsi arasındaki fark, Lab renk
   uzayında. Farkı eşikten büyük yerler ekmektir. Ekmeğin tepsiye düşen gölgesi (tepsi kararmış ama
   rengi aynı) maskeden atılır.
4. SAYMA: Her beyaz bölge (blok) için:
   - BOĞUMDAN BÖLME: birbirine değen ekmekler birleştikleri yerde konturda girinti (boğum)
     bırakır. Blok, boğumları birleştiren çizgilerden kesilerek dışbükey parçalara ayrılır.
     Bu yöntem bir ekmeğin alanını bilmeye ihtiyaç duymaz (karışık tepsilerde de çalışır).
   - Bir ekmeğin alanı biliniyorsa ayrıca alan / bir ekmeğin alanı hesaplanır (üst üste binen
     ekmeklerde boğum görünmeyebilir). Parçaların hepsi tek ekmek boyundaysa parça sayısı, değilse
     ikisinden büyük olanı alınır (blok_say).
   "Bir ekmeğin alanı" ekmek türüne göre değişir (poğaça küçük, pide büyük). Kurulumda her tür
   için bir kez ölçülür: birim_alan_olc(). Bilinmiyorsa yalnız parça sayısı kullanılır.

Sınırlamalar:
- Boş tepsi fotoğrafı gerekir ve kamera kıpırdamamalıdır.
- Üst üste binmiş ekmeklerde alttaki ekmeğin görünmeyen kısmı ölçülemez; sayım eksik çıkabilir.
- Aynı tepside farklı boyda ekmekler karışık duruyorsa "bir ekmeğin alanı" tek bir sayı olamaz;
  bu durumda yöntem zayıftır (7. aşamadaki eğitilmiş model bunun için).
"""

import os

import cv2
import numpy as np

GENISLIK = 800          # bütün hesaplar bu genişliğe küçültülmüş görüntüde yapılır
KENAR_PAYI = 0.035      # görüntünün kenarından bu oranda şerit: tepsi çerçevesi (ekmek yok)
EN_KUCUK_ALAN = 800     # bundan küçük bölgeler gürültüdür
KIRLI_TABAN = 18.0      # kenar şeridindeki bir parçanın kirlilik farkı bu değeri geçerse kirlidir
KIRLI_KAT = 2.5         # ayrıca parçaların çeyrek değerinin bu katını da geçmelidir (gürültülü görüntü)
CISIM_DERINLIK = 0.55   # şeride bu orandan derin giren şey ekmek değil, dışarıdan giren cisimdir


def kucult(goruntu):
    """Görüntüyü GENISLIK piksel genişliğe küçültür (gri ya da saydamlıklı görüntüyü 3 kanala çevirir)."""
    if goruntu.ndim == 2:
        goruntu = cv2.cvtColor(goruntu, cv2.COLOR_GRAY2BGR)
    elif goruntu.shape[2] == 4:
        goruntu = cv2.cvtColor(goruntu, cv2.COLOR_BGRA2BGR)
    h, w = goruntu.shape[:2]
    return cv2.resize(goruntu, (GENISLIK, max(1, int(h * GENISLIK / w))), interpolation=cv2.INTER_AREA)


def bos_kucult(bos, g):
    """Boş tepsi fotoğrafını küçültülmüş görüntü g ile aynı boya getirir (iki fotoğrafın
    çözünürlüğü farklı olabilir; ör. 1280x720 ve 854x480 küçültülünce 450 ve 449 satır çıkar)."""
    b = kucult(bos)
    if b.shape != g.shape:
        b = cv2.resize(b, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
    return b


HIZALA_EN_AZ = 30        # boş tepsiyi oturtmak için en az bu kadar ortak nokta gerekir


def bos_hizala(g, b):
    """Boş tepsi fotoğrafını şimdiki fotoğrafın üstüne oturtur (kamera ya da tepsi biraz oynadıysa).

    Elde tutulan telefonla çekince iki fotoğraf aynı yerden çekilmez; tepsi birkaç santim kayar,
    fark her yerde büyür. İki fotoğrafta da köşe gibi belirgin noktalar bulunur (ORB) ve eşlenir;
    eşleşmelerden yanlış olanları atan RANSAC ile bir perspektif dönüşümü (homografi) çıkarılır
    ve boş tepsi bu dönüşümle şimdiki fotoğrafa çevrilir. Ekmeğin üstündeki noktaların boş
    tepside karşılığı olmadığı için eşleşmeleri çoğunlukla tepsi ve zeminden gelir.
    g, b: kucult edilmiş, aynı boyda iki görüntü. Döndürür: (oturtulmuş boş tepsi, ortak nokta sayısı).
    Yeterli ortak nokta yoksa (çok farklı açı) boş tepsi olduğu gibi döner."""
    orb = cv2.ORB_create(4000)
    kb, db = orb.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    kg, dg = orb.detectAndCompute(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), None)
    if db is None or dg is None:
        return b, 0
    eslesme = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(db, dg)
    if len(eslesme) < HIZALA_EN_AZ:
        return b, 0
    pb = np.float32([kb[e.queryIdx].pt for e in eslesme])
    pg = np.float32([kg[e.trainIdx].pt for e in eslesme])
    H, uyan = cv2.findHomography(pb, pg, cv2.RANSAC, 4.0)
    if H is None or int(uyan.sum()) < HIZALA_EN_AZ:
        return b, 0
    h, w = g.shape[:2]
    koseler = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    if np.abs(cv2.perspectiveTransform(koseler, H) - koseler).max() < 8:
        return b, int(uyan.sum())   # kamera oynamamış (sabit kamera): çevirmek yalnız bulanıklaştırır
    oturan = cv2.warpPerspective(b, H, (w, h))
    # boş tepsi fotoğrafının dışında kalan yer bilinmiyor: orada şimdiki fotoğraf kullanılır (fark 0)
    disari = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (w, h)) == 0
    oturan[disari] = g[disari]
    return oturan, int(uyan.sum())


def goruntu_oku(yol):
    """Fotoğrafı okur; Windows'ta Türkçe karakterli yollarda da çalışır. Okunamazsa None."""
    try:
        veri = np.fromfile(yol, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(veri, cv2.IMREAD_COLOR) if veri.size else None


def goruntu_yaz(yol, goruntu, ayar=()):
    """Fotoğrafı yazar (Türkçe karakterli yollarda da). Başarılıysa True."""
    uzanti = os.path.splitext(yol)[1] or ".jpg"
    tamam, veri = cv2.imencode(uzanti, goruntu, list(ayar))
    if not tamam:
        return False
    try:
        veri.tofile(yol)
    except OSError:
        return False
    return True


def kenar_seridi(h, w):
    """Görüntünün kenarındaki şerit (tepsi çerçevesi) için True/False maskesi."""
    kx, ky = int(w * KENAR_PAYI), int(h * KENAR_PAYI)
    m = np.zeros((h, w), bool)
    m[:ky] = True
    m[h - ky:] = True
    m[:, :kx] = True
    m[:, w - kx:] = True
    return m


def serit_parcalari(h, w):
    """Kenar şeridini 50 parçaya böler (üst 16, alt 16, sol 9, sağ 9).
    Her pikselde parça numarası (0-49), şerit dışında -1. Şerit kalınlığı kenar_seridi ile aynı.
    Parçalar, şeridin yalnız bir bölümünü kirleten cismi öbür parçalardan ayırmak için."""
    kx, ky = int(w * KENAR_PAYI), int(h * KENAR_PAYI)
    p = np.full((h, w), -1, np.int16)
    xs = np.linspace(0, w, 17).astype(int)             # üst ve alt: 16 parça
    if ky > 0:
        for i in range(16):
            p[:ky, xs[i]:xs[i + 1]] = i
            p[-ky:, xs[i]:xs[i + 1]] = 16 + i
    ys = np.linspace(ky, h - ky, 10).astype(int)      # sol ve sağ: 9 parça (köşeler üstte/altta)
    if kx > 0:
        for i in range(9):
            p[ys[i]:ys[i + 1], :kx] = 32 + i
            p[ys[i]:ys[i + 1], -kx:] = 41 + i
    return p


def kirli_serit(rf):
    """Kenar şeridinin hangi parçalarına dışarıdan cisim girmiş: True/False piksel maskesi.
    Her parçanın farkının %99'luk değeri p. Temiz karede p en çok 17, şişede 72, kolda 38 olur.
    p hem KIRLI_TABAN'ı hem de 50 parçanın çeyrek değerinin KIRLI_KAT katını geçerse parça kirlidir:
    görüntünün tamamı gürültülüyse bütün parçalar birlikte yükselir, hiçbiri kirli sayılmaz."""
    h, w = rf.shape
    parca = serit_parcalari(h, w)
    serit = parca >= 0
    if not serit.any():
        return np.zeros((h, w), bool)
    p = {i: float(np.percentile(rf[parca == i], 99)) for i in np.unique(parca[serit])}
    esik = max(KIRLI_TABAN, KIRLI_KAT * float(np.percentile(list(p.values()), 25)))
    return np.isin(parca, [i for i, deger in p.items() if deger > esik])


def _serit_derinligi(h, w):
    """Kenar şeridinde derinlik: iç sınırda 0, görüntünün en dışında 1 (şeridin içinde kalan yerde 0)."""
    kx, ky = max(1, int(w * KENAR_PAYI)), max(1, int(h * KENAR_PAYI))
    y, x = np.mgrid[0:h, 0:w]
    return np.clip(1 - np.minimum(np.minimum(x, w - 1 - x) / kx, np.minimum(y, h - 1 - y) / ky), 0, 1)


# ----------------------------------------------------------------------------------------------
# 1-2. Işık eşleme
# ----------------------------------------------------------------------------------------------

def isik_esle(goruntu, bos, adim=4, tur=4, kenar_bos=True, kirli=None):
    """Boş tepsi fotoğrafını, şimdiki fotoğrafın ışığına getirir.

    Her renk kanalı için şu model kurulur (log: logaritma):
        log(şimdiki) = a(x, y) + gama * log(boş)
    a(x, y) görüntü üzerinde yavaş değişen bir yüzey (ikinci dereceden: 1, x, y, x², y², xy).
    Böylece genel parlaklık, renk sıcaklığı, yandan gelen ışık ve kameranın ton eğrisi (gama)
    birlikte düzeltilir. Katsayılar en küçük kareler yöntemiyle bulunur.

    Başlangıçta yalnız kenar şeridi kullanılır (orada ekmek olmadığını biliyoruz). Sonra modele
    iyi uyan bütün pikseller (yani ekmek olmayan yerler) eklenip model yeniden kurulur.

    kenar_bos=False (raf, vitrin: kenarda da ekmek olabilir): bütün piksellerden başlanır ve her
    turda modele en iyi uyan %30'luk kısım (arka plan olması en olası yerler) tutulur.
    kirli: kenar şeridinde cisim olan pikseller. Verilirse ilk tur o pikseller olmadan kurulur;
    verilmezse sonuç eskisiyle aynıdır.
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
    if kirli is not None:
        temiz = ~kirli[::adim, ::adim].ravel()
        if (secili & temiz).any():           # bütün şerit kirlenmişse eski seçimde kal
            secili &= temiz
    if not kenar_bos:
        secili = np.ones_like(secili)
        tur += 2
    katsayilar = []
    for t in range(tur):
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
        sapma = np.abs(hata).max(axis=1)
        if kenar_bos or t == tur - 2:
            yeni = sapma < 0.10                      # modelle %10'dan az farklı: arka plan
        else:
            yeni = sapma < np.percentile(sapma, 30)
        if yeni.sum() >= 7:                          # 7 katsayı var; daha az pikselle model kurulamaz
            secili = yeni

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


def _esik(degerler, en_az):
    """Boş olduğu bilinen yerdeki farklardan eşik: oradaki farkların %99'u bu değerin 1.5'te birinin
    altında kalır. Yani boş tepside görülen en büyük farkların bir buçuk katı (ışık eşlemenin artık
    hatası ve kamera gürültüsü bundan küçüktür). Çok temiz fotoğrafta eşik en az 'en_az' olur."""
    return max(en_az, 1.5 * np.percentile(degerler, 99))


def golge_maskesi(goruntu, bos_eslenmis):
    """Ekmeğin tepsiye düşen gölgesi: tepsi KARARMIŞ ama rengi (kanalların oranı) değişmemiş.
    Her kanal için oran = şimdiki / boş tepsi. Gölgede üç kanalın oranı da aynıdır (ör. hepsi 0.7);
    ekmek ise tepsinin rengini değiştirir (kanalların oranı farklılaşır)."""
    oran = (cv2.GaussianBlur(goruntu, (5, 5), 0).astype(np.float32) + 4) / \
           (cv2.GaussianBlur(bos_eslenmis, (5, 5), 0).astype(np.float32) + 4)
    ortalama = oran.mean(axis=2)
    renk_degisimi = np.abs(oran / ortalama[..., None] - 1).max(axis=2)
    return (ortalama < 0.95) & (renk_degisimi < 0.06)


def _doldur(maske):
    """Dış konturları içi dolu çizer: ekmeklerin içindeki boşluklar (un, susam, çizik) dolar,
    EN_KUCUK_ALAN'dan küçük parçalar atılır."""
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    temiz = np.zeros_like(maske)
    cv2.drawContours(temiz, [c for c in konturlar if cv2.contourArea(c) > EN_KUCUK_ALAN], -1, 255, -1)
    return temiz


def _serit_esigi(rf, serit, kirli=None):
    """Kenar şeridinden eşik; kirli verilirse yalnız temiz piksellerden öğrenilir."""
    secili = serit if kirli is None else (serit & ~kirli)
    if not secili.any():
        secili = serit                            # temiz piksel kalmadıysa eski yola dön
    return _esik(rf[secili], 6.0)


def ekmek_maskesi(goruntu, bos_eslenmis, kenar_bos=True, kirli=None):
    """Ekmek olan yerler 255, olmayan yerler 0. Ayrıca skoru (renk farkı / eşik) da döndürür.
    kenar_bos=False ise eşikler kenar şeridi yerine boş fotoğrafa en çok benzeyen %30'luk
    kısımdan öğrenilir ve kenar şeridi silinmez. kirli verilirse eşik yalnız şeridin temiz
    pikselinden öğrenilir; verilmezse sonuç eskisiyle aynıdır."""
    h, w = goruntu.shape[:2]
    rf = renk_farki(goruntu, bos_eslenmis)
    serit = kenar_seridi(h, w)
    if not kenar_bos:
        serit = rf <= np.percentile(rf, 30)
        kirli = None

    # Eşikler sabit değil: her fotoğrafta, boş olduğunu bildiğimiz kenar şeridindeki gürültüye göre
    skor = rf / _serit_esigi(rf, serit, kirli)   # 1'den büyükse eşiği geçmiş
    skor = cv2.GaussianBlur(skor, (0, 0), 2)

    # Histerezis eşikleme: skoru 1.6'yı geçen kesin yerlerden başla, onlara bağlı olup skoru
    # 0.8'i geçen yerleri de ekle (ekmeğin zayıf kenarları kopmasın, tek tük gürültü gelmesin)
    guclu = skor > 1.6
    zayif = (skor > 0.8).astype(np.uint8)
    n, etiket = cv2.connectedComponents(zayif)
    tutulan = np.unique(etiket[guclu])
    maske = np.isin(etiket, tutulan[tutulan > 0]).astype(np.uint8) * 255
    if kenar_bos:
        maske[serit] = 0                           # tepsi çerçevesinin üstünde ekmek olmaz

    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek, iterations=2)    # küçük noktaları sil
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek, iterations=1)   # küçük çatlakları kapa

    maske = _doldur(maske)

    # Gölgeyi at: yan yana duran ekmeklerin arası gölgeyle dolunca maske tek parça olur ve ekmekleri
    # ayıran boğumlar kaybolur. Farkı çok güçlü (skor >= 4) pikseller kesin ekmektir, onlara dokunulmaz.
    maske[golge_maskesi(goruntu, bos_eslenmis) & (skor < 4)] = 0
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek, iterations=2)   # kopan ince parçaları sil
    return _doldur(maske), skor


def _cisim_parcasi(bolge, giren, derinlik):
    """Şeride derin giren bölgenin yalnız cisme ait kısmı.
    Cisim (kol, şişe) bir ekmeğe değiyorsa ya da ekmek görüntünün kenarına dayanıyorsa bölge
    ekmeklerle birlikte tek parçadır. Bütün bölgeyi silmek tepsideki bütün ekmekleri siler;
    bu yüzden bölge boğumlarından parçalara ayrılır ve yalnız şeride derin giren kısma
    değen parçalar silinir. (Maske şeridin içini içermez; şeritteki kısım 'giren'dedir.)"""
    parcalar = bogumdan_bol(bolge.astype(np.uint8))
    sonuc = np.zeros(bolge.shape, bool)
    n, giris = cv2.connectedComponents(giren.astype(np.uint8))
    cekirdek = np.ones((7, 7), np.uint8)
    for j in range(1, n):
        g = giris == j
        if np.percentile(derinlik[g], 98) <= CISIM_DERINLIK:
            continue                           # sığ giriş: kenara taşan ekmek
        komsu = cv2.dilate(g.astype(np.uint8), cekirdek) > 0
        for parca in parcalar:
            if (komsu & (parca > 0)).any():
                sonuc |= parca > 0
    if not sonuc.any():                        # bağ bulunamadıysa eski davranış: bütün bölge
        sonuc = bolge.copy()
    return sonuc


def temiz_maske(goruntu, bos):
    """Şeride girmiş cismi ayıklayarak ekmek maskesi (ikisi de kucult edilmiş görüntü).

    Şerit 50 parçaya bölünür; farkı temiz parçalardan sıçrayan parça kirlidir. Işık eşleme ve
    maske, kirli parçalar kullanılmadan yeniden kurulur (cisim ışık eşlemesini kaydırmasın).
    Şeride derin giren bir cisim bulunmazsa sonuç isik_esle + ekmek_maskesi ile birebir aynıdır.
    Döndürür: maske, skor, bos_eslenmis, yabanci, kirli_oran, esik.

    yabanci: maskenin dışarıdan giren cisme ait parçası. Tepsinin kenarına taşan ekmek de şeridi
    kirletir ama sığ girer (ölçülen en çok 0,43); şişe ve kol derin girer (0,64 - 1,00). Şeride
    CISIM_DERINLIK'ten derin giren bağlı bölge cisimdir. Cisim bir ekmeğe değiyorsa ikisi tek
    bölgedir; o zaman bölge boğumlarından bölünür ve yalnız cismin parçası silinir (_cisim_parcasi).
    Yalnız maske > 0 pikselleri döner."""
    h, w = goruntu.shape[:2]
    serit = kenar_seridi(h, w)
    yabanci = np.zeros((h, w), bool)
    b_eslenmis = ilk_eslenmis = isik_esle(goruntu, bos)
    kirli = kirli_serit(renk_farki(goruntu, b_eslenmis))
    cisim_var = False
    if kirli.any():
        # cisim ışık eşlemesini de kaydırmış olabilir: temiz parçalarla yeniden eşle
        b_eslenmis = isik_esle(goruntu, bos, kirli=kirli)
        kirli = kirli | kirli_serit(renk_farki(goruntu, b_eslenmis))
        maske, skor = ekmek_maskesi(goruntu, b_eslenmis, kirli=kirli)
        giren = kirli & (skor > 1)               # şeritte cismin (ya da taşan ekmeğin) kendisi
        # 3x3 genişletme: maske ile şerit arasında morfolojiden kalan boşluk bağlantıyı koparmasın
        bag = cv2.dilate(((maske > 0) | giren).astype(np.uint8), np.ones((3, 3), np.uint8))
        _, etiket = cv2.connectedComponents(bag)
        derinlik = _serit_derinligi(h, w)
        for i in np.unique(etiket[giren]):
            if np.percentile(derinlik[giren & (etiket == i)], 98) > CISIM_DERINLIK:
                cisim_var = True
                yabanci |= _cisim_parcasi((maske > 0) & (etiket == i), giren, derinlik)
    if not cisim_var:                            # cisim yok: ilk eşleme ve bütün şerit kullanılır
        b_eslenmis, kirli = ilk_eslenmis, np.zeros((h, w), bool)
        maske, skor = ekmek_maskesi(goruntu, b_eslenmis)
    return {"maske": maske, "skor": skor, "bos_eslenmis": b_eslenmis, "yabanci": yabanci,
            "kirli_oran": float(kirli.sum()) / max(int(serit.sum()), 1),
            "esik": float(_serit_esigi(renk_farki(goruntu, b_eslenmis), serit, kirli))}


# ----------------------------------------------------------------------------------------------
# 4. Sayma
# ----------------------------------------------------------------------------------------------

def bloklari_bul(maske):
    """Maskedeki her ayrı beyaz bölge için alan, solidity ve kontur."""
    n, etiket, istatistik, _ = cv2.connectedComponentsWithStats((maske > 0).astype(np.uint8))
    bloklar = []
    for i in range(1, n):
        alan = istatistik[i, cv2.CC_STAT_AREA]
        if alan < EN_KUCUK_ALAN:
            continue
        konturlar, _ = cv2.findContours((etiket == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        kontur = max(konturlar, key=cv2.contourArea)
        # solidity: şeklin alanı / şekli saran dışbükey zarfın alanı. Tek bir ekmek (elips, daire)
        # ~1'e yakındır; iki ekmek yan yana durunca aralarındaki boğum yüzünden düşer.
        zarf_alani = cv2.contourArea(cv2.convexHull(kontur))
        solidity = cv2.contourArea(kontur) / max(zarf_alani, 1)
        bloklar.append({"no": i, "alan": int(alan), "solidity": solidity, "kontur": kontur})
    return bloklar, etiket


def _girintiler(kontur, esik):
    """Konturun dışbükey zarfından içeri doğru 'esik' pikselden derin girintiler: (kontur sırası, derinlik)."""
    zarf = cv2.convexHull(kontur, returnPoints=False)
    try:
        kusurlar = cv2.convexityDefects(kontur, zarf)
    except cv2.error:
        return []
    if kusurlar is None:
        return []
    # OpenCV derinliği 256 ile çarpılmış verir
    return [(int(f), d / 256.0) for _, _, f, d in kusurlar.reshape(-1, 4) if d / 256.0 > esik]


def bogumdan_bol(blok, derinlik=0):
    """Birbirine değen ekmekleri BOĞUMLARINDAN ayırır; dışbükey parçaların listesini döndürür.

    İki ekmek yan yana durunca birleştikleri yerde konturda iki girinti (boğum) oluşur.
    Bu iki boğumu birleştiren çizgi boyunca blok kesilir. Tek boğum varsa (ör. ekmekler biraz
    üst üste binmiş) boğumdan konturun karşı tarafındaki en yakın noktaya kesilir.
    Her parça için aynı işlem, derin girinti kalmayana kadar tekrarlanır.

    Bir girinti şu ikisinden de derinse 'derin' sayılır:
      - bloğun boyunun (alanın karekökünün) %8'i
      - bloğun kalınlığının (uzaklık dönüşümünün en büyük değeri, yani bloğa sığan en büyük
        dairenin yarıçapı) %45'i. Örgü çörek gibi kendi şeklinde sığ boğumları olan ekmekler bölünmesin.
    blok: tek parçalı 0/1 maske (uint8).
    """
    konturlar, _ = cv2.findContours(blok, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not konturlar or derinlik > 12:
        return [blok]
    kontur = max(konturlar, key=cv2.contourArea)
    alan = cv2.contourArea(kontur)
    kalinlik = cv2.distanceTransform(np.pad(blok, 1), cv2.DIST_L2, 5).max()
    girintiler = _girintiler(kontur, max(0.08 * np.sqrt(alan), 0.45 * kalinlik))
    if not girintiler:
        return [blok]

    noktalar = kontur.reshape(-1, 2).astype(np.float32)
    n = len(noktalar)
    sira = np.arange(n)
    en_iyi = None                              # (puan, nokta1, nokta2): puan küçükse iyi kesik
    for i, (a, da) in enumerate(girintiler):
        # 1) başka bir boğumla eşleştir: kısa ve iki tarafı da derin olan kesik iyidir
        for b, db in girintiler[i + 1:]:
            if min(abs(a - b), n - abs(a - b)) < 0.15 * n:
                continue                       # kontur boyunca çok yakın iki girinti: aynı boğum
            puan = np.linalg.norm(noktalar[a] - noktalar[b]) / (da + db)
            if puan < 2.5 and (en_iyi is None or puan < en_iyi[0]):
                en_iyi = (puan, a, b)
        # 2) tek boğum: konturun karşı tarafındaki en yakın nokta
        yay = np.minimum(np.abs(sira - a), n - np.abs(sira - a))
        uzaklik = np.linalg.norm(noktalar - noktalar[a], axis=1)
        uzaklik[yay < 0.2 * n] = np.inf
        b = int(np.argmin(uzaklik))
        puan = uzaklik[b] / (2 * da)
        if puan < 1.6 and (en_iyi is None or puan < en_iyi[0]):
            en_iyi = (puan, a, b)
    if en_iyi is None:
        return [blok]

    kesik = blok.copy()
    _, a, b = en_iyi
    cv2.line(kesik, tuple(int(v) for v in noktalar[a]), tuple(int(v) for v in noktalar[b]), 0, 3)
    adet, etiket, istatistik, _ = cv2.connectedComponentsWithStats(kesik, connectivity=4)
    parcalar = [(etiket == j).astype(np.uint8) for j in range(1, adet)
                if istatistik[j, cv2.CC_STAT_AREA] > 0.04 * alan]
    if len(parcalar) < 2:
        return [blok]
    sonuc = []
    for p in parcalar:
        sonuc += bogumdan_bol(p, derinlik + 1)
    return sonuc


def birim_alan_tahmin(bloklar):
    """Kalibrasyon yoksa: fotoğraftaki tek başına duran (düzgün şekilli) ekmeklerin ortanca alanı."""
    tekler = [b["alan"] for b in bloklar if b["solidity"] > 0.93 and b["alan"] > 4000]
    if tekler:
        return float(np.median(tekler))
    return None


def blok_say(blok, birim_alan):
    """Bir bloğun içinde kaç ekmek olduğu.
    Bir ekmeğin alanı bilinmiyorsa: boğumlarından ayrılan parça sayısı.
    Biliniyorsa: boğumlar bloğu tek ekmek boyunda parçalara ayırdıysa parça sayısı; ayıramadıysa
    (ekmekler üst üste binmiş) parça sayısı ile alandan bulunan sayının büyüğü."""
    parca = blok["parca"]
    if birim_alan is None:
        return max(parca, 1)
    oran = blok["alan"] / birim_alan
    if parca > 1 and all(0.55 < a / birim_alan < 1.6 for a in blok["parca_alanlari"]):
        return parca                 # her parça tek ekmek boyunda: boğumlar doğru bölmüş
    if blok["solidity"] > 0.93 and oran < 1.7:
        alandan = 1                  # düzgün şekilli ve büyük değil: tek ekmek
    else:
        # Yapışık ve yığılmış ekmeklerde her ekmeğin bir kısmı ötekinin altında kalır: blokta görünen alan,
        # ekmek sayısı x bir ekmeğin alanı'ndan biraz küçüktür (geliştirme setinde ortalama %88'i).
        alandan = int(round(oran / 0.88))
    return max(parca, alandan)


def ekmek_say(goruntu, bos, birim_alan=None, ayrinti=False, kenar_bos=True, maske=None, hizala=False):
    """Fotoğraftaki ekmekleri sayar.

    goruntu    : kameranın şimdi çektiği fotoğraf
    bos        : aynı kameranın kurulumda çektiği boş tepsi fotoğrafı
    kenar_bos  : görüntünün kenarı boş mu (tepsi çerçevesi)? Raf ve vitrinde False verilir.
    birim_alan : bir ekmeğin 800 piksel genişlikteki görüntüdeki alanı (birim_alan_olc ile).
                 None ise yalnız boğumdan bölme kullanılır (fotoğraftan tahmin edilen alan yalnız
                 gürültü parçalarını elemek için kullanılır).
    maske      : hazır ekmek maskesi (800 genişlikte). Verilirse ışık eşleme ve maske adımı
                 atlanır; sayaç son güvenilen maskeyi kapanışta böyle sayar.
    hizala     : True ise boş tepsi önce şimdiki fotoğrafa oturtulur (bos_hizala; elde çekilmiş fotoğraf).
    Döndürür: (sayı, çizim) ya da ayrinti=True ise (sayı, çizim, sözlük)
    """
    if birim_alan is not None and not (np.isfinite(birim_alan) and birim_alan > 0):
        raise ValueError("birim_alan pozitif bir sayı olmalı: " + str(birim_alan))
    g = kucult(goruntu)
    b = bos_kucult(bos, g)
    if hizala:
        b = bos_hizala(g, b)[0]
    if maske is None:
        if kenar_bos:
            a = temiz_maske(g, b)
            maske = a["maske"].copy()
            maske[a["yabanci"]] = 0            # cismin altındaki bilinmeyen yer ekmek sayılmaz
            skor, b_eslenmis = a["skor"], a["bos_eslenmis"]
        else:
            b_eslenmis = isik_esle(g, b, kenar_bos=False)
            maske, skor = ekmek_maskesi(g, b_eslenmis, False)
    else:
        skor = None
        b_eslenmis = None
    bloklar, etiket = bloklari_bul(maske)

    kalibreli = birim_alan is not None
    if birim_alan is None:
        birim_alan = birim_alan_tahmin(bloklar)
    if birim_alan is not None:   # ekmekten çok küçük parçalar (kalibrasyon yoksa aşağıdaki gibi %10)
        bloklar = [bl for bl in bloklar if bl["alan"] >= (0.25 if kalibreli else 0.1) * birim_alan]

    # Küçük parçalar sayılmaz (gürültü, ekmeğin kenarından kopan parça): kalibrasyon varsa çeyrek ekmekten
    # küçükler; yoksa (karışık tepside poğaça da pide de olabilir) tahmini alanın %10'undan küçükler.
    # Tahmin de yoksa blokların ortanca alanının %4'ünden küçükler (kaba ölçü).
    if kalibreli:
        en_az = 0.25 * birim_alan
    elif birim_alan is not None:
        en_az = 0.1 * birim_alan
    else:
        en_az = 0.04 * float(np.median([bl["alan"] for bl in bloklar])) if bloklar else 0

    toplam = 0
    for bl in bloklar:
        parcalar = bogumdan_bol((etiket == bl["no"]).astype(np.uint8))
        bl["parca_alanlari"] = [int(p.sum()) for p in parcalar if p.sum() >= en_az]
        bl["parca"] = len(bl["parca_alanlari"])
    cizim = g.copy()
    for bl in bloklar:
        # alana göre sayma yalnız kalibrasyonla: fotoğraftan tahmin edilen alan karışık tepside yanıltır
        # (tek duran bir poğaça 'bir ekmek' sanılınca büyük ekmekler poğaça sayısına bölünür)
        adet = blok_say(bl, birim_alan if kalibreli else None)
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
    if adet <= 0:
        raise ValueError("adet en az 1 olmalı")
    g = kucult(goruntu)
    a = temiz_maske(g, bos_kucult(bos, g))
    maske = a["maske"].copy()
    maske[a["yabanci"]] = 0
    bloklar, _ = bloklari_bul(maske)
    if not bloklar:
        raise ValueError("fotoğrafta ekmek bulunamadı, birim alan ölçülemez")
    return float(sum(b["alan"] for b in bloklar)) / adet
