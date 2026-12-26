"""Alma / geri bırakma sayacı.

Amaç "rafta kaç ekmek kaldı" değil, "kaç ekmek ALINDI" sorusu:
    - müşteri bir ekmek alınca      sayaç +1
    - ekmeği geri bırakınca         sayaç -1
    - fırıncı tepsiyi doldurunca    sayaç değişmez (ayrıca "eklendi" olarak kaydedilir)
    - eli girip hiçbir şey almadan çıkınca, bir ekmeği itip yerini değiştirince: hiçbir şey

Nasıl çalışır (sabit, tepsiye bakan kamera):
1. Hareket takibi: art arda iki kare arasındaki renk farkı. Fark yoksa sahne SAKİN, varsa HAREKETLİ.
   (Fark parlaklığa bölünerek göreli ölçülür; böylece ışık titremesi hareket sanılmaz.)
2. Sahne her SAKİN hale geldiğinde (el tepsiden çıkmış demektir) o karenin ekmek maskesi
   çıkarılır (klasik_sayim.temiz_maske: boş tepsi fotoğrafıyla fark) ve bir önceki SAKİN
   kareninkiyle karşılaştırılır:
       önce ekmek olup şimdi olmayan yerler -> alınan ekmekler   (alan / bir ekmeğin alanı)
       önce olmayıp şimdi ekmek olan yerler -> bırakılan / eklenen ekmekler
   Bir ekmek itilince yalnız kenarında ince bir hilal değişir; maske farkı "açma" işlemiyle
   inceltildiği için bu hilaller sayılmaz.
3. Kim yaptı? Müşteri tezgâhın önünden, fırıncı arkasından uzanır. Hareket boyunca kolun
   görüntünün hangi kenarından girdiğine bakılır (son durgun kareye göre kenar bantlarında geçici
   değişim; ekmek alınıp konmasından gelen kalıcı değişim çıkarılır):
       fırıncı tarafı -> gelen ekmekler "eklendi", giden ekmekler "firinci_aldi" (satış değil)
       müşteri tarafı -> giden ekmekler "alindi" (+1), gelenler "birakildi" (-1)
       iki taraftan da kol girdiyse (iki olay birleşti, fırıncı tarafı daha belirgin)
           -> giden "alindi", gelen "eklendi"
   Taraf bilinmiyorsa (firinci_tarafi=None ya da kol görülemedi): 3 ve daha fazla ekmek birden
   geldiyse fırıncı, daha azsa ve önceden alınmış ekmek varsa müşteri geri bırakmıştır.
4. Kendi kendine kalibrasyon: tek ekmeklik olaylarda ölçülen alanlarla bir ekmeğin alanı
   güncellenir.
5. El kenara değerek tepside durursa (sahne durgun ama kol hâlâ içeride) karşılaştırma yapılmaz,
   kolun çıkması beklenir (en çok 10 kare: saniyede 5 karede 2 saniye).

Arka arkaya birkaç sıra dizilen raflar için 'serit' modu: bkz. SeritSayaci.

    from alma_sayaci import AlmaSayaci
    sayac = AlmaSayaci(bos_tepsi)
    for kare in kamera:
        for olay in sayac.kare_isle(kare):
            print(olay)
    print("alınan:", sayac.sayac)
"""

import cv2
import numpy as np

from klasik_sayim import (EN_KUCUK_ALAN, kucult, temiz_maske, bloklari_bul, birim_alan_tahmin, ekmek_say,
                          goruntu_oku)

HAREKET_GENISLIK = 320      # hareket takibi bu genişlikte yapılır (hızlı)
HAREKET_ESIGI = 0.15        # göreli renk farkı bunu geçerse piksel "değişti"
HAREKET_ORANI = 0.0015      # değişen piksellerin oranı bunu geçerse kare HAREKETLİ
SAKIN_KARE = 3              # bu kadar kare art arda hareketsizse sahne SAKİN
GENEL_DEGISIM = 0.06        # bir karede piksellerin bu oranından fazlası değiştiyse ışık sıçraması
TARAF_BANDI = 0.08          # kolun girdiği tarafa bakılan bant: görüntü kenarından içeri bu oranda
KENAR_ESIGI = 0.02          # kenar şeridinin bu oranı değiştiyse kol oradan giriyor
EL_BEKLEME = 10             # kol kenarda görünse de bu kadar kare (5 kare/s'de 2 s) kıpırtı yoksa beklemeyi bırak
FIRINCI_ADET = 3            # bir seferde bu kadar ve daha çok ekmek geldiyse fırıncı ekledi
ACILIS_ESIGI = 30.0         # açılışta maske eşiği bunu geçerse ekmekler eksik görünüyor olabilir


def _kucuk(kare):
    """Hareket takibi için küçük, bulanık, renkli kare."""
    if kare.ndim == 2:
        kare = cv2.cvtColor(kare, cv2.COLOR_GRAY2BGR)
    elif kare.shape[2] == 4:
        kare = cv2.cvtColor(kare, cv2.COLOR_BGRA2BGR)
    h, w = kare.shape[:2]
    k = cv2.resize(kare, (HAREKET_GENISLIK, max(1, int(h * HAREKET_GENISLIK / w))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(k.astype(np.float32), (5, 5), 0)


def degisim_haritasi(a, b):
    """İki küçük kare arasında belirgin değişen pikseller (0/1).
    Renkli bakılır (ten rengi gri tonlamada tahtayla karışabilir) ve fark parlaklığa bölünür
    (göreli fark): ışık %5 titreyince her piksel %5 değişir, eşik %15 olduğu için hareket sanılmaz;
    ama ekmeğin ya da kolun gelişi rengi çok daha fazla değiştirir."""
    parlaklik = (a + b).mean(axis=2) / 2           # iki karenin ortalama parlaklığı
    fark = np.abs(a - b).max(axis=2) / (parlaklik + 10)
    return (fark > HAREKET_ESIGI).astype(np.uint8)


def parca_adet(oran, solidity):
    """Değişen bir bölgenin kaç ekmek olduğu.
    oran     : bölgenin alanı / bir ekmeğin alanı
    solidity : bölgenin alanı / dışbükey zarfının alanı (tek ekmek ~1, yan yana iki ekmek daha düşük)"""
    if oran < 0.35:                       # ekmeğin üçte birinden küçük değişim: itme, gölge
        return 0
    if oran < 1.6:
        return 1
    if solidity > 0.9 and oran < 2.5:     # düzgün tek parça: büyükçe tek bir ekmek
        return 1
    return int(round(oran))


def maske_farki(onceki, simdiki, birim_alan, kalinlik=None):
    """İki ekmek maskesi arasındaki farkı bölgelere ayırır.
    Döndürür: (giden, gelen); ikisi de [(alan, oran, solidity, adet), ...] listesi."""
    if birim_alan is None or not np.isfinite(birim_alan) or birim_alan <= 0:
        return [], []                        # alan bilinmeden bölme yapılamaz (sonsuz oran olmasın)
    yaricap = np.sqrt(birim_alan / np.pi)
    if kalinlik is None:
        kalinlik = max(5, int(0.35 * yaricap)) | 1      # bu kalınlıktan ince değişimler itmedir
    cek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kalinlik, kalinlik))
    sonuc = []
    for a, b in ((onceki, simdiki), (simdiki, onceki)):
        fark = ((a > 0) & ~(b > 0)).astype(np.uint8) * 255
        fark = cv2.morphologyEx(fark, cv2.MORPH_OPEN, cek)
        konturlar, _ = cv2.findContours(fark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        parcalar = []
        for k in konturlar:
            alan = cv2.contourArea(k)
            oran = alan / birim_alan
            solidity = alan / max(cv2.contourArea(cv2.convexHull(k)), 1)
            adet = parca_adet(oran, solidity)
            if adet:
                parcalar.append((alan, oran, solidity, adet))
        sonuc.append(parcalar)
    return sonuc[0], sonuc[1]


def kenar_degisimi(degisen, kenar=0.02):
    """Değişim haritasının dört kenar şeridinde değişen piksel oranları. Kol her zaman görüntünün
    bir kenarından girer; hangi kenarda değişim varsa kol oradan gelmiştir."""
    # dağınık gürültüyü sil: kol, kenarı kesen kalın bir lekedir
    degisen = cv2.morphologyEx(degisen, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    h, w = degisen.shape
    p = max(2, int(kenar * w))
    py = max(1, min(p, h // 4))     # çok basık bölgede üst ve alt şerit birbirine binmesin
    px = max(1, min(p, w // 4))
    return {"ust": degisen[:py].mean(), "alt": degisen[-py:].mean(),
            "sol": degisen[:, :px].mean(), "sag": degisen[:, -px:].mean()}


def el_var(kucuk, son_sakin, bos_kucuk=None):
    """Sahne durgun ama kol hâlâ görüntünün kenarından içeri uzanıyor mu?
    Kenar bandında son durgun kareden farklı pikseller aranır. Boş tepsi verilirse yalnız boş tepsiden
    de farklı olanlar sayılır: kenara yakın bir ekmek alınınca orası boş tepsiye döner, kol sanılmaz."""
    d = degisim_haritasi(kucuk, son_sakin)
    if bos_kucuk is not None:
        d &= degisim_haritasi(kucuk, bos_kucuk)
    return max(kenar_degisimi(d).values()) > KENAR_ESIGI


class AlmaSayaci:
    """Video karelerini sırayla alır, alma / bırakma / ekleme olaylarını çıkarır."""

    def __init__(self, bos, birim_alan=None, baslangic_adet=None, firinci_tarafi="ust", fps=5,
                 iade_suresi=None):
        """bos           : boş tepsi fotoğrafı (aynı kamera)
        birim_alan     : bir ekmeğin alanı (klasik_sayim.birim_alan_olc ile ölçülmüş), ya da
        baslangic_adet : açılışta tepsideki ekmek sayısı (fırıncı girer); birim alan ilk sakin
                         karedeki toplam ekmek alanı / bu sayı olarak hesaplanır.
        İkisi de yoksa birim alan fotoğraftan tahmin edilir (daha az güvenilir).
        firinci_tarafi: fırıncının kolunun görüntüye girdiği kenar ("ust", "alt", "sol", "sag").
                        Müşteri tezgâhın önünden, fırıncı arkasından uzanır. Kol bu kenardan girdiyse
                        gelen ekmekler "eklendi" sayılır, müşterinin sayacına dokunulmaz.
                        None: taraf bilinmiyor, bir seferde FIRINCI_ADET ve fazlası fırıncı sayılır.
                        Ekmeği müşteriye tezgâhtarın verdiği fırında None kullanılır: satış da ekleme de
                        aynı taraftan yapılır, kolun yönü bir şey söylemez.
        iade_suresi   : saniye. Gelen ekmek, ancak bu süre içinde alınmış bir ekmek varsa "birakildi"
                        sayılır; daha sonra gelen "eklendi" olur. None: süre sınırı yok."""
        if birim_alan is not None and not (np.isfinite(birim_alan) and birim_alan > 0):
            raise ValueError("birim_alan pozitif bir sayı olmalı: " + str(birim_alan))
        if firinci_tarafi not in (None, "ust", "alt", "sol", "sag"):
            raise ValueError("firinci_tarafi ust/alt/sol/sag ya da None olmalı: " + str(firinci_tarafi))
        self._bos_orj = bos
        self.bos = kucult(bos)
        self._bos_kucuk = _kucuk(bos)
        self.birim_alan = birim_alan
        self.baslangic_adet = baslangic_adet
        self.sayac = 0                           # net alınan (alınan - geri bırakılan)
        self.alinan = 0
        self.birakilan = 0
        self.eklenen = 0
        self.firinci_aldi = 0
        self.firinci_tarafi = firinci_tarafi
        self._giris = None                       # bu hareketteki kolun girdiği kenar
        self._kenar_kayitlari = []               # hareket boyunca her karenin son durgun kareye göre değişimi
        self.son_kenar_puani = {}                # son olayda kenarların aldığı puan (inceleme için)
        self.olaylar = []                        # (kare_no, tip, adet)
        self.fps = fps
        self.iade_suresi = iade_suresi
        self._alim_anlari = []                   # açık alımların saniyesi (iade süresi için)
        self._an = 0.0
        self._kare_no = -1
        self._onceki_gri = None
        self._sakin_sayisi = 0
        self._hareketli = False                   # son sakin durumdan beri hareket oldu mu
        self._son_maske = None
        self._son_sakin_kare = None
        self._son_sakin_gri = None
        self._tekler = []                        # tek ekmeklik olaylarda ölçülen alanlar
        self._acik_alim = 0                      # alınmış ama henüz geri bırakılmamış ekmek
        self.durum = "BASLANGIC"
        self._ayrinti = None                     # son karenin temiz_maske sözlüğü
        self._belirsiz = None                    # altı görülmemiş (cisim örtmüş) pikseller
        self._cisim_vardi = False                # son güvenilen karede kenarda cisim var mıydı
        self._ertelenen = None                   # cisim gelirken kaybolan, kararı ertelenen ekmek pikselleri
        self._son_esik = None                    # son güvenilen karenin eşiği
        self._birim_sabit = birim_alan is not None   # kurucuya verildi: açılıştan öğrenilmez
        self._birim_kesin = False                # birim alan açılıştan kesin öğrenildi mi
        self._kare_kabul = True                  # bu kare son durgun kare olarak saklanabilir mi
        self.uyari = None                        # kenarda cisim / sayım dondu bilgisi

    # -- yardımcılar --------------------------------------------------------------------------
    def maske(self, kare):
        """Karedeki ekmek maskesi (boş tepsiyle fark, klasik_sayim).
        Ayrıntı (yabancı cisim, kirlilik oranı, eşik) self._ayrinti'ya konur."""
        g = kucult(kare)
        self._ayrinti = temiz_maske(g, self.bos)
        return self._ayrinti["maske"], self._ayrinti["skor"]

    def _birim_ogren(self, onceki, cek):
        """Birim alanı öğren. baslangic_adet verilmişse kesin değer, belirsiz piksel kalmadığı
        ilk güvenilir karede: olaydan önceki maskenin alanı / o andaki stok. Belirsiz piksel
        varken (ya da stok/alan 0 iken) tahmin yolu geçici değer verir; kesin değer onu değiştirir.
        Kurucuya verilmiş alan burada değişmez (_birim_guncelle onu da günceller)."""
        if self._birim_sabit or self._birim_kesin:
            return
        belirsiz = bool(self._belirsiz is not None and self._belirsiz.any())
        if self.baslangic_adet and not belirsiz:
            stok = (self.baslangic_adet - self.alinan + self.birakilan
                    + self.eklenen - self.firinci_aldi)
            alan = int((onceki > 0).sum())
            if stok > 0 and alan > 0:
                self.birim_alan = alan / float(stok)
                self._birim_kesin = True
                return
        if self.birim_alan is None:
            bloklar, _ = bloklari_bul(cek)
            tahmin = birim_alan_tahmin(bloklar)
            if tahmin is None and bloklar:
                tahmin = float(np.median([b["alan"] for b in bloklar]))
            if tahmin is not None:
                self.birim_alan = tahmin

    def _degisim(self, kare):
        """Son durgun kareye göre kaç ekmek gitti, kaç ekmek geldi. İlk durgun karede None döner.
        (SeritSayaci bu fonksiyonu kendi yöntemiyle değiştirir.)"""
        m, _ = self.maske(kare)
        a = self._ayrinti
        oran = a["kirli_oran"]
        kirli_var = oran > 0
        esik = a["esik"]

        # Güven: bütün kenar örtülünce (kirli_oran > 0.5) ya da eşik son güvenilen eşiğe göre
        # sıçrayınca kare güvenilmez. Cisim varken eşik en çok 1.3 katına çıkar; cisim bütün
        # kenarı örtünce kirli parça ayırt edilemez ve eşik 2.5 kattan fazla sıçrar.
        guvenilmez = oran > 0.5
        if self._son_esik is not None:
            guvenilmez |= esik > max(12.0, (1.3 if kirli_var else 2.5) * self._son_esik)
        elif kirli_var:
            guvenilmez |= esik > ACILIS_ESIGI     # karşılaştıracak eski eşik yok
        if kirli_var and self._son_maske is not None and self._son_maske.any():
            # kenarda cisim varken bütün ekmekler bir anda kaybolduysa satış değil, örtülme olabilir
            guvenilmez |= not ((a["maske"] > 0) & ~a["yabanci"]).any()
        if guvenilmez:
            # sayım donar: son güvenilen maske, kare, birim alan ve eşik değişmez
            self.uyari = "kenar örtülü, sayım donduruldu"
            self._kare_kabul = False
            return None
        yabanci = a["yabanci"]
        self.uyari = "kenarda cisim var, sayım sürüyor" if yabanci.any() else None
        onceki = self._son_maske
        if onceki is None:                       # açılış karesi
            cek = m.copy()
            cek[yabanci] = 0                     # cismin altı görünmüyor
            adet = self.baslangic_adet or 0
            if adet and ((cek > 0).sum() < EN_KUCUK_ALAN * adet or
                         (esik > ACILIS_ESIGI and ekmek_say(kare, self.bos, maske=cek)[0] < adet)):
                # girilen sayı kadar ekmek görünmüyor: bu kareden öğrenilen birim alan çok küçük çıkar
                self.uyari = "açılışta ekmekler görülemiyor, sayım bekliyor"
                self._kare_kabul = False
                return None
            self._belirsiz = yabanci.copy()
            self._cisim_vardi = bool(yabanci.any())
            self._son_maske = cek
            self._son_esik = esik               # açılış kabul edildi: güvenilen eşik
            self._birim_ogren(cek, cek)
            return None

        # önceki karede altı görülmeyen, şimdi açığa çıkan pikselleri olaysız benimse
        if self._belirsiz is None:
            self._belirsiz = np.zeros_like(yabanci)
        cikan = self._belirsiz & ~yabanci
        if cikan.any():
            onceki = onceki.copy()
            onceki[cikan] = m[cikan]
        self._belirsiz = self._belirsiz & yabanci

        cek = m.copy()
        cek[yabanci] = onceki[yabanci]           # cismin altında önceki değer taşınır
        if yabanci.any():
            # tepsi renginde bir cisim (bez) ekmeği örtünce orası boş tepsi gibi görünür: cismin geldiği
            # karede kaybolan ekmeğe cisim çekilene kadar karar verilmez, gerçekten gittiyse o zaman yazılır
            if not self._cisim_vardi:
                self._ertelenen = (onceki > 0) & (cek == 0)
            if self._ertelenen is not None:
                cek[self._ertelenen] = onceki[self._ertelenen]
        self._cisim_vardi = bool(yabanci.any())
        if not self._cisim_vardi:
            self._ertelenen = None               # cisim gitti: ertelenen karar bu karede verildi
        # cismin altındaki değişim görülmez; cisim çekilince önceki maskeyle fark olarak ortaya çıkar
        self._son_maske = cek
        self._son_esik = esik                   # güvenilen (sayım yapılan) karenin eşiği

        self._birim_ogren(onceki, cek)
        giden_p, gelen_p = maske_farki(onceki, cek, self.birim_alan)
        self._birim_guncelle(giden_p + gelen_p)
        return sum(p[3] for p in giden_p), sum(p[3] for p in gelen_p)

    def _yeni_sakin(self, kare):
        self._kare_kabul = True
        d = self._degisim(kare)
        if self._kare_kabul:
            self._son_sakin_kare = kare
        if d is None:
            return []
        giden, gelen = d
        yeni = []
        if self.firinci_tarafi is not None and self._giris is not None:
            firinci = self._giris == self.firinci_tarafi
        else:   # taraf bilinmiyor ya da kol görülemedi: çok sayıda ekmek birden geldiyse fırıncıdır
            firinci = gelen >= FIRINCI_ADET and giden == 0
        kb = self.son_kenar_puani
        karisik = (firinci and self.firinci_tarafi is not None and kb and
                   max((v for t, v in kb.items() if t != self.firinci_tarafi), default=0)
                   > 0.3 * kb[self.firinci_tarafi] > 0)
        if karisik:
            # aynı hareket içinde hem fırıncı tarafından hem müşteri tarafından kol girmiş (iki olay
            # arasında sahne durulmamış): giden ekmekleri müşteri aldı, gelenleri fırıncı ekledi
            if giden:
                self.alinan += giden
                self.sayac += giden
                self._acik_alim += giden
                self._alim_anlari += [self._an] * giden
                yeni.append((self._kare_no, "alindi", giden))
            if gelen:
                self.eklenen += gelen
                yeni.append((self._kare_no, "eklendi", gelen))
        elif firinci:
            # fırıncı tarafından gelen kol: satış değil
            if giden:
                self.firinci_aldi += giden
                yeni.append((self._kare_no, "firinci_aldi", giden))
            if gelen:
                self.eklenen += gelen
                yeni.append((self._kare_no, "eklendi", gelen))
        else:
            if giden:
                self.alinan += giden
                self.sayac += giden
                self._acik_alim += giden
                self._alim_anlari += [self._an] * giden
                yeni.append((self._kare_no, "alindi", giden))
            if gelen:
                if self.iade_suresi is not None:     # süresi geçen alımlar artık geri bırakılamaz
                    en_eski = self._an - self.iade_suresi
                    self._alim_anlari = [k for k in self._alim_anlari if k >= en_eski]
                    self._acik_alim = len(self._alim_anlari)
                # müşteri ancak daha önce alınmış bir ekmeği geri bırakabilir; fazlası "eklendi"
                geri = min(gelen, self._acik_alim)
                if geri:
                    self.birakilan += geri
                    self.sayac -= geri
                    self._acik_alim -= geri
                    del self._alim_anlari[-geri:]
                    yeni.append((self._kare_no, "birakildi", geri))
                if gelen > geri:
                    self.eklenen += gelen - geri
                    yeni.append((self._kare_no, "eklendi", gelen - geri))
        self.olaylar += yeni
        return yeni

    def _birim_guncelle(self, parcalar):
        """Kendi kendine kalibrasyon: tek ekmeklik düzgün değişimlerin alanlarıyla bir ekmeğin
        alanını güncelle (başlangıçta ekmekler üst üste bindiyse ilk tahmin küçük kalır)."""
        for alan, oran, solidity, adet in parcalar:
            if adet == 1 and 0.6 < oran < 1.9 and solidity > 0.8:
                self._tekler.append(alan)
        if len(self._tekler) >= 3:
            self.birim_alan = float(np.median(self._tekler[-15:]))

    def _kenar_puani(self, gri):
        """Hareket boyunca her kenarın aldığı puan.
        - Kol geçicidir: hareket bitince gider. Ama kenara yakın bir ekmek alındıysa / konduysa o
          değişim kalıcıdır. Bu yüzden her karenin değişim haritasından, hareket sonunda kalıcı olarak
          değişmiş pikseller silinir.
        - Işık titremesi dört kenarı birden değiştirir, kol yalnız birini. Her kenar, diğer kenarların
          en büyüğünü aştığı kadar puan alır."""
        if not self._kenar_kayitlari or self._son_sakin_gri is None:
            return {}
        kalici = degisim_haritasi(gri, self._son_sakin_gri)
        kalici = cv2.dilate(kalici, np.ones((5, 5), np.uint8))       # kenarları biraz geniş tut
        puan = None
        for harita in self._kenar_kayitlari:
            kd = kenar_degisimi(harita & (1 - kalici), kenar=TARAF_BANDI)
            if puan is None:
                puan = dict.fromkeys(kd, 0.0)
            for t in kd:
                puan[t] += max(0.0, kd[t] - max(v for u, v in kd.items() if u != t))
        return puan

    # -- ana işlev ----------------------------------------------------------------------------
    def kare_isle(self, kare, saniye=None):
        """Bir kare işler, bu karede kesinleşen olayları döndürür."""
        if kare.shape[:2] != self._bos_orj.shape[:2]:
            # boş tepsi fotoğrafı kameradan farklı çözünürlükte çekilmiş: kare boyuna getir
            self._bos_orj = cv2.resize(self._bos_orj, (kare.shape[1], kare.shape[0]), interpolation=cv2.INTER_AREA)
            self.bos = kucult(self._bos_orj)
            self._bos_kucuk = _kucuk(self._bos_orj)
        self._kare_no += 1
        # iade süresi: canlı kamerada gerçek saat verilir (kare hızı düşebilir), videoda kareden hesaplanır
        self._an = saniye if saniye is not None else self._kare_no / self.fps
        gri = _kucuk(kare)
        if self._onceki_gri is None:
            self._onceki_gri = gri
            return []
        degisen = degisim_haritasi(gri, self._onceki_gri)
        self._onceki_gri = gri
        # tek tük gürültü pikselleri (karanlık tepside kamera gürültüsü, sıkıştırma) hareket değildir
        hareket = cv2.morphologyEx(degisen, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).mean()
        if hareket > HAREKET_ORANI:
            # Kol hangi kenardan girdi? Son durgun kareye göre değişim, kenardan içeri %8'lik
            # bantlarda ölçülür (kol içerideyken kıpırdamasa da her karede görünür; en dıştaki çerçeve
            # kolla aynı renkte olabileceği için yalnız ince bir şerit değil bant kullanılır).
            # Görüntünün büyük kısmı birden değiştiyse bu bir ışık sıçramasıdır, kaydedilmez.
            if self._son_sakin_gri is not None:
                sakin_fark = degisim_haritasi(gri, self._son_sakin_gri)
                if sakin_fark.mean() < GENEL_DEGISIM * 2 and degisen.mean() < GENEL_DEGISIM:
                    self._kenar_kayitlari.append(sakin_fark)
            self._sakin_sayisi = 0
            self._hareketli = True
            self.durum = "HAREKETLI"
            return []
        self._sakin_sayisi += 1
        if self._sakin_sayisi < SAKIN_KARE:
            return []
        if self.durum == "BASLANGIC":
            self.durum = "SAKIN"
            self._son_sakin_gri = gri
            return self._yeni_sakin(kare)
        if self._hareketli:                       # hareket bitti: önce / sonra karşılaştır
            if (self._son_sakin_gri is not None and self._sakin_sayisi < SAKIN_KARE + EL_BEKLEME
                    and el_var(gri, self._son_sakin_gri, self._bos_kucuk)):
                # kenarda değişim var: kol tepside durmuş olabilir, çıkmasını bekle. Ama sahne
                # EL_BEKLEME kare daha kıpırtısız kalırsa bu kol değildir (ör. kenara yakın bir
                # ekmek alınmış, kenar kalıcı olarak değişmiştir): karşılaştırma yapılır.
                return []
            self._hareketli = False
            self.durum = "SAKIN"
            kb = self._kenar_puani(gri)
            self.son_kenar_puani = kb
            self._son_sakin_gri = gri
            self._giris = max(kb, key=kb.get) if kb and max(kb.values()) > 2 * KENAR_ESIGI else None
            yeni = self._yeni_sakin(kare)
            self._giris = None
            self._kenar_kayitlari = []
            return yeni
        if not self._kare_kabul and self._son_maske is None and self._sakin_sayisi % EL_BEKLEME == 0:
            # açılış karesi kabul edilmemişti: sahne kıpırdamadan düzelmiş olabilir (ışık), yeniden dene
            self._son_sakin_gri = gri
            return self._yeni_sakin(kare)
        return []

    def ozet(self):
        return {"alinan": self.alinan, "geri_birakilan": self.birakilan, "net_alinan": self.sayac,
                "firinci_ekledi": self.eklenen, "firinci_aldi": self.firinci_aldi}


def video_say(kareler, bos, birim_alan=None, baslangic_adet=None, firinci_tarafi="ust"):
    """Bütün videoyu işler. Döndürür: AlmaSayaci nesnesi (olaylar, sayac, ozet())."""
    s = AlmaSayaci(bos, birim_alan, baslangic_adet, firinci_tarafi)
    for k in kareler:
        s.kare_isle(k)
    return s


# ----------------------------------------------------------------------------------------------
# Şerit modu: arka arkaya birkaç sıra ekmek dizilen raflar
# ----------------------------------------------------------------------------------------------

class SeritSayaci(AlmaSayaci):
    """Raf, kameraya eğik bakar ve ekmekler 'şerit'ler halinde arka arkaya dizilir.
    Arkadaki ekmekler öndekilerin arkasında kaldığı için tek tek görünmez; ama müşteri hep en
    öndekini alır. Bu yüzden her şeritte yalnız EN ÖNDEKİ ekmeğin nerede olduğuna bakmak yeter:

        şeritteki ekmek sayısı = sıra sayısı - (en öndeki ekmeğin önünde kalan boş yuva sayısı)

    Öndeki ekmek alınınca arkadaki görünür ve 'en ön' bir yuva geriye kayar: sayı 1 azalır.

    Kurulum: raf tabanının görüntüdeki dört köşesi (ön sol, ön sağ, arka sağ, arka sol), şerit ve
    sıra sayısı. Görüntü bu köşelerle kuş bakışına çevrilir (cv2.getPerspectiveTransform); orada
    her şerit dikdörtgen bir sütun, her yuva eşit boyda bir kutudur.
    """

    YUVA = 100            # kuş bakışı düzlemde bir yuvanın kenarı (piksel)

    def __init__(self, bos, koseler, seritler, siralar, firinci_tarafi="ust", on_pay=0.3, fps=5):
        super().__init__(bos, birim_alan=1.0, firinci_tarafi=firinci_tarafi, fps=fps)
        self.L, self.R = seritler, siralar
        olcek = self.bos.shape[1] / float(bos.shape[1])     # kucult() oranı
        k = np.float32(koseler) * olcek
        self.Wr, self.Dr = seritler * self.YUVA, siralar * self.YUVA
        duz = np.float32([[0, self.Dr], [self.Wr, self.Dr], [self.Wr, 0], [0, 0]])
        self.H_duz = cv2.getPerspectiveTransform(k, duz)     # görüntü -> kuş bakışı
        self.on_pay = on_pay
        self.doluluk = None                                    # son durgun karedeki şerit sayıları

    def kus_bakisi(self, goruntu):
        return cv2.warpPerspective(goruntu, self.H_duz, (self.Wr, self.Dr), flags=cv2.INTER_NEAREST)

    def serit_sayilari(self, maske):
        """Kuş bakışı maskeden her şeritteki ekmek sayısı."""
        km = self.kus_bakisi(maske) > 0
        sayilar = []
        for l in range(self.L):
            x0, x1 = int((l + 0.2) * self.YUVA), int((l + 0.8) * self.YUVA)
            dolu_satir = np.nonzero(km[:, x0:x1].mean(axis=1) > 0.4)[0]
            if len(dolu_satir) == 0:
                sayilar.append(0)
                continue
            on_kenar = self.Dr - dolu_satir.max()          # en öndeki ekmeğin rafın önüne uzaklığı
            bos_yuva = int((on_kenar + self.on_pay * self.YUVA) // self.YUVA)
            sayilar.append(int(np.clip(self.R - bos_yuva, 0, self.R)))
        return sayilar

    def _degisim(self, kare):
        m, _ = self.maske(kare)
        a = self._ayrinti
        if a["kirli_oran"] > 0.5 or a["yabanci"].any():
            # kenarda cisim (kol, poşet) duruyor: şerit doluluğu yanlış çıkar; cisim gidene kadar
            # sayım donar (alınan ekmek, cisim çekilince doluluk farkı olarak yazılır)
            self.uyari = "kenarda cisim var, sayım donduruldu"
            self._kare_kabul = False
            return None
        self.uyari = None
        yeni = self.serit_sayilari(m)
        onceki, self.doluluk = self.doluluk, yeni
        if onceki is None:
            return None
        fark = np.array(yeni) - np.array(onceki)
        return int(-fark[fark < 0].sum()), int(fark[fark > 0].sum())


# ----------------------------------------------------------------------------------------------
# Komut satırından çalıştırma
# ----------------------------------------------------------------------------------------------

def _ciz(kare, sayac):
    """Karenin üstüne sayacı ve son olayları yazar."""
    k = kare.copy()
    satirlar = [f"ALINAN (net): {sayac.sayac}",
                f"alinan {sayac.alinan}  geri {sayac.birakilan}  eklenen {sayac.eklenen}",
                sayac.durum]
    satirlar += [f"{n}: {t} x{a}" for n, t, a in sayac.olaylar[-4:]]
    for i, s in enumerate(satirlar):
        y = 30 + 28 * i
        cv2.putText(k, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(k, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return k


if __name__ == "__main__":
    import argparse
    import csv

    ap = argparse.ArgumentParser(description="Raf / tepsi videosunda alınan ekmekleri sayar.")
    ap.add_argument("--bos", required=True, help="boş tepsi fotoğrafı (aynı kameradan)")
    ap.add_argument("--video", default="0", help="video dosyası ya da kamera numarası (varsayılan 0)")
    ap.add_argument("--baslangic", type=int, help="açılışta tepsideki ekmek sayısı")
    ap.add_argument("--birim-alan", type=float, help="bir ekmeğin alanı (klasik_sayim.birim_alan_olc)")
    ap.add_argument("--firinci", default="ust", choices=["ust", "alt", "sol", "sag", "yok"], help="fırıncının kolunun girdiği kenar: ust/alt/sol/sag/yok")
    ap.add_argument("--iade-suresi", type=float, help="geri bırakma en çok kaç saniye sonra olabilir")
    ap.add_argument("--hiz", type=float, default=5, help="saniyede işlenecek kare (varsayılan 5)")
    ap.add_argument("--goster", action="store_true", help="pencerede göster (q: çık)")
    ap.add_argument("--kayit", default="alma_olaylar.csv",
                    help="olayların yazılacağı CSV (gun_takip.py'nin olay defterinden ayrı bir biçim)")
    a = ap.parse_args()

    bos = goruntu_oku(a.bos)
    if bos is None:
        raise SystemExit("boş tepsi fotoğrafı okunamadı: " + a.bos)
    if a.hiz <= 0:
        raise SystemExit("--hiz sıfırdan büyük olmalı")
    kaynak = int(a.video) if a.video.isdigit() else a.video
    kamera = cv2.VideoCapture(kaynak)
    if not kamera.isOpened():
        raise SystemExit("video/kamera açılamadı: " + a.video)
    fps = kamera.get(cv2.CAP_PROP_FPS) or 30
    atla = max(1, int(round(fps / a.hiz)))
    # saniyede gerçekten işlenen kare: 24 kare/s videoda 5 istenirse 4,8; 2 kare/s'de 2
    sayac = AlmaSayaci(bos, birim_alan=a.birim_alan, baslangic_adet=a.baslangic,
                       firinci_tarafi=None if a.firinci == "yok" else a.firinci, fps=fps / atla,
                       iade_suresi=a.iade_suresi)
    with open(a.kayit, "w", newline="", encoding="utf-8") as f:
        yaz = csv.writer(f)
        yaz.writerow(["saniye", "olay", "adet", "net_alinan"])
        n = 0
        while True:
            ok, kare = kamera.read()
            if not ok:
                break
            n += 1
            if n % atla:
                continue
            for _, tip, adet in sayac.kare_isle(kare):
                saniye = round(n / fps, 1)
                print(f"{saniye:8.1f} s  {tip:13s} {adet}   net alınan: {sayac.sayac}")
                yaz.writerow([saniye, tip, adet, sayac.sayac])
            if a.goster:
                cv2.imshow("alma sayaci", _ciz(kare, sayac))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    kamera.release()
    cv2.destroyAllWindows()
    print("Özet:", sayac.ozet())
