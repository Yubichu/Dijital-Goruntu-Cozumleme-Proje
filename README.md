# Mahalle Fırını Ekmek Asistanı

Dijital Görüntü Çözümleme dersi projesi. Fırının rafına / tepsisine bakan sabit bir kameradan:

- ekmekleri sayar,
- gün boyu **kaç ekmek alındığını** çıkarır,
- ertesi gün için **üretim önerisi** verir. Amaç ekmek israfını azaltmak.

Proje üç yöntemle ekmek sayıyor:

1. **Kendi sinir ağımız** (**ana model**, 09): yoğunluk haritasıyla sayan küçük bir U-Net; kendimiz kurup sıfırdan eğittik.
2. **Klasik görüntü işleme** (01-06 ve 08): eğitim yok; her adım görülebilir. Alma sayacı ve gün boyu takip bunu kullanır.
3. **Hazır model, YOLO** (07, karşılaştırma için): hazır bir nesne algılama modeli (Ultralytics YOLO11n, COCO veri setinde
   önceden eğitilmiş); kendi hazırladığımız ekmek verisiyle ince ayar (transfer öğrenme) yaptık.

## 1. Kendi sinir ağımız (ana model, yoğunluk haritası)

| Notebook | Konu |
|---|---|
| `09_yogunluk_agi.ipynb` | Kendi tasarladığımız küçük U-Net (`ag/`, ~454 bin parametre). Kutu çizmek yerine her ekmeğin yerine toplamı yaklaşık 1 olan bir tepe koymayı öğrenir; haritanın toplamı ekmek sayısıdır. Girdi: fotoğraf + boş tepsi |

Yalnız yapay sahnelerle, üç aşamada eğitildi. İlk ağ yapay testte iyi, gerçek fotoğrafta kötüydü. İkinci aşamada
eğitim sahneleri telefon çekimine benzetildi (`ag/telefon_sahne.py`: zemin, yandan bakış, lamba yansıması, kaymış
boş tepsi, kırıntı) ve eğitime ilk ağın ağırlıklarından devam edildi. Üçüncü aşamada ekmeklerin
küçük göründüğü sahneler eklendi. Ağın yapısı değişmedi. Sayarken her fotoğrafa bir düz, bir aynalı bakılıp ortalaması alınır.
Eğitim PyTorch ile yazıldı; Keras'taki `compile` / `fit` adımlarının karşılıkları 09'daki tabloda.

## 2. Klasik yöntem

| Notebook | Konu |
|---|---|
| `01_on_isleme.ipynb` | Görüntü okuma, renk uzayları, boyutlandırma, bulanıklaştırma |
| `02_ekmek_sayma.ipynb` | HSV maskesi, morfoloji, kontur ile beyaz somun sayımı |
| `03_watershed.ipynb` | Birbirine yapışık ekmekleri ayırma (watershed, çizik işaretleri) |
| `04_zaman_takibi.ipynb` | Saatlik fotoğraflardan raf doluluğu ve satış eğrisi |
| `05_uretim_onerisi.ipynb` | Ertesi gün için üretim önerisi |
| `ekmek_asistani.ipynb` | 1-5. aşamaların birleşik hali |
| `06_tum_ekmekler_klasik.ipynb` | **Bütün ekmek türleri:** boş tepsiden fark, ışık eşleme, renk farkı, gölge temizleme, boğumdan bölme |
| `08_alma_sayaci.ipynb` | **Alma / geri bırakma sayacı** ve arka arkaya dizili raflar için şerit modu |

1-5. aşamalardaki 25 tepsi fotoğrafı (`veri/raf_*`, `veri/yapisik_*`, `veri/zaman/`) yapay zekâyla üretilmiş
görüntülerdir; eski yöntemin eşikleri de bu fotoğraflara bakılarak ayarlandı. 1-5. aşamalar beyaz somun için parlaklığa dayanıyor. 6. ve 8. aşamalar her türde çalışıyor; bunun için
kurulumda **boş tepsinin** bir fotoğrafı çekilir.

## 3. Hazır model (YOLO)

| Notebook | Konu |
|---|---|
| `07_egitilmis_model.ipynb` | YOLO11n nesne algılama modeli. Yapay tepsiler, GrabCut kesitlerinden üretilen yığın / raf / vitrin sahneleri ve gerçek fotoğraflarla (Open Images, LVIS) 4 aşamada eğitildi; klasik yöntemle aynı testlerde karşılaştırılıyor |

Model boş tepsi fotoğrafına ve sabit kameraya ihtiyaç duymuyor; karışık türlerde ve yığınlarda klasik
yöntemden iyi. Bedeli eğitim verisi ve süresi; nasıl karar verdiği de görülemiyor.

## 4. Gün boyu takip ve günlük rapor

Birden çok tepsiyi aynı kameradan gün boyu izler, her satışı saatiyle bir deftere (CSV) yazar, akşam türe
göre günlük satış ve gelecek haftanın aynı günü için üretim önerisi verir (alma sayacı, 08, her tepsi için ayrı çalışır).
Ekmeğin türü görüntüden tahmin edilmez; kurulumda her tepsiye tür adı verilir. Fırıncının ekmeği hangi
kenardan koyduğu da yazılırsa (`firinci_tarafi`: ust/alt/sol/sag) o kenardan gelen ekleme satışın iadesi
sayılmaz. Yazılmazsa yalnız "3 ve daha çok ekmek birden geldiyse (aynı anda ekmek de gitmediyse) fırıncı" kuralı kullanılır; fırıncının
1-2 ekmek eklemesi o zaman müşteri iadesi sanılır (yapay videolardaki hatalı 2 tepsinin nedeni bu).

```
python bolgeler.py bos.jpg --kayit bolgeler.json            # tepsileri fareyle seç; tür, açılış adedi, fırıncının kenarı
python gun_takip.py --video 0 --bos bos.jpg --bolgeler bolgeler.json --defter olaylar.csv
python gunluk_rapor.py olaylar.csv
```

Program gün içinde kapatılıp aynı defterle yeniden açılabilir: yeni açılış yeni bir oturum başlatır
(bolgeler.json'daki başlangıç adetleri o anki tepsiyi göstermeli). Kamera hiç görüntü vermezse kapanış
sayımı yazılmaz. Kapanış saatinden sonra tepsiden alınan ekmek satış değil "toplanan" sayılır.
Her gün ayrı hesaplanır: program gece yarısını geçecek biçimde açık bırakılmamalı, her sabah yeniden başlatılmalı.

Kamera olmadan yapay bir videoyla denemek için:

```
python -m araclar.cok_tepsi_video deneme --tohum 1 --olay 10
python gun_takip.py --video deneme/video.mp4 --bos deneme/bos.png --bolgeler deneme/bolgeler.json --defter deneme/olaylar.csv --zaman 2026-12-20T07:00:00
python -m araclar.defter_karsilastir deneme/gercek.csv deneme/olaylar.csv
python gunluk_rapor.py deneme/olaylar.csv
```

Denemeyi tekrarlarken önce `deneme/olaylar.csv` silinmeli: `gun_takip.py` var olan defterin sonuna ekler.

## Nasıl çalıştırılır

Python 3.10 veya üstü (Python 3.13 ile denendi).

```
git clone https://github.com/Yubichu/Dijital-Goruntu-Cozumleme-Proje.git
cd Dijital-Goruntu-Cozumleme-Proje
python -m venv .venv                 # isteğe bağlı: ayrı bir ortam
.venv\Scripts\activate               # Windows   (Linux / macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook
```

Linux'ta `pip` ekran kartı (CUDA) sürümlü PyTorch'u indirir (birkaç GB). Ekran kartı gerekmez; daha küçük
kurulum için önce `pip install torch --index-url https://download.pytorch.org/whl/cpu`, sonra
`pip install -r requirements.txt` çalıştırılabilir. Windows ve macOS'ta bu ayar gerekmez.

Notebook'lar sırayla açılıp çalıştırılabilir (her birinde "Run All"). Hepsi depodaki dosyalarla çalışır.
Süreler (dört çekirdekli bir bilgisayarda, yaklaşık): 01-05 birkaç saniye (04 bir dakika), 06 iki-altı dakika,
07 bir dakika, 08 altı-yedi dakika, 09 bir dakika. 06, 07 ve 09'dan hangisi önce çalışırsa yapay test sahnelerini
üretir (`veri/sentetik/test_seti/`, birkaç dakika). Windows'ta değerlendirme tek çekirdekte çalıştığı için 06 daha uzun sürer.

07'nin bazı bölümleri (Open Images ve LVIS gerçek fotoğraf testleri, yapay yığın testleri) birkaç GB'lık
veri gerektirdiği için depoda yok; o hücreler "klasör yok, atlandı" yazar. Sonuçları depodaki notebook'un
çıktılarında görülebilir.

### Kendi fotoğrafınızla deneme

```
python say.py veri/raf_10.jpg                                       # yalnız hazır model (YOLO)
python say.py veri/ornek/ekmekli.jpg --bos veri/ornek/bos.jpg       # + kendi ağımız ve klasik yöntem
```

Sayı ekrana yazılır; ekmekleri işaretlenmiş görüntü `ciktilar/` klasörüne `_ag.jpg` / `_klasik.jpg` / `_yolo.jpg` ekiyle
kaydedilir (`_ag.jpg`: ağın haritası fotoğrafın üstünde, sıcak renk = ağ orada ekmek görüyor). Klasik yöntem ve yoğunluk ağı için aynı kameradan, aynı yerden çekilmiş **boş tepsi** fotoğrafı gerekir
(`veri/ornek/` içinde iki örnek çift var; bunlar da projenin yapay sahne üreticisiyle (`araclar/sentetik_veri.py`)
üretilmiş görüntülerdir: `ekmekli.jpg`/`bos.jpg` koyu tahta üstünde 7 tam buğday ekmeği,
`yapisik.jpg`/`yapisik_bos.jpg` siyah tepside birbirine değen 3 ekmek).
`veri/ornek/turler/` içinde başka ekmek türleri için de birer çift var (simit, pide, poğaça, baget, örgü çörek,
bazlama, mısır ekmeği, karışık tepsi); örneğin:

```
python say.py veri/ornek/turler/simit.jpg --bos veri/ornek/turler/simit_bos.jpg
```

Klasik yöntemin adımlarını (ışık eşleme, renk farkı, maske, boğumdan bölme, sonuç) tek resimde görmek için:

```
python adimlar.py veri/ornek/yapisik.jpg veri/ornek/yapisik_bos.jpg   # -> ciktilar/yapisik_adimlar.png
```

### Kamerayla canlı deneme

```
python kamera.py              # bilgisayarın kamerası
python kamera.py --kaynak 1   # ikinci (USB) kamera; video dosyası da verilebilir
```

Açılan pencerede ekmek sayısı canlı yazılır. Boş tepsi kaydedilene kadar YOLO sayar ve bulduklarını kutuyla işaretler;
`b` ile boş tepsi kaydedilince kendi ağımız saymaya başlar ve haritasını görüntünün üstüne çizer.
Tuşlar: `b` şu anki kareyi boş tepsi olarak kaydet, `a` kendi ağımız / klasik, `m` YOLO / klasik,
`r` tepsi sınırını fareyle seç, `k` bir ekmeğin boyunu ölç, `s` ekran görüntüsü kaydet, `q` çık.

Kendi ağımızda ve klasik yöntemde kamera sabit durmalı:
1. Tepsi boşken `b`'ye basılır.
2. `r` ile tepsinin dikdörtgeni seçilir: sayım yalnız bu dikdörtgenin içinde yapılır, el, kol ve arkadaki
   insanlar sayılmaz. Dikdörtgen tepsinin **kenarını (çerçevesini) de içine alacak** biçimde biraz geniş
   seçilmeli: klasik yöntem görüntünün kenar şeridini "boş" kabul edip eşiği oradan öğrenir.
3. İsteğe bağlı, yalnız klasik yöntem için: `a` ile klasiğe geçilir, birbirine değmeyen birkaç ekmek koyup `k`'ya basılır (bir ekmeğin alanı ölçülür; yapışık ve
   üst üste ekmekler daha iyi sayılır).
4. Ekmekler konur. **Hareketsizlik kilidi** (YOLO'da yok, o her karede sayar): görüntüde hareket varken sayı yenilenmez ("hareket var,
   bekleniyor"); görüntü yarım saniye kadar sakin kalınca yeniden sayılır.

Hazır boş tepsi fotoğrafı ve tepsi sınırı komut satırından da verilebilir:
`python kamera.py --bos bos.jpg --roi 100,80,500,350` (x, y, genişlik, yükseklik).

### Telefonun kamerasıyla ve gösterim için

Telefon (Android, "IP Webcam" uygulaması) kamera olarak kullanılabilir. Bilgisayar telefonun mobil erişim
noktasına bağlanır, uygulamada "Start server" seçilir:

```
python gosterim/telefon_kamera.py
```

Solda tepsi fotoğrafı, sağda telefonun gördüğü açılır. Telefon tepsi fotoğrafına bakarken `r` ile tepsi seçilir,
`b` ile boş tepsi kaydedilir; `1`, `2`, `3` ekmekli tepsileri gösterir (6, 12 ve 3 ekmek), `0` boş tepsiye döner.
`1` açıkken `x` fotoğraftan bir ekmek siler (müşteri almış gibi). Kameranın saydığı 6'dan 5'e inince ekranda
"Satilan: 1" yazar. Bu basit bir sayı farkıdır; eli izleyen asıl satış takibi `alma_sayaci.py`'dedir.

```
python -m araclar.cok_tepsi_video deneme --tohum 1 --olay 10    # yapay gün videosu (bir dakika kadar sürer)
python gosterim/satis_goster.py deneme                          # satışları pencerede canlı sayar
python gosterim/gun_sonu.py                                     # örnek defterden gün sonu sayfası
```

## Sonuçlar (özet)

| Test | Eski yöntem (01-05) | Klasik (06) | Hazır model, YOLO (07) | **Kendi ağımız (09)** |
|---|---|---|---|---|
| Projenin 25 fotoğrafı (beyaz somun, yapay zekâyla üretilmiş) | 25/25 ¹ | 4/25, kalibreli 9/25 ² | 24/25 ³ | 25/25 ³ (ilk ağ 6/25) |
| 210 yapay tepsi sahnesi, 15 ekmek türü | 7/210 | 128/210, kalibreli 150/210 | 203/210 ⁴ | 208/210 (ilk ağ 203/210) |
| 281 gerçek fotoğraf (LVIS doğrulama bölümü) | | uygulanamaz ⁵ | 83/281 tam doğru, ort. hata 2.1 ⁶ | ölçülmedi ⁵ |
| Evde çekilen video, 66 kare (46 boş, 20 tek ekmekli) ⁷ | | 11/66, kalibreli 55/66 | 66/66 | 66/66 (ilk ağ 18/66) |

**Bu sayılar nasıl okunmalı:**

- 210 sahnelik test seti, eğitim verisini de üreten **aynı yapay sahne üreticisinden** gelir (farklı tohum,
  aynı ekmek kesitleri ve arka plan türleri). Bu yüzden buradaki sonuçlar gerçek fırın için **iyimserdir**;
  "ağ YOLO kadar doğru" yalnız bu yapay sahneler için söylenebilir.
- "Kalibreli": kurulumda birbirine değmeyen birkaç ekmekten bir ekmeğin alanı ölçüldü (`birim_alan_olc`,
  kamerada `k` tuşu); yapışık ekmekler alandan da sayılabilir. `k` tuşu ekmek adedini klasik yöntemin
  sayımından alır: klasik yöntem açıkken (`a`), ekranda doğru sayı görünürken basılmalı.
- 210 sahnenin hepsinde 1-12 ekmek var; boş tepsi yok. "Yığın" sahnelerinin 7'si, "değen" sahnelerinin 3'ü tek ekmekli.
- ¹ Eski yöntemin eşikleri bu 25 fotoğrafa bakılarak ayarlandı. İki dosya aynı görüntüdür (`raf_10.jpg` ve
  `zaman/saat_07_10.jpg`), yani 24 farklı fotoğraf var.
- ² Bu fotoğrafların aynı kameradan çekilmiş gerçek boş tepsi hali yok (her biri ayrı üretilmiş; tepsinin
  yeri ve ışığı birebir tutmuyor). Boş tepsi yerine ekmekleri silinmiş bir görüntü (`veri/sentetik/bos_tepsi.jpg`)
  verildi; klasik yöntem boş tepsiyle birebir hizalı sabit kamera varsayar, bu yüzden sonuç zayıf.
- ³ Yapay eğitim sahnelerindeki somun kesitleri ve tepsi bu 25 fotoğraftan kesildi; yani YOLO da
  kendi ağımız da bu ekmekleri eğitimde başka arka planlarda gördü. 24/25 ve 25/25 bağımsız bir gerçek fotoğraf testi sayılmamalı.
- ⁴ YOLO'nun güven eşiği (0.4) bu test setinde seçildi (0.2-0.6 arası 200-203/210 veriyor).
- ⁵ Klasik yöntem ve ağımız boş tepsi fotoğrafı ister; internetteki fotoğrafların boş hali yok.
- ⁶ YOLO'nun eğitimde kullanılmayan gerçek fotoğraflardaki sonucu. Tam bağımsız bir test değil: bu fotoğraflar
  ara modeller arasında seçim yaparken de kullanıldı; bazıları YOLO'nun COCO ön-eğitimindeki fotoğraflarla ortak
  olabilir (COCO'da ekmek sınıfı yok).
- ⁷ Telefon elde çekildi, tek tepsi ve tek ekmek. Kareler birbirine çok benzer, 66 bağımsız deneme değildir;
  klasik yöntemin kalibrasyonu da bu karelerden biriyle yapıldı, ilk kare de hem boş tepsi fotoğrafı hem test karesi. Boş tepsi her
  karede görüntüye oturtuldu. Ölçüm: `python -m araclar.video_olc video.mp4` (video depoda değil). Video ve
  evdeki fotoğraflar eğitimde ve tur seçiminde kullanılmadı; ama ağın 2. aşamasında eklenen farklar (yansıma, zemin,
  yandan bakış) bu çekimlere bakılarak belirlendi; 3. aşamada da videoda kötüleşen iki deneme ağı alınmadı. Yani tam bağımsız bir test değil.

**Gerçek fotoğraf denemesi** (`veri/gercek/`, evde telefonla çekildi, telefon elde; boş tepsi ve ekmekli tepsi
ayrı ayrı çekildiği için tepsi iki fotoğrafta birkaç santim kayık):

| Fotoğraf | Gerçek | YOLO | Klasik (boş tepsi oturtularak) | Klasik (oturtmadan) | Kendi ağımız (ilk ağ) |
|---|---|---|---|---|---|
| `ust_ekmek.jpg` (tepeden) | 1 | 1 | 1 | 0 | 1 (3) |
| `yan_ekmek.jpg` (yandan) | 1 | 1 | 1 | 21 | 1 (3) |
| `ust_bos.jpg`, `yan_bos.jpg` (boş) | 0 | 0 | | | |

```
python say.py veri/gercek/ust_ekmek.jpg --bos veri/gercek/ust_bos.jpg
```

`say.py`, boş tepsi fotoğrafını ekmekli fotoğrafın üstüne oturtur (`klasik_sayim.bos_hizala`: iki fotoğrafta
ORB ile ortak noktalar bulunur, RANSAC ile perspektif dönüşümü hesaplanır). Sabit kamerada buna gerek yoktur
(tepsi 8 pikselden az kaymışsa dokunulmaz; 210 yapay sahnede 128 yerine 127). Aynı denemenin elde çekilmiş
videosunun sonuçları yukarıdaki tabloda (⁷). Alma sayacı görüntü sürekli oynadığı için bu videoda kullanılamadı;
onun için kamera sabitlenmelidir.

Alma sayacı (08), yapay videolarda: tepside fırıncının tarafı biliniyorsa 12 videonun 11'inde,
çok sıralı rafta 8 videonun 8'inde "net alınan ekmek" (alınan − bırakılan) tam doğru. Gün boyu takip, yan
yana üç tepsili 8 yapay videoda (24 tepsi; `araclar.cok_tepsi_video` `--tohum 1` ... `--tohum 8`, `--olay 10`):
22 tepside günün net satışı tam doğru. "Net" doğru olsa da tek tek olaylar her zaman doğru değil
(örneğin bir ekleme ile bir satışın ikisi de kaçabilir); olay eşleşmesi `araclar.defter_karsilastir` ile ayrıca ölçülür.

Ayrıntılar ve zayıf yanlar her notebook'un sonundaki "Özet" bölümünde.

## Kod

- `say.py`: tek fotoğrafta sayım (yukarıda).
- `kamera.py`: kameradan canlı sayım (yukarıda).
- `adimlar.py`: klasik yöntemin adımlarını resimler (yukarıda).
- `klasik_sayim.py`: 6. aşamanın sayım yöntemi (`ekmek_say`, `birim_alan_olc`). Tepsinin kenarına şişe, kol
  gibi bir cisim girerse (`temiz_maske`) cisim ekmek sayılmaz ve eşik bozulmaz. Cisim bir ekmeğe değiyorsa
  birlikte boğumlarından bölünür ve yalnız cismin parçası atılır; cisim ekmeklerin üstünü örterse sayı yanılabilir.
- `hareket.py`: hareketsizlik kilidi (kamera).
- `ag/`: kendi yoğunluk ağımız, ana model (09).
- `bolgeler.py`, `gun_takip.py`, `olay_defteri.py`, `gunluk_rapor.py`: gün boyu takip ve rapor (yukarıda).
- `alma_sayaci.py`: 8. aşamanın sayacı (`AlmaSayaci`, `SeritSayaci`). Komut satırından şöyle çalışır:
  ```
  python alma_sayaci.py --bos bos_tepsi.jpg --video video.mp4 --baslangic 12 --goster
  ```
- `gosterim/`: telefon kamerası, satış videosu ve gün sonu sayfası (yukarıda). [`resimler/`](resimler): örnek resimler.
- `araclar/`: test için yapay sahne, video ve raf üreticileri, değerlendirme yardımcıları, YOLO veri hazırlığı
  (`kesit_cikar.py`: gerçek fotoğraflardan GrabCut ile ekmek kesme, `yigin_uret.py`: kalabalık yığın ve raf sahneleri,
  cam yansıması, `video_olc.py`: etiketli videoda yöntemleri ölçme, `lvis_ekmek.py`: LVIS'ten eksiksiz etiketli gerçek ekmek fotoğrafları).
- `modeller/`: eğitilmiş YOLO modeli (`ekmek_yolo11n.pt`), karşılaştırma için ilk model (`ekmek_yolo11n_v1.pt`),
  eğitim kayıtları, kendi ağımız (`yogunluk_agi.pt`) ve onun ilk hali (`yogunluk_agi_eski.pt`).

## Not

Klasik yöntemin (06) ve alma sayacının (08) sonuçları **yapay** görüntü ve videolarda ölçüldü
(`araclar/sentetik_veri.py`, `video_uret.py`, `raf_uret.py`); bunlar boş tepsi fotoğrafı istediği için
internetteki fotoğraflarla test edilemedi. Kendi ağımız (09) yalnız yapay sahnelerle eğitildi; gerçek görüntüde
yalnız evdeki tek ekmekli çekimle denendi, birden çok gerçek ekmekle denenmedi.
YOLO (07) ayrıca gerçek fotoğraflarda (Open Images, LVIS) ölçüldü.
Hepsi fırının kendi kamerasıyla yeniden doğrulanmalı.

Ağımızın bilinen sınırları: tepsiyi boydan boya kaplayan tek ekmeği ikiye bölmeye yatkın (evdeki fotoğraflarda 1 diyor ama
harita toplamı 1,17 ve 1,25). İnternetten alınan, üstünde derin yarık olan tek bir ekmek
fotoğrafında da 2 dedi (YOLO 1). Girdi 384×256'ya (3:2)
getirilir (dikey fotoğraf önce döndürülür); ekmekler yarı boyda görününce doğruluk düşüyor (210 yapay sahnede 208 yerine 184).
Boş tepsi girdisinden az yararlanıyor: yerine siyah görüntü verilince 210 sahnenin 200'ü, videodaki 66 karenin
64'ü yine doğru. Yani ekmeği asıl fotoğrafın kendisinden tanıyor.

## Kaynaklar

Kullanılan kütüphaneler: OpenCV (Apache-2.0), NumPy, Matplotlib, pandas, PyTorch (BSD),
Ultralytics YOLO (AGPL-3.0; `modeller/ekmek_yolo11n*.pt` bu modelin ince ayarlı halidir).

Veri: COCO (YOLO11n'in ön-eğitimi), LVIS v1 ve Open Images V7 (ekmek etiketli gerçek fotoğraflar,
CC BY 4.0 etiketler). 25 tepsi fotoğrafı yapay zekâyla üretildi; yapay test sahneleri `araclar/sentetik_veri.py`
ile üretildi.

Yöntemler:
- Otsu eşikleme, morfoloji, kontur, uzaklık dönüşümü ve watershed: R. C. Gonzalez, R. E. Woods, *Digital Image Processing*.
- GrabCut: C. Rother, V. Kolmogorov, A. Blake, "GrabCut: Interactive Foreground Extraction using Iterated Graph Cuts", SIGGRAPH 2004.
- YOLO: J. Redmon vd., "You Only Look Once", CVPR 2016; Ultralytics YOLO11 (G. Jocher vd.).
- U-Net: O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015.
- Yoğunluk haritasıyla sayma: V. Lempitsky, A. Zisserman, "Learning To Count Objects in Images", NIPS 2010;
  Y. Li vd., "CSRNet", CVPR 2018. Ağımız (`ag/`) bu fikri izleyen küçük bir U-Net'tir; boş tepsiyi ek girdi
  olarak alması ve boyutları bu projeye göre seçildi.
