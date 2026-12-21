# Mahalle Fırını Ekmek Asistanı

Dijital Görüntü Çözümleme dersi projesi. Fırının rafına / tepsisine bakan sabit bir kameradan:

- ekmekleri sayar,
- gün boyu **kaç ekmek alındığını** çıkarır,
- ertesi gün için **üretim önerisi** verir. Amaç ekmek israfını azaltmak.

Proje üç yöntemle ekmek sayıyor:

1. **Klasik görüntü işleme** (ana yöntem, 01-06 ve 08): eğitim yok; her adım görülebilir.
2. **Eğitilmiş model, YOLO** (07): hazır bir nesne algılama mimarisi, kendi ekmek verimizle eğitildi.
3. **Kendi sinir ağımız** (09): yoğunluk haritasıyla sayan küçük bir ağ; kendimiz tasarlayıp sıfırdan eğittik.

## 1. Klasik yöntem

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

1-5. aşamalar beyaz somun için parlaklığa dayanıyor. 6. ve 8. aşamalar her türde çalışıyor; bunun için
kurulumda **boş tepsinin** bir fotoğrafı çekilir.

## 2. Eğitilmiş model (YOLO)

| Notebook | Konu |
|---|---|
| `07_egitilmis_model.ipynb` | YOLO11n nesne algılama modeli. Yapay tepsiler, GrabCut kesitlerinden üretilen yığın / raf / vitrin sahneleri ve gerçek fotoğraflarla (Open Images, LVIS) 4 aşamada eğitildi; klasik yöntemle aynı testlerde karşılaştırılıyor |

Model boş tepsi fotoğrafına ve sabit kameraya ihtiyaç duymuyor; karışık türlerde ve yığınlarda klasik
yöntemden iyi. Bedeli eğitim verisi ve süresi; nasıl karar verdiği de görülemiyor.

## 3. Kendi sinir ağımız (yoğunluk haritası)

| Notebook | Konu |
|---|---|
| `09_yogunluk_agi.ipynb` | Kendi tasarladığımız küçük U-Net (`ag/`, ~454 bin parametre). Kutu çizmek yerine her ekmeğin yerine toplamı 1 olan bir tepe koyan harita üretir; haritanın toplamı ekmek sayısıdır. Girdi: fotoğraf + boş tepsi. Yapay sahnelerle sıfırdan eğitildi |

## 4. Gün boyu takip ve günlük rapor

Birden çok tepsiyi aynı kameradan gün boyu izler, her satışı saatiyle bir deftere (CSV) yazar, akşam türe
göre günlük satış ve gelecek haftanın aynı günü için üretim önerisi verir (alma sayacı, 08, her tepsi için ayrı çalışır).
Ekmeğin türü görüntüden tahmin edilmez; kurulumda her tepsiye tür adı verilir.

```
python bolgeler.py bos.jpg --kayit bolgeler.json            # tepsileri fareyle seç, tür ve açılış adedini yaz
python gun_takip.py --video 0 --bos bos.jpg --bolgeler bolgeler.json --defter olaylar.csv
python gunluk_rapor.py olaylar.csv
```

Kamera olmadan yapay bir videoyla denemek için:

```
python -m araclar.cok_tepsi_video deneme --tohum 1 --olay 10
python gun_takip.py --video deneme/video.mp4 --bos deneme/bos.png --bolgeler deneme/bolgeler.json --defter deneme/olaylar.csv --zaman 2026-12-20T07:00:00
python -m araclar.defter_karsilastir deneme/gercek.csv deneme/olaylar.csv
python gunluk_rapor.py deneme/olaylar.csv
```

## Nasıl çalıştırılır

Python 3.10 veya üstü (Python 3.13 ile denendi).

```
git clone https://github.com/Yubichu/Dijital-Goruntu-Cozumleme-Proje.git
cd Dijital-Goruntu-Cozumleme-Proje
pip install -r requirements.txt
jupyter notebook
```

Notebook'lar sırayla açılıp çalıştırılabilir (her birinde "Run All"). Hepsi depodaki dosyalarla çalışır.
Süreler (sıradan bir dizüstü bilgisayarda, yaklaşık): 01-05 birkaç saniye, 06 iki dakika, 07 bir dakika,
08 altı-yedi dakika, 09 yarım dakika. 06 ilk çalıştığında yapay test sahnelerini üretir (`veri/sentetik/test_seti/`).

07'nin bazı bölümleri (Open Images ve LVIS gerçek fotoğraf testleri, yapay yığın testleri) birkaç GB'lık
veri gerektirdiği için depoda yok; o hücreler "klasör yok, atlandı" yazar. Sonuçları depodaki notebook'un
çıktılarında görülebilir.

### Kendi fotoğrafınızla deneme

```
python say.py veri/raf_10.jpg                                       # eğitilmiş model (YOLO)
python say.py veri/ornek/ekmekli.jpg --bos veri/ornek/bos.jpg       # + klasik yöntem ve yoğunluk ağı
```

Sayı ekrana yazılır; ekmekleri işaretlenmiş görüntü fotoğrafın yanına `_yolo.jpg` / `_klasik.jpg` ekiyle
kaydedilir. Klasik yöntem ve yoğunluk ağı için aynı kameradan, aynı yerden çekilmiş **boş tepsi** fotoğrafı gerekir
(`veri/ornek/` içinde iki örnek çift var: `ekmekli.jpg`/`bos.jpg` koyu tahta üstünde 7 tam buğday ekmeği,
`yapisik.jpg`/`yapisik_bos.jpg` siyah tepside birbirine değen 3 ekmek).
`veri/ornek/turler/` içinde başka ekmek türleri için de birer çift var (simit, pide, poğaça, baget, örgü çörek,
bazlama, mısır ekmeği, karışık tepsi); örneğin:

```
python say.py veri/ornek/turler/simit.jpg --bos veri/ornek/turler/simit_bos.jpg
```

Klasik yöntemin adımlarını (ışık eşleme, renk farkı, maske, boğumdan bölme, sonuç) tek resimde görmek için:

```
python adimlar.py veri/ornek/yapisik.jpg veri/ornek/yapisik_bos.jpg   # -> veri/ornek/yapisik_adimlar.png
```

### Kamerayla canlı deneme

```
python kamera.py              # bilgisayarın kamerası
python kamera.py --kaynak 1   # ikinci (USB) kamera; video dosyası da verilebilir
```

Açılan pencerede ekmek sayısı canlı yazılır, YOLO'nun bulduğu ekmekler kutuyla işaretlenir.
Tuşlar: `m` YOLO / klasik, `a` klasik / yoğunluk ağı, `b` şu anki kareyi boş tepsi olarak kaydet,
`r` tepsi sınırını fareyle seç, `k` bir ekmeğin boyunu ölç, `s` ekran görüntüsü kaydet, `q` çık.

Klasik yöntemde ve ağda kamera sabit durmalı:
1. Tepsi boşken `b`'ye basılır.
2. `r` ile tepsinin dikdörtgeni seçilir: sayım yalnız bu dikdörtgenin içinde yapılır, el, kol ve arkadaki
   insanlar sayılmaz.
3. İsteğe bağlı: birbirine değmeyen birkaç ekmek koyup `k`'ya basılır (bir ekmeğin alanı ölçülür; yapışık ve
   üst üste ekmekler daha iyi sayılır).
4. Ekmekler konur. **Hareketsizlik kilidi:** görüntüde hareket varken sayı yenilenmez ("hareket var,
   bekleniyor"); görüntü yarım saniye kadar sakin kalınca yeniden sayılır.

Hazır boş tepsi fotoğrafı ve tepsi sınırı komut satırından da verilebilir:
`python kamera.py --bos bos.jpg --roi 100,80,500,350` (x, y, genişlik, yükseklik).

## Sonuçlar (özet)

| Test | Eski yöntem (02-03) | Klasik (06) | YOLO (07) | Yoğunluk ağı (09) |
|---|---|---|---|---|
| Projenin 25 fotoğrafı (beyaz somun) | 25/25 | | 24/25 | |
| 210 yapay tepsi sahnesi, 15 ekmek türü | 7/210 | 148/210 | 203/210 | 203/210 |
| 281 gerçek fotoğraf (LVIS, eğitimde kullanılmadı) | | uygulanamaz* | 83/281 tam doğru, ort. hata 2.1 | uygulanamaz* |

\* Klasik yöntem ve yoğunluk ağı boş tepsi fotoğrafı ister; internetteki fotoğrafların boş hali yok.

Alma sayacı (08), yapay videolarda: tepside fırıncının tarafı biliniyorsa 12 videonun 11'inde,
çok sıralı rafta 8 videonun 8'inde "net alınan ekmek" tam doğru. Gün boyu takip, yan yana üç tepsili
8 yapay videoda (24 tepsi): 22 tepside günün net satışı tam doğru.

Ayrıntılar ve zayıf yanlar her notebook'un sonundaki "Özet" bölümünde.

## Kod

- `say.py`: tek fotoğrafta sayım (yukarıda).
- `kamera.py`: kameradan canlı sayım (yukarıda).
- `adimlar.py`: klasik yöntemin adımlarını resimler (yukarıda).
- `klasik_sayim.py`: 6. aşamanın sayım yöntemi (`ekmek_say`, `birim_alan_olc`). Tepsinin kenarına şişe, kol
  gibi bir cisim girerse (`temiz_maske`) cisim ekmek sayılmaz ve eşik bozulmaz.
- `hareket.py`: hareketsizlik kilidi (kamera).
- `ag/`: kendi yoğunluk ağımız (09).
- `bolgeler.py`, `gun_takip.py`, `olay_defteri.py`, `gunluk_rapor.py`: gün boyu takip ve rapor (yukarıda).
- `alma_sayaci.py`: 8. aşamanın sayacı (`AlmaSayaci`, `SeritSayaci`). Komut satırından şöyle çalışır:
  ```
  python alma_sayaci.py --bos bos_tepsi.jpg --video video.mp4 --baslangic 12 --goster
  ```
- `araclar/`: test için yapay sahne, video ve raf üreticileri, değerlendirme yardımcıları, YOLO veri hazırlığı
  (`kesit_cikar.py`: gerçek fotoğraflardan GrabCut ile ekmek kesme, `yigin_uret.py`: kalabalık yığın ve raf sahneleri,
  cam yansıması, `lvis_ekmek.py`: LVIS'ten eksiksiz etiketli gerçek ekmek fotoğrafları).
- `modeller/`: eğitilmiş YOLO modeli (`ekmek_yolo11n.pt`), karşılaştırma için ilk model (`ekmek_yolo11n_v1.pt`),
  eğitim kayıtları ve yoğunluk ağı (`yogunluk_agi.pt`).

## Not

Klasik yöntemin (06) ve alma sayacının (08) sonuçları **yapay** görüntü ve videolarda ölçüldü
(`araclar/sentetik_veri.py`, `video_uret.py`, `raf_uret.py`); bunlar boş tepsi fotoğrafı istediği için
internetteki fotoğraflarla test edilemedi; yoğunluk ağı (09) da yalnız yapay sahnelerle eğitilip ölçüldü.
YOLO (07) ayrıca gerçek fotoğraflarda (Open Images, LVIS) ölçüldü.
Hepsi fırının kendi kamerasıyla yeniden doğrulanmalı.
