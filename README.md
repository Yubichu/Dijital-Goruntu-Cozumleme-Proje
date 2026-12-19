# Mahalle Fırını Ekmek Asistanı

Dijital Görüntü Çözümleme dersi projesi. Fırının rafına / tepsisine bakan sabit bir kameradan:

- ekmekleri sayar,
- gün boyu **kaç ekmek alındığını** çıkarır,
- ertesi gün için **üretim önerisi** verir. Amaç ekmek israfını azaltmak.

Proje iki yöntemle ekmek sayıyor:

1. **Klasik görüntü işleme** (ana yöntem, 01-06 ve 08): eğitim yok; her adım görülebilir.
2. **Eğitilmiş model, YOLO** (07): aynı işi yapay zekâyla yapıyor; klasik yöntemle karşılaştırılıyor.

## 1. Klasik yöntem

| Notebook | Konu |
|---|---|
| `01_on_isleme.ipynb` | Görüntü okuma, renk uzayları, boyutlandırma, bulanıklaştırma |
| `02_ekmek_sayma.ipynb` | HSV maskesi, morfoloji, kontur ile beyaz somun sayımı |
| `03_watershed.ipynb` | Birbirine yapışık ekmekleri ayırma (watershed, çizik işaretleri) |
| `04_zaman_takibi.ipynb` | Saatlik fotoğraflardan raf doluluğu ve satış eğrisi |
| `05_uretim_onerisi.ipynb` | Ertesi gün için üretim önerisi |
| `ekmek_asistani.ipynb` | 1-5. aşamaların birleşik hali |
| `06_tum_ekmekler_klasik.ipynb` | **Bütün ekmek türleri:** boş tepsiden fark, ışık eşleme, renk + doku farkı, gölge temizleme, boğumdan bölme |
| `08_alma_sayaci.ipynb` | **Alma / geri bırakma sayacı** ve arka arkaya dizili raflar için şerit modu |

1-5. aşamalar beyaz somun için parlaklığa dayanıyor. 6. ve 8. aşamalar her türde çalışıyor; bunun için
kurulumda **boş tepsinin** bir fotoğrafı çekilir.

## 2. Eğitilmiş model (YOLO)

| Notebook | Konu |
|---|---|
| `07_egitilmis_model.ipynb` | YOLO11n nesne algılama modeli. Yapay tepsiler, GrabCut kesitlerinden üretilen yığın / raf / vitrin sahneleri ve gerçek fotoğraflarla (Open Images, LVIS) 4 aşamada eğitildi; klasik yöntemle aynı testlerde karşılaştırılıyor |

Model boş tepsi fotoğrafına ve sabit kameraya ihtiyaç duymuyor; karışık türlerde ve yığınlarda klasik
yöntemden iyi. Bedeli eğitim verisi ve süresi; nasıl karar verdiği de görülemiyor.

## Kod

- `klasik_sayim.py`: 6. aşamanın sayım yöntemi (`ekmek_say`, `birim_alan_olc`).
- `alma_sayaci.py`: 8. aşamanın sayacı (`AlmaSayaci`, `SeritSayaci`). Komut satırından şöyle çalışır:
  ```
  python alma_sayaci.py --bos bos_tepsi.jpg --video video.mp4 --baslangic 12 --goster
  ```
- `araclar/`: test için yapay sahne, video ve raf üreticileri, değerlendirme yardımcıları, YOLO veri hazırlığı
  (`kesit_cikar.py`: gerçek fotoğraflardan GrabCut ile ekmek kesme, `yigin_uret.py`: kalabalık yığın ve raf sahneleri,
  cam yansıması, `lvis_ekmek.py`: LVIS'ten eksiksiz etiketli gerçek ekmek fotoğrafları).
- `modeller/`: eğitilmiş model (`ekmek_yolo11n.pt`), karşılaştırma için ilk model (`ekmek_yolo11n_v1.pt`) ve eğitim kayıtları.

## Kurulum

```
pip install -r requirements.txt
```

`ultralytics` yalnız 7. aşama için gerekir.

## Not

6. ve 8. aşamaların sonuçları **yapay** görüntü ve videolarda ölçüldü (`araclar/sentetik_veri.py`,
`video_uret.py`, `raf_uret.py`); bunlar için boş tepsi fotoğrafı gerektiğinden gerçek fotoğraf testi yok.
7. aşamadaki model ayrıca gerçek fotoğraflarda (Open Images, LVIS) ölçüldü. Hepsi fırının kendi
kamerasıyla yeniden doğrulanmalı.
