"""Yoğunluk haritasıyla ekmek sayan küçük PyTorch ağı paketi."""

GIRIS_GENISLIK = 384
GIRIS_YUKSEKLIK = 256

HARITA_ADIM = 4
HARITA_GENISLIK = 96
HARITA_YUKSEKLIK = 64

GAUSS_SIGMA = 2.5
HARITA_OLCEK = 100.0
SAYIM_AGIRLIK = 0.01

YASAKLI_TOHUMLAR = (2024, 77, 999)

# Yollar proje klasörüne göre: komut hangi klasörden çalıştırılırsa çalıştırılsın bulunur.
import os as _os

_PROJE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
VARSAYILAN_VERI_KLASORU = _os.path.join(_PROJE, "veri", "sentetik", "ag_egitim")
VARSAYILAN_MODEL_YOLU = _os.path.join(_PROJE, "modeller", "yogunluk_agi.pt")
