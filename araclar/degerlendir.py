"""Bir sayma fonksiyonunu sentetik test setinde ölçer.

sayma_fn(goruntu, bos_tepsi, etiket) -> ekmek sayısı (int)
etiket: o sahnenin etiketler.json kaydı (ör. etiket["tur"] ile kalibrasyon seçilebilir)
"""

import json
import multiprocessing
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

_fn = None
_klasor = None


def _oku(dosya):
    """Türkçe karakterli yolda da çalışan imread (Windows'ta cv2.imread açamaz)."""
    return cv2.imdecode(np.fromfile(dosya, np.uint8), cv2.IMREAD_COLOR)


def _calistir(e):
    g = _oku(os.path.join(_klasor, e["dosya"]))
    b = _oku(os.path.join(_klasor, e["bos"]))
    try:
        return int(_fn(g, b, e))
    except Exception as hata:   # hata çıkan sahne -1 sayılır: boş tepside bile doğru sayılmaz
        print("HATA", e["dosya"], type(hata).__name__, hata, flush=True)
        return -1


def degerlendir(sayma_fn, klasor, islemci=4):
    """Her sahne için (etiket, bulunan) listesi döndürür.
    Linux'ta 'islemci' kadar paralel çalışır; Windows/macOS'ta sırayla çalışır (orada alt işlemler
    notebook'ta tanımlanmış fonksiyonları göremez). Bir sahnede hata çıkarsa ekrana "HATA" satırı
    yazılır ve o sahne yanlış sayılır (notebook çıktılarında HATA satırı yok)."""
    global _fn, _klasor
    _fn, _klasor = sayma_fn, klasor
    etiketler = json.load(open(os.path.join(klasor, "etiketler.json"), encoding="utf-8"))
    if islemci > 1 and sys.platform.startswith("linux"):   # macOS'ta fork OpenCV ile çökebilir
        with multiprocessing.get_context("fork").Pool(islemci) as havuz:
            bulunan = havuz.map(_calistir, etiketler, chunksize=2)
    else:
        bulunan = [_calistir(e) for e in etiketler]
    return list(zip(etiketler, bulunan))


def ozet(sonuclar, anahtar="tur"):
    """anahtar'a göre gruplanmış: (doğru sayılan, toplam, ortalama mutlak hata)."""
    gruplar = defaultdict(list)
    for e, n in sonuclar:
        gruplar[e[anahtar]].append((e["sayi"], n))
        gruplar["HEPSİ"].append((e["sayi"], n))
    tablo = {}
    for k, v in gruplar.items():
        dogru = sum(1 for g, n in v if g == n)
        mae = sum(abs(g - n) for g, n in v) / len(v)
        tablo[k] = (dogru, len(v), mae)
    return tablo


def yazdir(tablolar, basliklar, anahtar_adi="Tür"):
    """Birden fazla yöntemin özet tablosunu yan yana yazdırır."""
    anahtarlar = [k for k in tablolar[0] if k != "HEPSİ"] + ["HEPSİ"]
    satir = f"{anahtar_adi:<16}"
    for b in basliklar:
        satir += f" | {b:>20}"
    print(satir)
    print("-" * len(satir))
    for k in anahtarlar:
        satir = f"{k:<16}"
        for t in tablolar:
            d, n, mae = t.get(k, (0, 0, 0))
            satir += f" | {d:>3}/{n:<3} hata {mae:5.2f}  "
        print(satir)
