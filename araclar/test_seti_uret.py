"""Sabit tohumla sentetik test seti üretir (her çalıştırmada aynı görüntüler çıkar).

    python -m araclar.test_seti_uret HEDEF_KLASOR [--adet-tur-basina 4] [--tohum 2024]

Her sahne için:
    HEDEF/goruntu_0000.jpg : kameranın çektiği fotoğraf (ışığı bozulmuş olabilir)
    HEDEF/bos_0000.jpg     : aynı tepsinin boş hali (kurulumda bir kez çekilen fotoğraf)
    HEDEF/etiketler.json   : her sahnenin gerçek ekmek sayısı, türleri ve ekmeklerin
                             çokgen (polygon) sınırları
Görüntüler depoya konmaz (çok yer kaplar); bu komutla yeniden üretilir.
"""

import argparse
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from araclar.sentetik_veri import TURLER, sahne_uret, jpeg
from klasik_sayim import goruntu_yaz          # Windows'ta Türkçe karakterli klasöre de yazar


def _cokgenler(maskeler):
    sonuc = []
    for m in maskeler:
        konturlar, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        konturlar = [c for c in konturlar if cv2.contourArea(c) > 50]
        sonuc.append([c.reshape(-1, 2).tolist() for c in konturlar])
    return sonuc


def _tek_sahne(is_bilgisi):
    i, tohum, tur, dizilim, karisik, hedef = is_bilgisi
    rng = np.random.default_rng([tohum, i])
    adet = int(rng.integers(1, 13))
    goruntu, bos, maskeler, turler, bilgi = sahne_uret(rng, tur=tur, adet=adet, dizilim=dizilim,
                                                       karisik=karisik)
    kalite = int(rng.integers(75, 96))
    for ad, resim, k in ((f"goruntu_{i:04d}.jpg", jpeg(goruntu, kalite), 97), (f"bos_{i:04d}.jpg", bos, 93)):
        if not goruntu_yaz(os.path.join(hedef, ad), resim, [cv2.IMWRITE_JPEG_QUALITY, k]):
            raise OSError("yazılamadı: " + os.path.join(hedef, ad))
    return {
        "dosya": f"goruntu_{i:04d}.jpg",
        "bos": f"bos_{i:04d}.jpg",
        "sayi": len(maskeler),
        "turler": turler,
        "tur": bilgi["tur"],
        "dizilim": bilgi["dizilim"],
        "arka": bilgi["arka"],
        "isik": bilgi.get("isik"),
        "cokgenler": _cokgenler(maskeler),
    }


def uret(hedef, adet_tur_basina=4, karisik_adet=30, tohum=2024, islemci=4):
    os.makedirs(hedef, exist_ok=True)
    isler = []
    i = 0
    for tur in TURLER:
        for dizilim in ("ayrik", "degen", "yigin"):
            for _ in range(adet_tur_basina):
                isler.append((i, tohum, tur, dizilim, False, hedef))
                i += 1
    for k in range(karisik_adet):
        dizilim = ("ayrik", "degen", "yigin")[k % 3]
        isler.append((i, tohum, None, dizilim, True, hedef))
        i += 1
    with Pool(islemci) as havuz:
        etiketler = havuz.map(_tek_sahne, isler, chunksize=2)
    with open(os.path.join(hedef, "etiketler.json"), "w", encoding="utf-8") as f:
        json.dump(etiketler, f)
    return etiketler


def kalibrasyon_olc(tohum=999, adet=5):
    """Her ekmek türü için 'kurulum' fotoğrafı üretip klasik_sayim.birim_alan_olc ile bir ekmeğin
    alanını ölçer (fırıncının kurulumda tepsiye birkaç ekmeği ayrık koyması gibi)."""
    from araclar.sentetik_veri import TURLER
    import klasik_sayim
    sonuc = {}
    for sira, tur in enumerate(TURLER):
        rng = np.random.default_rng([tohum, sira])
        g, b, maskeler, _, _ = sahne_uret(rng, tur=tur, adet=adet, dizilim="ayrik", arka="kagit", isik=False)
        sonuc[tur] = klasik_sayim.birim_alan_olc(g, b, len(maskeler))
    return sonuc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("hedef")
    ap.add_argument("--adet-tur-basina", type=int, default=4)
    ap.add_argument("--karisik", type=int, default=30)
    ap.add_argument("--tohum", type=int, default=2024)
    ap.add_argument("--islemci", type=int, default=4)
    a = ap.parse_args()
    e = uret(a.hedef, a.adet_tur_basina, a.karisik, a.tohum, a.islemci)
    print(len(e), "sahne üretildi ->", a.hedef)

