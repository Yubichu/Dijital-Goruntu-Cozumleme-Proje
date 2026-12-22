"""Yan yana üç tepsinin videosunu ve gerçek olay defterini üretir.

    cd proje
    python -m araclar.cok_tepsi_video deneme --tohum 1 --olay 10

Her tepsi ayrı tohumla üretilir; kolların hepsi alttan girer (tezgâhtar).
"""

import argparse
import json
import os
from datetime import datetime, timedelta

import numpy as np

import olay_defteri
from araclar.video_uret import video_kaydet, video_uret
from klasik_sayim import goruntu_yaz

BASLANGIC = datetime(2026, 12, 20, 7, 0, 0)
FPS = 5
ESLEME = {"alindi": "satis", "birakildi": "iade", "eklendi": "ekleme"}


def _zaman(kare_no):
    """Kare numarasını defterin zaman biçimine çevirir."""
    return (BASLANGIC + timedelta(seconds=int(round(kare_no / FPS)))).strftime("%Y-%m-%dT%H:%M:%S")


def cok_tepsi_uret(tohum, turler=("beyaz_somun", "cavdar", "kepekli_somun"), olay_sayisi=10):
    """Her tür için bir tepsi üretir; videoları yan yana birleştirir."""
    videolar, boslar, bolgeler, gercek = [], [], [], []
    for sira, tur in enumerate(turler):
        rng = np.random.default_rng(tohum * 100 + sira)
        kareler, olaylar, bilgi = video_uret(rng, tur=tur, olay_sayisi=olay_sayisi,
                                             firinci_ust=False)
        videolar.append(kareler)
        boslar.append(bilgi["bos"])
        ad = "T%d" % (sira + 1)
        yukseklik, genislik = bilgi["bos"].shape[:2]
        bolgeler.append({"ad": ad, "tur": tur, "roi": [sira * genislik, 0, genislik, yukseklik],
                         "baslangic": int(bilgi["baslangic"])})
        gercek.append({"zaman": _zaman(0), "bolge": ad, "tur": tur,
                       "olay": "acilis", "adet": int(bilgi["baslangic"])})
        for kare_no, olay, adet in olaylar:
            if olay in ESLEME:              # dokundu ve kaydirdi deftere yazılmaz
                gercek.append({"zaman": _zaman(kare_no), "bolge": ad, "tur": tur,
                               "olay": ESLEME[olay], "adet": int(adet)})
        gercek.append({"zaman": _zaman(len(kareler) - 1), "bolge": ad, "tur": tur,
                       "olay": "kapanis", "adet": int(bilgi["son"])})

    uzunluk = max(len(v) for v in videolar)
    # kısa video son karesiyle uzatılır; ek kopya çıkarılmaz
    kareler = [np.hstack([v[i] if i < len(v) else v[-1] for v in videolar])
               for i in range(uzunluk)]
    bos = np.hstack(boslar)
    return kareler, bos, bolgeler, gercek


def main():
    ap = argparse.ArgumentParser(description="Çok tepsi deneme videosu üretir.")
    ap.add_argument("hedef", help="çıktı klasörü")
    ap.add_argument("--tohum", type=int, default=1)
    ap.add_argument("--olay", type=int, default=10)
    secenek = ap.parse_args()

    kareler, bos, bolgeler, gercek = cok_tepsi_uret(secenek.tohum, olay_sayisi=secenek.olay)
    os.makedirs(secenek.hedef, exist_ok=True)
    video_kaydet(kareler, os.path.join(secenek.hedef, "video.mp4"), fps=FPS)
    goruntu_yaz(os.path.join(secenek.hedef, "bos.png"), bos)
    with open(os.path.join(secenek.hedef, "bolgeler.json"), "w", encoding="utf-8") as f:
        json.dump({"bolgeler": bolgeler}, f, ensure_ascii=False, indent=2)
    defter = os.path.join(secenek.hedef, "gercek.csv")
    if os.path.exists(defter):
        os.remove(defter)
    olay_defteri.ekle(defter, gercek)


if __name__ == "__main__":
    main()