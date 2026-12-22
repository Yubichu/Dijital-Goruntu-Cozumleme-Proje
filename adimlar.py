"""Klasik yöntemin adımlarını tek tek resimler (anlatım için).

    python adimlar.py veri/ornek/ekmekli.jpg veri/ornek/bos.jpg

ciktilar/ klasörüne "_adimlar.png" ekiyle 6 resimlik bir tablo kaydeder. Her resmin başlığında
o adımı yapan klasik_sayim.py fonksiyonunun adı yazar.
"""

import argparse
import os

import cv2
import matplotlib
matplotlib.use("Agg")                  # pencere açmadan dosyaya çiz
import matplotlib.pyplot as plt
import numpy as np

import klasik_sayim as ks


def adimlari_ciz(goruntu, bos, cikti):
    g = ks.kucult(goruntu)
    b = ks.bos_kucult(bos, g)

    # ara sonuçlar sayımın kendisinden alınır: resimler gerçekten sayılan adımları gösterir
    sayi, sonuc, ayr = ks.ekmek_say(goruntu, bos, ayrinti=True)
    b_eslenmis = ayr["bos_eslenmis"]                   # 1. boş tepsi, şimdiki ışığa benzetilmiş
    fark = ks.renk_farki(g, b_eslenmis)                # 2. her pikselde renk ne kadar değişmiş
    _, etiket = ks.bloklari_bul(ayr["maske"])          # 3. değişen yerler: ekmek maskesindeki ayrı parçalar
    parcalar = np.zeros_like(g)
    renkler = plt.cm.tab10(np.arange(10))[:, 2::-1] * 255      # OpenCV sırası: mavi, yeşil, kırmızı
    k = 0
    for bl in ayr["bloklar"]:                          # 4. boğumdan bölme (çok küçük parçalar sayılmaz)
        for p in ks.bogumdan_bol((etiket == bl["no"]).astype(np.uint8)):
            if int(p.sum()) not in bl["parca_alanlari"]:
                continue
            parcalar[p > 0] = renkler[k % 10]
            k += 1

    resimler = [
        (b, "1) Boş tepsi (kurulumda bir kez çekilir)"),
        (g, "2) Şimdiki fotoğraf"),
        (b_eslenmis, "3) Boş tepsi, şimdiki ışığa uyduruldu\nisik_esle()"),
        (fark, "4) Renk farkı (açık renk = çok değişmiş)\nrenk_farki()"),
        (parcalar, "5) Ekmek maskesi, yapışıklar boğumdan bölündü\nekmek_maskesi() + bogumdan_bol()"),
        (sonuc, "6) Sonuç: " + str(sayi) + " ekmek\nekmek_say()"),
    ]
    fig, eksenler = plt.subplots(2, 3, figsize=(15, 7.5))
    for eksen, (resim, baslik) in zip(eksenler.ravel(), resimler):
        if resim.ndim == 2:
            eksen.imshow(resim, cmap="inferno")
        else:
            eksen.imshow(cv2.cvtColor(resim, cv2.COLOR_BGR2RGB))
        eksen.set_title(baslik, fontsize=11)
        eksen.axis("off")
    fig.tight_layout()
    fig.savefig(cikti, dpi=110)
    plt.close(fig)
    return sayi


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Klasik yöntemin adımlarını resimler.")
    ap.add_argument("foto", help="ekmekli fotoğraf")
    ap.add_argument("bos", help="aynı yerden çekilmiş boş tepsi fotoğrafı")
    a = ap.parse_args()

    goruntu, bos = ks.goruntu_oku(a.foto), ks.goruntu_oku(a.bos)
    if goruntu is None or bos is None:
        raise SystemExit("Fotoğraf okunamadı.")
    os.makedirs("ciktilar", exist_ok=True)   # veri/ klasörü test fotoğraflarına ayrılmış
    cikti = os.path.join("ciktilar", os.path.splitext(os.path.basename(a.foto))[0] + "_adimlar.png")
    print("Klasik:", adimlari_ciz(goruntu, bos, cikti), "ekmek  ->", cikti)
