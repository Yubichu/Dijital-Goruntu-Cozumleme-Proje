"""Etiketli bir videoda üç yöntemi kare kare ölçer: klasik, YOLO ve kendi yoğunluk ağımız.

    python -m araclar.video_olc video.mp4 --bos-kareler 0-54,207-241 --tek-ekmek 122-160

Videonun ilk karesi boş tepsi fotoğrafı sayılır; elde çekilen videoda tepsi oynadığı için
her karede şimdiki görüntünün üstüne oturtulur (klasik_sayim.bos_hizala). Kareler ikişer atlanarak alınır.
Varsayılan aralıklar README'deki deneme videosununkilerdir.
"""

import argparse

import cv2

import klasik_sayim
from ag.cikarim import ekmek_say_ag
from ag.model import model_yukle


def aralik_coz(metin):
    """'0-54,207-241' -> ikişer atlayan kare numaraları."""
    kareler = []
    for parca in metin.split(","):
        bas, son = [int(v) for v in parca.split("-")]
        kareler += range(bas, son + 1, 2)
    return kareler


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Etiketli videoda üç yöntemi ölçer.")
    ap.add_argument("video")
    ap.add_argument("--bos-kareler", default="0-54,207-241", help="tepsinin boş olduğu kareler")
    ap.add_argument("--tek-ekmek", default="122-160", help="tepside tek ekmek olan kareler")
    ap.add_argument("--ag", nargs="*", default=["modeller/yogunluk_agi_eski.pt", "modeller/yogunluk_agi.pt"],
                    help="ölçülecek ağ dosyaları")
    a = ap.parse_args()

    video = cv2.VideoCapture(a.video)
    kareler = []
    while True:
        tamam, kare = video.read()
        if not tamam:
            break
        kareler.append(klasik_sayim.kucult(kare))
    if not kareler:
        raise SystemExit("Video okunamadı: " + a.video)

    gorevler = [(i, 0) for i in aralik_coz(a.bos_kareler)] + [(i, 1) for i in aralik_coz(a.tek_ekmek)]
    if max(i for i, _ in gorevler) >= len(kareler):
        raise SystemExit("Videoda yalnız " + str(len(kareler)) + " kare var; aralıkları düzeltin")
    ciftler = [(kareler[i], klasik_sayim.bos_hizala(kareler[i], kareler[0])[0], gercek) for i, gercek in gorevler]

    # bir ekmeğin alanı, tek ekmekli karelerin ortasındakinden ölçülür (kamera.py'deki "k" tuşu gibi)
    tekler = [c for c in ciftler if c[2] == 1]
    try:
        birim = klasik_sayim.birim_alan_olc(tekler[len(tekler) // 2][0], tekler[len(tekler) // 2][1], 1)
    except ValueError:
        print("Kalibrasyon karesinde ekmek bulunamadı; kalibreli ölçüm kalibresizle aynı olacak")
        birim = None

    yontemler = {"Klasik": lambda g, b: klasik_sayim.ekmek_say(g, b)[0],
                 "Klasik, kalibreli": lambda g, b: klasik_sayim.ekmek_say(g, b, birim)[0]}
    for yol in a.ag:
        yontemler["Yoğunluk ağı " + yol] = lambda g, b, m=model_yukle(yol): ekmek_say_ag(g, b, m)
    try:
        from ultralytics import YOLO
        from say import MODEL
        yolo = YOLO(MODEL)
        yontemler["YOLO"] = lambda g, b: len(yolo.predict(g, imgsz=640, conf=0.4, iou=0.6, verbose=False)[0].boxes)
    except ImportError:
        print("ultralytics kurulu değil, YOLO atlandı")

    for ad, say in yontemler.items():
        dogru = {0: 0, 1: 0}
        for g, b, gercek in ciftler:
            dogru[gercek] += int(say(g, b) == gercek)
        print(ad.ljust(48), "boş", dogru[0], "/", len(ciftler) - len(tekler),
              "| tek ekmek", dogru[1], "/", len(tekler), "| toplam", sum(dogru.values()), "/", len(ciftler))
