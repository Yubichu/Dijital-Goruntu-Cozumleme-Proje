"""Kameradan canlı ekmek sayımı.

    python kamera.py              # bilgisayarın kamerası (0 numaralı)
    python kamera.py --kaynak 1   # ikinci kamera (ör. USB kamera)
    python kamera.py --kaynak video.mp4

Pencerede tuşlar:
    m : yöntem değiştir (YOLO <-> klasik)
    b : şu anki kareyi "boş tepsi" olarak kaydet (klasik yöntem bunu ister)
    k : bir ekmeğin boyunu ölç (klasik yöntem; isteğe bağlı ama yapışık ekmekleri daha iyi sayar)
    s : ekrandaki görüntüyü dosyaya kaydet
    q : çık (Esc ya da pencerenin X düğmesi de olur)

Klasik yöntem, boş tepsiyle karşılaştırarak saydığı için kamera
sabit durmalı: önce tepsi boşken "b"ye basın, sonra ekmekleri koyun.
Daha iyi sayım için: "b"den sonra tepsiye birbirine DEĞMEYEN birkaç ekmek koyup "k"ya basın;
bir ekmeğin alanı ölçülür ve yapışık/üst üste ekmekler bu alana göre de sayılır.
"""

import argparse
from collections import deque

import cv2
import numpy as np

import klasik_sayim
from say import MODEL


def yaz(goruntu, metin, satir):
    """Görüntünün üstündeki siyah şeride beyaz yazı yazar."""
    y = 35 + 35 * satir
    cv2.putText(goruntu, metin, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)


def yolo_ciz(model, kare, esik):
    """Kareyi YOLO ile sayar, kutuları çizer. Döndürür: (sayı, çizim)."""
    sonuc = model.predict(kare, imgsz=640, conf=esik, iou=0.6, max_det=300, verbose=False)[0]
    cizim = kare.copy()
    for x0, y0, x1, y1 in sonuc.boxes.xyxy.cpu().numpy().astype(int):
        cv2.rectangle(cizim, (x0, y0), (x1, y1), (0, 255, 0), 3)
    return len(sonuc.boxes), cizim


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Kameradan canlı ekmek sayımı.")
    ap.add_argument("--kaynak", default="0", help="kamera numarası ya da video dosyası (varsayılan 0)")
    ap.add_argument("--esik", type=float, default=0.4, help="YOLO güven eşiği (varsayılan 0.4)")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(MODEL)

    kaynak = int(a.kaynak) if a.kaynak.isdigit() else a.kaynak
    kamera = cv2.VideoCapture(kaynak)
    if not kamera.isOpened():
        raise SystemExit("Kamera/video açılamadı: " + str(a.kaynak))

    yontem = "YOLO"
    bos = None
    birim_alan = None               # bir ekmeğin alanı ("k" ile ölçülür)
    son_sayilar = deque(maxlen=5)   # sayı titremesin diye son 5 karenin ortancası gösterilir
    kayit_no = 0

    while True:
        tamam, kare = kamera.read()
        if not tamam:
            break

        if yontem == "YOLO":
            sayi, cizim = yolo_ciz(model, kare, a.esik)
        elif bos is None:
            sayi, cizim = None, kare.copy()
        else:
            sayi, cizim = klasik_sayim.ekmek_say(kare, bos, birim_alan)

        cv2.rectangle(cizim, (0, 0), (cizim.shape[1], 85), (0, 0, 0), -1)   # yazılar için siyah şerit
        if sayi is None:
            son_sayilar.clear()
            yaz(cizim, "Klasik: once tepsi bosken 'b'ye basin", 0)
        else:
            son_sayilar.append(sayi)
            yaz(cizim, yontem + " - ekmek sayisi: " + str(int(np.median(son_sayilar))), 0)
        yaz(cizim, "m: yontem  b: bos tepsi  k: ekmek boyu  s: kaydet  q: cik", 1)

        cv2.imshow("Ekmek sayaci", cizim)
        tus = cv2.waitKey(1) & 0xFF
        try:                                         # pencerenin X'ine basıldıysa pencere görünmez olur
            kapandi = cv2.getWindowProperty("Ekmek sayaci", cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            kapandi = True
        if tus in (ord("q"), ord("Q"), 27) or kapandi:
            break
        if tus == ord("m"):
            yontem = "Klasik" if yontem == "YOLO" else "YOLO"
            son_sayilar.clear()
        if tus == ord("b"):
            bos = kare.copy()
            birim_alan = None
            yontem = "Klasik"
            son_sayilar.clear()
            print("Bos tepsi kaydedildi, klasik yonteme gecildi.")
        if tus == ord("k") and bos is not None:
            # tepsideki ekmekler birbirine değmiyorsa her ayrı leke bir ekmektir
            adet, _ = klasik_sayim.ekmek_say(kare, bos)
            if adet > 0:
                birim_alan = klasik_sayim.birim_alan_olc(kare, bos, adet)
                print("Bir ekmegin alani olculdu:", adet, "ekmekten", int(birim_alan), "piksel")
        if tus == ord("s"):
            kayit_no += 1
            ad = "kamera_" + str(kayit_no) + ".jpg"
            cv2.imwrite(ad, cizim)
            print("Kaydedildi:", ad)

    kamera.release()
    cv2.destroyAllWindows()
