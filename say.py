"""Bir fotoğraftaki ekmekleri sayar ve sonucu çizilmiş olarak kaydeder.

Eğitilmiş model (YOLO) ile:
    python say.py veri/raf_10.jpg

Klasik yöntemle ve kendi yoğunluk ağımızla da (aynı kameradan çekilmiş boş tepsi fotoğrafı gerekir):
    python say.py veri/ornek/ekmekli.jpg --bos veri/ornek/bos.jpg

Çizilmiş sonuçlar ciktilar/ klasörüne "_yolo.jpg", "_klasik.jpg" ve "_ag.jpg" ekiyle yazılır.
"""

import argparse
import os

import cv2

import klasik_sayim


MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modeller", "ekmek_yolo11n.pt")


def yolo_say(goruntu, model_yolu=MODEL, esik=0.4):
    """YOLO ile sayar. Döndürür: (sayı, kutular çizilmiş görüntü)."""
    from ultralytics import YOLO          # yalnız burada gerekiyor
    sonuc = YOLO(model_yolu).predict(goruntu, imgsz=640, conf=esik, iou=0.6, max_det=300, verbose=False)[0]
    cizim = goruntu.copy()
    for x0, y0, x1, y1 in sonuc.boxes.xyxy.cpu().numpy().astype(int):
        cv2.rectangle(cizim, (x0, y0), (x1, y1), (0, 255, 0), 3)
    sayi = len(sonuc.boxes)
    cv2.putText(cizim, "Ekmek sayisi: " + str(sayi), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    return sayi, cizim


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fotoğraftaki ekmekleri sayar.")
    ap.add_argument("foto", help="sayılacak fotoğraf")
    ap.add_argument("--bos", help="boş tepsi fotoğrafı (verilirse kendi ağımız ve klasik yöntemle de sayılır)")
    ap.add_argument("--esik", type=float, default=0.4, help="YOLO güven eşiği (varsayılan 0.4)")
    ap.add_argument("--hizalama-yok", action="store_false", dest="hizala",
                    help="boş tepsiyi fotoğrafa oturtma (sabit kamerada gerekmez); varsayılan: oturtulur")
    a = ap.parse_args()

    goruntu = klasik_sayim.goruntu_oku(a.foto)
    if goruntu is None:
        raise SystemExit("Fotoğraf okunamadı: " + a.foto)
    # çizimler ayrı klasöre: veri/ klasörüne yazılırsa notebook'lar onları test fotoğrafı sanar
    os.makedirs("ciktilar", exist_ok=True)
    ad = os.path.join("ciktilar", os.path.splitext(os.path.basename(a.foto))[0])

    sayi, cizim = yolo_say(goruntu, esik=a.esik)
    if not klasik_sayim.goruntu_yaz(ad + "_yolo.jpg", cizim):
        print("Uyarı: çizim kaydedilemedi:", ad + "_yolo.jpg")
    print("YOLO:", sayi, "ekmek  ->", ad + "_yolo.jpg")

    if a.bos:
        bos = klasik_sayim.goruntu_oku(a.bos)
        if bos is None:
            raise SystemExit("Boş tepsi fotoğrafı okunamadı: " + a.bos)
        if a.hizala:   # elde çekilmiş fotoğrafta tepsi biraz kaymış olabilir: boş tepsi üstüne oturtulur
            g = klasik_sayim.kucult(goruntu)
            bos, ortak = klasik_sayim.bos_hizala(g, klasik_sayim.bos_kucult(bos, g))
            goruntu = g
            if not ortak:
                print("Not: iki fotoğrafta yeterli ortak nokta yok; boş tepsi kaydırılmadan kullanıldı")
        sayi, cizim = klasik_sayim.ekmek_say(goruntu, bos)
        if not klasik_sayim.goruntu_yaz(ad + "_klasik.jpg", cizim):
            print("Uyarı: çizim kaydedilemedi:", ad + "_klasik.jpg")
        print("Klasik:", sayi, "ekmek  ->", ad + "_klasik.jpg")

        from ag.cikarim import ekmek_say_ag, harita_ciz      # kendi yoğunluk ağımız (ag/), torch gerekir
        from ag.model import model_yukle
        sayi, ham, harita = ekmek_say_ag(goruntu, bos, model_yukle(), ayrinti=True)
        if not klasik_sayim.goruntu_yaz(ad + "_ag.jpg", harita_ciz(goruntu, harita)):
            print("Uyarı: çizim kaydedilemedi:", ad + "_ag.jpg")
        print("Yoğunluk ağı:", sayi, "ekmek (harita toplamı " + format(ham, ".2f") + ")  ->", ad + "_ag.jpg")
