"""Kameradan canlı ekmek sayımı.

    python kamera.py              # bilgisayarın kamerası (0 numaralı)
    python kamera.py --kaynak 1   # ikinci kamera (ör. USB kamera)
    python kamera.py --kaynak video.mp4
    python kamera.py --bos bos.jpg            # hazır boş tepsi fotoğrafı: kendi ağımızla sayar
    python kamera.py --roi 100,80,500,350     # tepsi sınırı: x,y,w,h

Pencerede tuşlar:
    b : şu anki kareyi "boş tepsi" olarak kaydet ve kendi yoğunluk ağımızla saymaya başla
    a : kendi ağımız <-> klasik yöntem (ikisi de boş tepsi ister)
    m : YOLO <-> klasik (YOLO boş tepsi istemez; program onunla açılır)
    k : bir ekmeğin boyunu ölç (yalnız klasik yöntem açıkken; isteğe bağlı ama yapışık ekmekleri daha iyi sayar)
    r : tepsi sınırını (ROI) seç; seçim boş bırakılırsa tüm kare sayılır
    s : ekrandaki görüntüyü dosyaya kaydet
    q : çık (Esc ya da pencerenin X düğmesi de olur)

Kendi ağımız (ana yöntem) ve klasik yöntem boş tepsiyle karşılaştırarak saydığı için kamera
sabit durmalı: önce tepsi boşken "b"ye basın, sonra ekmekleri koyun.
Klasik yöntemde ("a" ile geçilir) daha iyi sayım için: "b"den sonra tepsiye birbirine DEĞMEYEN birkaç ekmek koyup "k"ya basın;
bir ekmeğin alanı ölçülür ve yapışık/üst üste ekmekler bu alana göre de sayılır.

Tepsi sınırı: sayım yalnız seçilen dikdörtgenin içinde yapılır (el, kol ve müşteri
dışarıda kalır). Hareketsizlik kilidi: sınırın içinde hareket varken sayı yenilenmez,
ekranda son güvenilir sayı kalır; görüntü 15 kare sakin kalınca bir kez yeniden sayılır.
(YOLO boş tepsi istemediği için kilidi kullanmaz; her karede sayar, son 5 sayının ortancası gösterilir.)
"""

import argparse
import os
from collections import deque

import cv2
import numpy as np

import hareket
import klasik_sayim
from say import MODEL

model = None            # YOLO modeli ilk gerektiğinde yüklenir
yolo_yok = False        # ultralytics kurulu değilse bir daha denenmez


def yaz(goruntu, metin, satir):
    """Görüntünün üstündeki siyah şeride beyaz yazı yazar."""
    y = 35 + 35 * satir
    cv2.putText(goruntu, metin, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)


def yolo_model():
    """YOLO modelini ilk gerektiğinde yükler; ultralytics yoksa None döner."""
    global model, yolo_yok
    if model is None and not yolo_yok:
        try:
            from ultralytics import YOLO
            model = YOLO(MODEL)
        except ImportError:
            yolo_yok = True
            print("ultralytics kurulu değil; klasik yöntem kullanılacak.")
    return model


ag = None               # yoğunluk ağı ilk gerektiğinde yüklenir


def ag_say(kare, bos):
    """Kareyi kendi eğittiğimiz yoğunluk ağıyla sayar (ağ, görüntü + boş tepsi ister).
    Kamera biraz oynadıysa boş tepsi kareye oturtulur. Döndürür: (sayı, haritalı çizim)."""
    global ag
    from ag.cikarim import ekmek_say_ag, harita_ciz
    from ag.model import model_yukle
    if ag is None:
        ag = model_yukle()               # modeller/yogunluk_agi.pt, işlemcide çalışır
    g = klasik_sayim.kucult(kare)
    bos, _ = klasik_sayim.bos_hizala(g, klasik_sayim.bos_kucult(bos, g))
    sayi, _, harita = ekmek_say_ag(g, bos, ag, ayrinti=True)
    return sayi, harita_ciz(kare, harita)


def bos_yontemi():
    """Boş tepsi varken kullanılacak yöntem: kendi ağımız; torch kurulu değilse klasik."""
    try:
        import torch  # noqa: F401
    except ImportError:
        print("torch kurulu değil; klasik yöntem kullanılacak.")
        return "Klasik"
    return "Ag"


def yolo_ciz(model, kare, esik):
    """Kareyi YOLO ile sayar, kutuları çizer. Döndürür: (sayı, çizim)."""
    sonuc = model.predict(kare, imgsz=640, conf=esik, iou=0.6, max_det=300, verbose=False)[0]
    cizim = kare.copy()
    for x0, y0, x1, y1 in sonuc.boxes.xyxy.cpu().numpy().astype(int):
        cv2.rectangle(cizim, (x0, y0), (x1, y1), (0, 255, 0), 3)
    return len(sonuc.boxes), cizim


def roi_kirp(goruntu, roi):
    """Görüntüyü tepsi dikdörtgenine kırpar (roi yoksa tüm kare)."""
    if roi is None:
        return goruntu
    h, w = goruntu.shape[:2]
    x, y, bw, bh = roi
    x, y = max(0, x), max(0, y)
    return goruntu[y:min(y + bh, h), x:min(x + bw, w)]


def roi_uygun(roi, boy, en):
    """Dikdörtgenin görüntü içinde kalan kısmı tepsi olabilecek boyda mı? (Çok ince seçim 800 piksel
    genişliğe büyütülünce devasa bir görüntü olur ve program kilitlenir.)"""
    x, y, w, h = roi
    w, h = min(x + w, en) - max(0, x), min(y + h, boy) - max(0, y)
    return min(w, h) >= 20 and max(w, h) <= 20 * min(w, h)


def roi_coz(metin):
    """'x,y,w,h' metnini dört sayıya çevirir."""
    try:
        x, y, w, h = [int(v) for v in metin.split(",")]
    except ValueError:
        raise SystemExit("--roi x,y,w,h biçiminde olmalı: " + metin)
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise SystemExit("--roi: x ve y eksi, genişlik ve yükseklik sıfır olamaz: " + metin)
    return (x, y, w, h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Kameradan canlı ekmek sayımı.")
    ap.add_argument("--kaynak", default="0", help="kamera numarası ya da video dosyası (varsayılan 0)")
    ap.add_argument("--esik", type=float, default=0.4, help="YOLO güven eşiği (varsayılan 0.4)")
    ap.add_argument("--bos", help="boş tepsi fotoğrafı (dosyadan yüklenir, kendi ağımızla sayılır)")
    ap.add_argument("--roi", help="tepsi dikdörtgeni x,y,w,h (varsayılan tüm kare)")
    a = ap.parse_args()

    roi = roi_coz(a.roi) if a.roi else None
    bos = None
    if a.bos:
        bos = klasik_sayim.goruntu_oku(a.bos)
        if bos is None:
            raise SystemExit("Boş tepsi fotoğrafı okunamadı: " + a.bos)

    kaynak = int(a.kaynak) if a.kaynak.isdigit() else a.kaynak
    kamera = cv2.VideoCapture(kaynak)
    if not kamera.isOpened():
        raise SystemExit("Kamera/video açılamadı: " + str(a.kaynak))

    yontem = bos_yontemi() if bos is not None else "YOLO"     # boş tepsi varsa kendi ağımız
    birim_alan = None               # bir ekmeğin alanı ("k" ile ölçülür)
    son_sayilar = deque(maxlen=5)   # YOLO her karede sayar: titremesin diye son 5 sayının ortancası
    kilit = hareket.HareketKilidi()
    onceki_sakin = False            # kilit her sakin karede True der; sayım yalnız ilk sakin karede
    son_cizim = None                # klasik yöntemin ya da ağın son çizimi (görüntü sakin kaldıkça gösterilir)
    kayit_no = 0

    kare_no = 0
    while True:
        tamam, kare = kamera.read()
        if not tamam:
            if kare_no == 0 or isinstance(kaynak, int):      # video dosyasının sonu değil
                print("Kameradan görüntü gelmiyor (başka bir program kullanıyor olabilir):", a.kaynak)
            break
        kare_no += 1
        if bos is not None and bos.shape != kare.shape:
            bos = cv2.resize(bos, (kare.shape[1], kare.shape[0]))   # dosyadan gelen boş tepsi

        if roi is not None and not roi_uygun(roi, *kare.shape[:2]):
            print("Tepsi sınırı görüntünün dışında ya da çok ince, tüm kare kullanılıyor:", roi)
            roi = None
        kare_roi = roi_kirp(kare, roi)
        hareket_var = False
        if yontem == "YOLO":
            m = yolo_model()
            if m is not None:
                sayi, cizim_roi = yolo_ciz(m, kare_roi, a.esik)
                son_sayilar.append(sayi)
            else:
                yontem = "Klasik"       # ultralytics yok: klasik devam
                son_sayilar.clear()
                kilit.sifirla()
                onceki_sakin = False
        if yontem in ("Klasik", "Ag"):
            if bos is None:
                son_sayilar.clear()
                cizim_roi = kare_roi.copy()
            else:
                bos_roi = roi_kirp(bos, roi)
                sakin = kilit.guncelle(kare_roi)
                hareket_var = not sakin
                if not sakin:
                    son_cizim = None
                if sakin and not onceki_sakin:      # görüntü yeni sakinleşti: yeniden say
                    if yontem == "Ag":
                        sayi, son_cizim = ag_say(kare_roi, bos_roi)
                    else:
                        sayi, cizim_k = klasik_sayim.ekmek_say(kare_roi, bos_roi, birim_alan)
                        # klasik çizim 800 piksel genişlikte: kare boyuna geri getir
                        son_cizim = cv2.resize(cizim_k, (kare_roi.shape[1], kare_roi.shape[0]))
                    # hareket kilidi titremeyi zaten önlüyor: her sakinleşmede yeni sayı hemen gösterilir
                    son_sayilar.clear()
                    son_sayilar.append(sayi)
                onceki_sakin = sakin
                cizim_roi = son_cizim.copy() if son_cizim is not None else kare_roi.copy()

        if roi is None:
            cizim = cizim_roi
        else:                                   # kırpılmış çizimi tam kareye geri yapıştır
            cizim = kare.copy()
            x, y = max(0, roi[0]), max(0, roi[1])
            ch, cw = cizim_roi.shape[:2]
            cizim[y:y + ch, x:x + cw] = cizim_roi
            cv2.rectangle(cizim, (x, y), (x + cw, y + ch), (255, 255, 0), 2)

        cv2.rectangle(cizim, (0, 0), (cizim.shape[1], 85), (0, 0, 0), -1)   # yazılar için siyah şerit
        goster = int(np.median(son_sayilar)) if son_sayilar else None
        if hareket_var:
            yaz(cizim, "hareket var, bekleniyor - son sayi: " + (str(goster) if goster is not None else "-"), 0)
        elif goster is None:
            yaz(cizim, yontem + ": once tepsi bosken 'b'ye basin", 0)
        else:
            yaz(cizim, yontem + " - ekmek sayisi: " + str(goster), 0)
        yaz(cizim, "m:yolo a:ag b:bos k:boy r:tepsi s:kaydet q:cik", 1)

        cv2.imshow("Ekmek sayaci", cizim)
        tus = cv2.waitKey(1) & 0xFF
        if ord("A") <= tus <= ord("Z"):              # Caps Lock açıkken de tuşlar çalışsın
            tus += 32
        try:                                         # pencerenin X'ine basıldıysa pencere görünmez olur
            kapandi = cv2.getWindowProperty("Ekmek sayaci", cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            kapandi = True
        if tus in (ord("q"), 27) or kapandi:
            break
        if tus == ord("m"):
            yontem = "Klasik" if yontem == "YOLO" else "YOLO"
            son_sayilar.clear()
            kilit.sifirla()
            onceki_sakin = False
        if tus == ord("a"):
            yontem = "Klasik" if yontem == "Ag" else bos_yontemi()
            son_sayilar.clear()
            kilit.sifirla()
            onceki_sakin = False
        if tus == ord("b"):
            bos = kare.copy()
            birim_alan = None
            yontem = bos_yontemi()
            son_sayilar.clear()
            kilit.sifirla()
            onceki_sakin = False
            print("Bos tepsi kaydedildi, yontem:", yontem)
        if tus == ord("k") and (yontem != "Klasik" or bos is None or son_cizim is None):
            # ölçü ekranda görünen klasik sayıdan alınır: başka yöntem açıkken ya da hareket varken ölçülmez
            print("k: once 'b' ile bos tepsiyi kaydedin, 'a' ile klasik yonteme gecin, goruntu sakinken basin")
        elif tus == ord("k"):
            # tepsideki ekmekler birbirine değmiyorsa her ayrı leke bir ekmektir. Alan, sayımın
            # kullandığı lekelerden ölçülür (küçük gürültü parçaları ikisinde de dışarıda kalır).
            adet, _, ayr = klasik_sayim.ekmek_say(kare_roi, roi_kirp(bos, roi), ayrinti=True)
            if adet > 0:
                birim_alan = sum(bl["alan"] for bl in ayr["bloklar"]) / float(adet)
                onceki_sakin = False        # yeni boyla hemen yeniden sayılsın
                print("Bir ekmegin alani olculdu:", adet, "ekmekten", int(birim_alan), "piksel")
        if tus == ord("r"):
            # tepsi dikdörtgenini fareyle seç; boş bırakılırsa tüm kare sayılır
            secim = cv2.selectROI("Tepsi sec", kare, showCrosshair=False)
            try:
                cv2.destroyWindow("Tepsi sec")
            except cv2.error:
                pass
            x, y, w, h = [int(v) for v in secim]
            roi = (x, y, w, h) if w > 0 and h > 0 else None
            if roi is not None and not roi_uygun(roi, *kare.shape[:2]):
                print("Secim cok ince ya da kucuk, tum kare kullaniliyor")
                roi = None
            birim_alan = None
            son_sayilar.clear()
            kilit.sifirla()
            onceki_sakin = False
            print("Tepsi siniri:", roi if roi is not None else "tum kare")
        if tus == ord("s"):
            os.makedirs("ciktilar", exist_ok=True)
            while True:                          # önceki çalıştırmanın kayıtlarının üstüne yazma
                kayit_no += 1
                ad = os.path.join("ciktilar", "kamera_" + str(kayit_no) + ".jpg")
                if not os.path.exists(ad):
                    break
            if not klasik_sayim.goruntu_yaz(ad, cizim):
                print("Kaydedilemedi:", ad)
                continue
            print("Kaydedildi:", ad)

    kamera.release()
    cv2.destroyAllWindows()
