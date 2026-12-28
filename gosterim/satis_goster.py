"""Yapay gün videosunu oynatır; AlmaSayaci satışları canlı sayar. Boşluk: durdur, q: çık.

    python -m araclar.cok_tepsi_video deneme --tohum 1 --olay 10     # önce yapay video üretilir
    python gosterim/satis_goster.py deneme                           # ilk tepsiyi izler
"""
import json, os, sys
import cv2, numpy as np
PROJE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJE)
from alma_sayaci import AlmaSayaci
from klasik_sayim import goruntu_oku
KLASOR = sys.argv[1] if len(sys.argv) > 1 else "deneme"
KAYIT = sys.argv[2] if len(sys.argv) > 2 else None       # verilirse pencere açmadan videoya yazar
if not os.path.exists(os.path.join(KLASOR, "video.mp4")):
    raise SystemExit("Önce yapay videoyu üretin: python -m araclar.cok_tepsi_video deneme --tohum 1 --olay 10")
with open(os.path.join(KLASOR, "bolgeler.json"), encoding="utf-8") as f:
    bolge = json.load(f)["bolgeler"][0]
X, Y, W, H = bolge["roi"]
ADET = bolge["baslangic"]
v = cv2.VideoCapture(os.path.join(KLASOR, "video.mp4"))
bos = goruntu_oku(os.path.join(KLASOR, "bos.png"))[Y:Y + H, X:X + W]
s = AlmaSayaci(bos, baslangic_adet=ADET, firinci_tarafi=None, fps=5)
AD = {"alindi": "SATIS", "birakildi": "GERI KONDU", "eklendi": "FIRINCI EKLEDI", "firinci_aldi": "FIRINCI ALDI"}
yazici = cv2.VideoWriter(KAYIT, cv2.VideoWriter_fourcc(*"mp4v"), 5, (W + 460, H)) if KAYIT else None
son, liste, no, cizim = "", [], 0, None
def yaz(p, m, x, y, b, r, k=2): cv2.putText(p, m, (x, y), cv2.FONT_HERSHEY_SIMPLEX, b, r, k, cv2.LINE_AA)
while True:
    ok, kare = v.read()
    if not ok: break
    no += 1; kare = kare[Y:Y + H, X:X + W]
    for _, tip, adet in s.kare_isle(kare):
        liste.append((AD[tip], adet, no))
    kalan = ADET + s.eklenen + s.birakilan - s.alinan - s.firinci_aldi
    p = np.full((H, 460, 3), 32, np.uint8); B = (240, 240, 240)
    yaz(p, "Satilan", 24, 44, .8, (180, 180, 180)); yaz(p, str(s.sayac), 24, 120, 2.4, (90, 210, 120), 5)
    yaz(p, "Tepside kalan", 210, 44, .8, (180, 180, 180)); yaz(p, str(kalan), 210, 120, 2.4, (80, 180, 255), 5)
    hareketli = s.durum == "HAREKETLI"
    yaz(p, "El var, bekliyor" if hareketli else "Tepsi sakin", 24, 172, .8, (80, 180, 255) if hareketli else (180, 180, 180))
    cv2.line(p, (24, 192), (436, 192), (90, 90, 90), 1)
    for i, (a, n, k) in enumerate(liste[-8:]):
        yaz(p, f"{k // 5:>2}. sn  {a}  {n}", 24, 230 + 34 * i, .75, (90, 210, 120) if a == "SATIS" else (80, 180, 255))
    cizim = np.hstack([kare, p])
    if yazici: yazici.write(cizim); continue
    cv2.imshow("Satis takibi (yapay video)", cizim)
    t = cv2.waitKey(140) & 0xFF
    if t == 32: t = cv2.waitKey(0) & 0xFF
    if t in (ord("q"), ord("Q"), 27): break
print("Satilan:", s.sayac, "| Firinci ekledi:", s.eklenen, "| Tepside kalan:", ADET + s.eklenen + s.birakilan - s.alinan - s.firinci_aldi)
if yazici: yazici.release()
elif cizim is not None and t not in (ord("q"), ord("Q"), 27):
    print("Kapatmak icin pencerede bir tusa bas."); cv2.waitKey(0)
