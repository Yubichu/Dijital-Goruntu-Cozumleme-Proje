"""Telefonun kamerasıyla canlı ekmek sayımı (Android, "IP Webcam" uygulaması).

Bilgisayar telefonun mobil erişim noktasına bağlanır (ya da USB ile internet paylaşımı açılır).
Adres kendiliğinden bulunur. Sayımı projedeki kamera.py yapar; bu dosya yalnız görüntüyü telefondan
getirir ve ekranın sol yarısında tepsi fotoğraflarını gösterir (0: boş tepsi, 1-3: ekmekli tepsiler).

    python gosterim/telefon_kamera.py [telefonun adresi, ör. 192.168.43.1]
"""
import os, re, runpy, socket, subprocess, sys, threading, time
import cv2, numpy as np

PROJE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KAPI = 8080


def acik(ip, sure=0.7):
    try:
        with socket.create_connection((ip, KAPI), sure):
            return True
    except OSError:
        return False


def telefonu_bul():
    """USB paylaşımında ve telefonun kendi Wi-Fi'ında telefon, bilgisayarın ağ geçididir."""
    try:
        metin = subprocess.run(["ipconfig"], capture_output=True).stdout.decode("ascii", "ignore")
    except OSError:
        return None
    benim = set(re.findall(r"IPv4[^\r\n]*?:\s*(\d+\.\d+\.\d+\.\d+)", metin))
    for ip in dict.fromkeys(re.findall(r"\d+\.\d+\.\d+\.\d+", metin)):
        if ip not in benim and not ip.startswith("255.") and acik(ip):
            return ip
    return None


gercek_kamera, gercek_bekle = cv2.VideoCapture, cv2.waitKey


class SonKare:
    """Görüntüyü ayrı iş parçacığında okur, hep en yeni kareyi verir (sayım sürerken gecikme birikmesin)."""
    def __init__(self, adres):
        self.k = gercek_kamera(adres)
        self.kare, self.no, self.verilen, self.dur = None, 0, 0, False
        if self.k.isOpened():
            threading.Thread(target=self._oku, daemon=True).start()

    def _oku(self):
        while not self.dur:
            ok, a = self.k.read()
            if not ok:
                break
            if a.shape[1] > 800:
                a = cv2.resize(a, (800, a.shape[0] * 800 // a.shape[1]), interpolation=cv2.INTER_AREA)
            self.kare, self.no = a, self.no + 1
        self.dur = True

    def isOpened(self):
        return self.k.isOpened()

    def read(self):
        son = time.time() + 8
        while self.no == self.verilen and not self.dur and time.time() < son:
            time.sleep(0.005)
        if self.no == self.verilen:
            print("Telefondan goruntu kesildi. Wi-Fi baglantisini ve uygulamayi kontrol et.")
            return False, None
        self.verilen = self.no
        return True, self.kare.copy()

    def release(self):
        self.dur = True


def ekran():
    try:
        import ctypes
        u = ctypes.windll.user32
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except (ImportError, AttributeError):
        return 1366, 768


T = os.path.join(PROJE, "veri", "ornek", "turler")
FOTO = [cv2.imdecode(np.fromfile(os.path.join(T, a + ".jpg"), np.uint8), 1)
        for a in ("karisik_bos", "karisik", "simit", "pide")]
EN, BOY = ekran()
yerlesti = False


def tepsi_goster(i):
    w = EN // 2 - 20
    cv2.imshow("Tepsi", cv2.resize(FOTO[i], (w, FOTO[i].shape[0] * w // FOTO[i].shape[1]), interpolation=cv2.INTER_AREA))
    cv2.moveWindow("Tepsi", 0, max(0, BOY // 2 - w // 3 - 40))


def bekle(ms):
    global yerlesti
    t = gercek_bekle(ms)
    if not yerlesti:
        tepsi_goster(0)
        cv2.moveWindow("Ekmek sayaci", EN // 2, 60)
        yerlesti = True
    if ord("0") <= (t & 0xFF) <= ord("3"):
        tepsi_goster((t & 0xFF) - ord("0"))
        return -1
    return t


if __name__ == "__main__":
    ip = sys.argv[1] if len(sys.argv) > 1 else telefonu_bul()
    if ip is None:
        raise SystemExit("Telefon bulunamadi. Bilgisayar telefonun Wi-Fi agina bagli mi,\n"
                         "uygulamada 'Start server' dendi mi? Sonra yeniden dene.")
    print("Telefon bulundu:", ip)
    adres = f"http://{ip}:{KAPI}/video"
    cv2.VideoCapture = lambda kaynak, *a: SonKare(kaynak)
    cv2.waitKey = bekle
    os.chdir(PROJE)
    sys.path.insert(0, PROJE)
    sys.argv = ["kamera.py", "--kaynak", adres]
    runpy.run_path(os.path.join(PROJE, "kamera.py"), run_name="__main__")
