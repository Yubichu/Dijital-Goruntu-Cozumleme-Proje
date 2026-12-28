"""Telefonun kamerasıyla canlı ekmek sayımı (Android, "IP Webcam" uygulaması).

Bilgisayar telefonun mobil erişim noktasına bağlanır (ya da USB ile internet paylaşımı açılır).
Adres kendiliğinden bulunur. Sayımı projedeki kamera.py yapar; bu dosya yalnız görüntüyü telefondan
getirir ve ekranın sol yarısında tepsi fotoğraflarını gösterir (0: boş tepsi, 1-3: ekmekli tepsiler).
x: müşteri bir ekmek almış gibi fotoğraftan bir ekmek siler. Alttaki "Satilan" sayısı tuştan değil,
kameranın gördüğü sayının azalmasından bulunur (6 iken 5 görürse 1 satış).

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


def lekeler(foto, bos):
    """Fotoğrafta boş tepsiden farklı olan ayrı parçalar (ekmekler), soldan sağa."""
    fark = cv2.GaussianBlur(cv2.absdiff(foto, bos), (5, 5), 0).max(axis=2)
    maske = cv2.morphologyEx((fark > 70).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, etiket, bilgi, _ = cv2.connectedComponentsWithStats(maske)
    buyuk = [i for i in range(1, n) if bilgi[i, cv2.CC_STAT_AREA] > maske.size * 0.004]
    return [cv2.dilate((etiket == i).astype(np.uint8), np.ones((41, 41), np.uint8)) for i in
            sorted(buyuk, key=lambda i: bilgi[i, cv2.CC_STAT_LEFT])]


def ekmeksiz(foto, bos, parcalar):
    """Boş tepsiyi bu fotoğrafın ışığına uydurur (silinen ekmeğin yerinde leke kalmasın)."""
    disari = np.ones(foto.shape[:2], np.float32)
    for p in parcalar:
        disari[p > 0] = 0
    disari = disari[..., None]
    yumusat = lambda a: cv2.GaussianBlur(a, (0, 0), 40)
    oran = (yumusat(foto * disari) + 1e-3) / (yumusat(bos * disari) + 1e-3)
    return np.clip(bos * oran, 0, 255).astype(np.uint8)


class Satis:
    """Kameranın ekrana yazdığı sayıyı izler; sayı azalınca aradaki fark kadar satış yazar."""
    def __init__(self):
        self.yeni_tepsi()

    def yeni_tepsi(self):
        self.son, self.satilan, self.basla = None, 0, time.time() + 3    # yeni tepsinin sayılması beklenir

    def gordu(self, sayi):
        if time.time() < self.basla or sayi == self.son:
            return
        if self.son is not None and sayi < self.son:
            self.satilan += self.son - sayi
            print(time.strftime("%H:%M:%S"), "satis:", self.son - sayi, "| tepside kalan:", sayi)
        self.son = sayi
        tepsi_goster()


satis, tepsi, zemin, kalan_leke = Satis(), FOTO[0].copy(), FOTO[0], []
gercek_yaz = cv2.putText


def yazi_izle(goruntu, metin, *a, **k):
    """kamera.py'nin yazdığı "Ag - ekmek sayisi: 6" satırındaki sayıyı alır."""
    m = re.fullmatch(r"Ag - ekmek sayisi: (\d+)", metin)
    if m:
        satis.gordu(int(m.group(1)))
    return gercek_yaz(goruntu, metin, *a, **k)


def tepsi_goster(i=None):
    """i verilirse o tepsiye geçer; altında kameranın saydığı ve satılan yazar."""
    global tepsi, zemin, kalan_leke
    if i is not None:
        tepsi = FOTO[i].copy()
        kalan_leke = lekeler(tepsi, FOTO[0]) if i == 1 else []
        if kalan_leke:
            zemin = ekmeksiz(tepsi, FOTO[0], kalan_leke)
        satis.yeni_tepsi()
    w = EN // 2 - 20
    serit = np.full((70, w, 3), 32, np.uint8)
    sayi = "-" if satis.son is None else satis.son
    gercek_yaz(serit, f"Kamera: {sayi}    Satilan: {satis.satilan}", (16, 47), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
               (90, 210, 120), 2, cv2.LINE_AA)
    resim = cv2.resize(tepsi, (w, tepsi.shape[0] * w // tepsi.shape[1]), interpolation=cv2.INTER_AREA)
    cv2.imshow("Tepsi", np.vstack([resim, serit]))
    cv2.moveWindow("Tepsi", 0, max(0, BOY // 2 - w // 3 - 40))


def ekmek_al():
    """Karışık tepsiden (1) sıradaki ekmeği siler, yerine tepsinin zeminini koyar."""
    if satis.son is None or not kalan_leke:
        print("Once 1'e bas, sayi gelsin, sonra x.")
        return
    m = kalan_leke.pop(0) > 0
    tepsi[m] = zemin[m]
    tepsi_goster()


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
    if (t & 0xFF) in (ord("x"), ord("X")):
        ekmek_al()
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
    cv2.putText = yazi_izle
    os.chdir(PROJE)
    sys.path.insert(0, PROJE)
    sys.argv = ["kamera.py", "--kaynak", adres]
    runpy.run_path(os.path.join(PROJE, "kamera.py"), run_name="__main__")
