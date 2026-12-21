"""Hareketsizlik kilidi: görüntü değişirken ekmek sayımını dondurur.

Kilit, ardışık kareler arasında değişen piksellerin oranına bakar. Oran eşiğin
altında kalıp bu hâl belli sayıda kare sürerse görüntü "sakin" sayılır ve sayım
yenilenebilir. El, kol ya da müşteri görüntüye girince sayı değişmez.
"""

import cv2

PIKSEL_ESIGI = 25        # iki karede bu kadar ton farkı "değişti" sayılır
ORAN_ESIGI = 0.01        # piksellerin %1'inden azı değişmişse görüntü sakin
SAKIN_KARE = 15          # art arda bu kadar sakin kare geçince sayım yenilenir


def hareket_orani(gri, onceki_gri, piksel_esigi=PIKSEL_ESIGI):
    """İki gri kare arasında eşikten çok değişen piksellerin oranı (0..1)."""
    if onceki_gri is None or onceki_gri.shape != gri.shape:
        return 1.0                       # önceki kare yok: hareket var sayılır
    fark = cv2.absdiff(gri, onceki_gri)
    return float((fark > piksel_esigi).mean())


class HareketKilidi:
    """Kareye bakar; görüntü sakinse True döner ve sayım yenilenebilir."""

    def __init__(self, piksel_esigi=PIKSEL_ESIGI, oran_esigi=ORAN_ESIGI, sakin_kare=SAKIN_KARE):
        self.piksel_esigi = piksel_esigi
        self.oran_esigi = oran_esigi
        self.sakin_kare = sakin_kare
        self.onceki_gri = None
        self.sayac = 0

    def sifirla(self):
        """Kilidi başa alır (tepsi sınırı değişince)."""
        self.onceki_gri = None
        self.sayac = 0

    def guncelle(self, kare):
        """Kareyi inceler. True: görüntü sakin, sayım yenilenebilir."""
        if kare.ndim == 3:   # renkli (BGR ya da BGRA) kare griye çevrilir; gri kare olduğu gibi kalır
            kare = cv2.cvtColor(kare, cv2.COLOR_BGRA2GRAY if kare.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
        gri = cv2.GaussianBlur(kare, (7, 7), 0)
        oran = hareket_orani(gri, self.onceki_gri, self.piksel_esigi)
        self.onceki_gri = gri
        if oran > self.oran_esigi:
            self.sayac = 0
        else:
            self.sayac += 1
        return self.sayac >= self.sakin_kare