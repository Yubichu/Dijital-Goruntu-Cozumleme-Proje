"""1-5. aşamanın yöntemini (ekmek_asistani.ipynb) karşılaştırma için yükler.

Kodu kopyalamamak için birleşik notebook'taki fonksiyon tanımlarını çalıştırır.
(Notebook'taki ışık dengeleme, kurulum fotoğrafı olarak veri/zaman/saat_07_10.jpg'yi okur.)
"""

import contextlib
import io
import json
import os

_PROJE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_fonksiyonlar = None


def _yukle():
    global _fonksiyonlar
    if _fonksiyonlar is None:
        nb = json.load(open(os.path.join(_PROJE, "ekmek_asistani.ipynb"), encoding="utf-8"))
        g = {}
        eski_klasor = os.getcwd()
        os.chdir(_PROJE)
        try:
            for hucre in nb["cells"]:
                kaynak = "".join(hucre["source"])
                # yalnız import ve fonksiyon tanımı içeren hücreler (çizim ve video hücreleri değil)
                if hucre["cell_type"] == "code" and ("def " in kaynak or kaynak.startswith("import")) \
                        and "kamera_modu(video_yolu)" not in kaynak:
                    with contextlib.redirect_stdout(io.StringIO()):
                        exec(kaynak, g)
        finally:
            os.chdir(eski_klasor)
        _fonksiyonlar = g
    return _fonksiyonlar


def eski_ekmek_say(goruntu):
    """1-5. aşamanın ekmek_say fonksiyonu: (sayı, çizim)."""
    return _yukle()["ekmek_say"](goruntu)
