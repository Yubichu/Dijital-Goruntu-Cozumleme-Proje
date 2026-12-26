"""Yoğunluk ağı ile tek görüntü üzerinde ekmek sayımı."""

from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch

from ag import GAUSS_SIGMA, VARSAYILAN_MODEL_YOLU
from ag.model import model_yukle
from ag.veri import girdi_hazirla, goruntu_oku_bgr


def haritadan_say(harita: np.ndarray) -> tuple[int, float]:
    """Yoğunluk haritasının toplamından tam sayı ve ham ekmek sayısını döndürür."""
    ham = float(np.sum(harita))
    sayi = max(0, int(round(ham)))
    return sayi, ham


def haritalari_uret(model, girdiler: torch.Tensor, ayna: bool = True) -> np.ndarray:
    """(B, 6, 256, 384) girdiler için (B, 64, 96) yoğunluk haritaları.

    ayna=True: ağ her fotoğrafa iki kez bakar (düz ve soldan sağa çevrilmiş). İkinci harita geri
    çevrilip ikisinin ortalaması alınır; iki bakışın farklı küçük hataları birbirini azaltabilir."""
    with torch.no_grad():
        harita = model(girdiler)
        if ayna:
            harita = (harita + model(girdiler.flip(3)).flip(3)) / 2
    return harita[:, 0].cpu().numpy()


def ekmek_say_ag(
    goruntu_bgr: np.ndarray,
    bos_bgr: np.ndarray,
    model,
    cihaz: str = "cpu",
    ayrinti: bool = False,
    ayna: bool = True,
) -> int | tuple[int, float, np.ndarray]:
    """Tek görüntü ve boş tepsi için ağ çıkarımı yaparak ekmek sayar."""
    x = girdi_hazirla(goruntu_bgr, bos_bgr)
    t = torch.from_numpy(x[None, ...]).to(cihaz)
    harita = haritalari_uret(model, t, ayna)[0]
    sayi, ham = haritadan_say(harita)
    if ayrinti:
        return sayi, ham, harita
    return sayi


def harita_ciz(goruntu_bgr: np.ndarray, harita: np.ndarray) -> np.ndarray:
    """Yoğunluk haritasını fotoğrafın üstüne renkli olarak bindirir (sıcak renk: ağ orada ekmek görüyor)."""
    if goruntu_bgr.shape[0] > goruntu_bgr.shape[1]:
        harita = cv2.rotate(harita, cv2.ROTATE_90_COUNTERCLOCKWISE)   # girdi_hazirla dikey fotoğrafı döndürmüştü
    h, w = goruntu_bgr.shape[:2]
    # tek ekmeğin tepesi yaklaşık 1 / (2 pi sigma^2) yüksekliğindedir; renk ölçeği hep aynı kalsın diye ona bölünür
    tepe = 1.0 / (2 * np.pi * GAUSS_SIGMA ** 2)
    m = np.clip(cv2.resize(harita, (w, h), interpolation=cv2.INTER_LINEAR) / tepe, 0, 1)
    renk = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)
    agirlik = (0.6 * m)[..., None]                 # ekmek görülmeyen yerde fotoğraf olduğu gibi kalır
    return (goruntu_bgr * (1 - agirlik) + renk * agirlik).astype(np.uint8)


def _ana() -> None:
    ayristirici = argparse.ArgumentParser(description="Yoğunluk ağı ile ekmek sayımı")
    ayristirici.add_argument("goruntu", help="Dolu tepsi görüntü yolu")
    ayristirici.add_argument("bos", help="Boş tepsi görüntü yolu")
    ayristirici.add_argument("--model", default=VARSAYILAN_MODEL_YOLU, help="Model dosya yolu")
    ayristirici.add_argument("--cihaz", default="cpu", help="Çalışma cihazı (cpu veya cuda)")
    args = ayristirici.parse_args()

    goruntu_bgr = goruntu_oku_bgr(args.goruntu)
    bos_bgr = goruntu_oku_bgr(args.bos)
    model = model_yukle(args.model, cihaz=args.cihaz)
    sayi, ham, _ = ekmek_say_ag(goruntu_bgr, bos_bgr, model, cihaz=args.cihaz, ayrinti=True)
    print(f"Tahmin: {sayi} ekmek (ham toplam: {ham:.2f})")


if __name__ == "__main__":
    _ana()
