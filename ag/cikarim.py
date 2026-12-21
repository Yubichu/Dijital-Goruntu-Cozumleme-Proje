"""Yoğunluk ağı ile tek görüntü üzerinde ekmek sayımı."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from ag import VARSAYILAN_MODEL_YOLU
from ag.model import model_yukle
from ag.veri import girdi_hazirla, goruntu_oku_bgr


def haritadan_say(harita: np.ndarray) -> tuple[int, float]:
    """Yoğunluk haritasının toplamından tam sayı ve ham ekmek sayısını döndürür."""
    ham = float(np.sum(harita))
    sayi = max(0, int(round(ham)))
    return sayi, ham


def ekmek_say_ag(
    goruntu_bgr: np.ndarray,
    bos_bgr: np.ndarray,
    model,
    cihaz: str = "cpu",
    ayrinti: bool = False,
) -> int | tuple[int, float, np.ndarray]:
    """Tek görüntü ve boş tepsi için ağ çıkarımı yaparak ekmek sayar."""
    x = girdi_hazirla(goruntu_bgr, bos_bgr)
    t = torch.from_numpy(x[None, ...]).to(cihaz)
    with torch.no_grad():
        harita = model(t)[0, 0].detach().cpu().numpy()
    sayi, ham = haritadan_say(harita)
    if ayrinti:
        return sayi, ham, harita
    return sayi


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
