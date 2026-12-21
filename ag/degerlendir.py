"""Hazır setler üzerinde dizilim kırılımlı yoğunluk ağı değerlendirmesi."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from ag import VARSAYILAN_MODEL_YOLU
from ag.cikarim import haritadan_say
from ag.model import model_yukle
from ag.veri import hazir_set_yukle


def seti_olc(klasor: str, model, cihaz: str = "cpu", yigin: int = 16) -> dict:
    """Verilen klasördeki seti yığınlı çıkarımla ölçer ve kırılımlı sonuç döndürür."""
    kayitlar = hazir_set_yukle(klasor)
    sayac = {d: {"toplam": 0, "tam_dogru": 0, "hata_top": 0.0} for d in ("ayrik", "degen", "yigin")}
    toplam = len(kayitlar)
    tam_dogru = 0
    hata_top = 0.0
    surekli_hata_top = 0.0
    sure_sn = 0.0

    for bas in range(0, toplam, yigin):
        dilim = kayitlar[bas : bas + yigin]
        girdi_np = np.stack([k["girdi"] for k in dilim], axis=0)
        girdi_t = torch.from_numpy(girdi_np).to(cihaz)
        t0 = time.perf_counter()
        with torch.no_grad():
            haritalar = model(girdi_t).detach().cpu().numpy()
        sure_sn += time.perf_counter() - t0

        for j, k in enumerate(dilim):
            bulunan, ham = haritadan_say(haritalar[j, 0])
            gercek = k["sayi"]
            hata = abs(bulunan - gercek)
            tam = int(bulunan == gercek)
            tam_dogru += tam
            hata_top += hata
            surekli_hata_top += abs(ham - gercek)
            d = k["dizilim"]
            if d in sayac:
                sayac[d]["toplam"] += 1
                sayac[d]["tam_dogru"] += tam
                sayac[d]["hata_top"] += hata

    dizilimler = {
        d: {
            "toplam": s["toplam"],
            "tam_dogru": s["tam_dogru"],
            "omh": (s["hata_top"] / s["toplam"]) if s["toplam"] else 0.0,
        }
        for d, s in sayac.items()
    }
    return {
        "toplam": toplam,
        "tam_dogru": tam_dogru,
        "omh": (hata_top / toplam) if toplam else 0.0,
        "surekli_omh": (surekli_hata_top / toplam) if toplam else 0.0,
        "sure_sn": sure_sn,
        "dizilimler": dizilimler,
    }


def rapor_yazdir(ad: str, sonuc: dict) -> None:
    """Değerlendirme sonucunu dizilim kırılımlı tablo halinde yazdırır."""
    print(f"=== {ad} ===")
    for d in ("ayrik", "degen", "yigin"):
        s = sonuc["dizilimler"][d]
        print(f"  {d:<6}: {s['tam_dogru']}/{s['toplam']} (hata {s['omh']:.2f})")
    toplam = sonuc["toplam"]
    ms = (sonuc["sure_sn"] * 1000.0 / toplam) if toplam else 0.0
    print(
        f"  TOPLAM: {sonuc['tam_dogru']}/{toplam} "
        f"(hata {sonuc['omh']:.2f}, ham hata {sonuc['surekli_omh']:.2f}, {ms:.1f} ms/sahne)"
    )


def _ana() -> None:
    ayristirici = argparse.ArgumentParser(description="Yoğunluk ağı değerlendirme aracı")
    ayristirici.add_argument("--model", default=VARSAYILAN_MODEL_YOLU, help="Model dosya yolu")
    ayristirici.add_argument("--gelistirme", default="../set-gelistirme", help="Geliştirme seti klasörü")
    ayristirici.add_argument("--test", default="../set-test", help="Test seti klasörü")
    ayristirici.add_argument("--cihaz", default="cpu", help="Çalışma cihazı (cpu veya cuda)")
    ayristirici.add_argument("--yigin", type=int, default=16, help="Yığın boyutu")
    args = ayristirici.parse_args()

    model = model_yukle(args.model, cihaz=args.cihaz)
    if args.gelistirme:
        rapor_yazdir(f"GELİŞTİRME ({args.gelistirme})", seti_olc(args.gelistirme, model, args.cihaz, args.yigin))
    if args.test:
        rapor_yazdir(f"TEST ({args.test})", seti_olc(args.test, model, args.cihaz, args.yigin))


if __name__ == "__main__":
    _ana()
