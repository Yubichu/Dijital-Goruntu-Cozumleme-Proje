"""Yoğunluk haritası ağının eğitim ve erken durdurma döngüsü."""

import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from ag import (
    VARSAYILAN_GELISTIRME_KLASORU,
    VARSAYILAN_TEST_KLASORU,
    GAUSS_SIGMA,
    GIRIS_GENISLIK,
    GIRIS_YUKSEKLIK,
    HARITA_ADIM,
    HARITA_OLCEK,
    SAYIM_AGIRLIK,
    VARSAYILAN_MODEL_YOLU,
    VARSAYILAN_VERI_KLASORU,
)
from ag.model import YogunlukAgi, kayip_hesapla, model_yukle
from ag.veri import EgitimVeriSeti, hazir_set_yukle, npy_set_yukle


def egit(
    veri_klasoru: str = VARSAYILAN_VERI_KLASORU,
    gelistirme_klasoru: str = VARSAYILAN_GELISTIRME_KLASORU,
    model_yolu: str = VARSAYILAN_MODEL_YOLU,
    tur: int = 60,
    yigin: int = 16,
    ogrenme_orani: float = 1e-3,
    sabir: int = 12,
    tohum: int = 42,
    ek_veri: list[str] | None = None,
    ek_gelistirme: list[str] | None = None,
    baslangic_modeli: str | None = None,
) -> dict:
    """Modeli eğitir, geliştirme setinde seçer ve en iyi ağırlıkları kaydeder.
    ek_veri / ek_gelistirme : ek sahne klasörleri (ag.veri --telefon / --kucuk); ötekilere eklenir.
    baslangic_modeli        : verilirse eğitim rastgele değil bu ağırlıklardan başlar."""
    # erken durdurma test setinde yapılırsa test sonucu anlamını yitirir
    if os.path.abspath(gelistirme_klasoru) == os.path.abspath(VARSAYILAN_TEST_KLASORU):
        raise ValueError("Geliştirme seti olarak test seti verilemez: " + gelistirme_klasoru)
    ek_veri, ek_gelistirme = ek_veri or [], ek_gelistirme or []
    # eğitimde görülen sahne geliştirme setinde olursa en iyi tur yanlış seçilir (Windows'ta A ve a aynı klasördür)
    egitim_yollari, gelistirme_yollari = (
        {os.path.normcase(os.path.realpath(k)) for k in klasorler}
        for klasorler in ([veri_klasoru] + ek_veri, [gelistirme_klasoru] + ek_gelistirme))
    ortak = egitim_yollari & gelistirme_yollari
    if ortak:
        raise ValueError("Eğitim ve geliştirme seti aynı klasör olamaz: " + ", ".join(ortak))
    torch.manual_seed(tohum)
    np.random.seed(tohum)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"

    veri_seti = EgitimVeriSeti(veri_klasoru, artirma=True)
    if ek_veri:
        veri_seti = ConcatDataset([veri_seti] + [EgitimVeriSeti(k, artirma=True) for k in ek_veri])
    yukleyici = DataLoader(veri_seti, batch_size=yigin, shuffle=True, num_workers=0)
    gelistirme = hazir_set_yukle(gelistirme_klasoru)
    for k in ek_gelistirme:
        gelistirme += npy_set_yukle(k)

    if not gelistirme:
        raise ValueError("Geliştirme seti boş: en iyi tur seçilemez")

    model = (model_yukle(baslangic_modeli) if baslangic_modeli else YogunlukAgi()).to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=ogrenme_orani, weight_decay=1e-4)
    zamanlayici = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=tur, eta_min=1e-5
    )

    param_sayisi = sum(p.numel() for p in model.parameters())
    print(
        f"Cihaz: {cihaz} | Parametre: {param_sayisi} | "
        f"Eğitim: {len(veri_seti)} | Geliştirme: {len(gelistirme)}"
    )

    en_iyi_omh = float("inf")
    en_iyi_tam = 0
    en_iyi_tur = 0
    sabir_sayac = 0
    baslangic = time.time()

    for t in range(1, tur + 1):
        model.train()
        toplam_kayip = 0.0
        ornek_sayisi = 0
        for girdi, hedef in yukleyici:
            girdi = girdi.to(cihaz)
            hedef = hedef.to(cihaz)
            opt.zero_grad()
            toplam, _, _ = kayip_hesapla(model(girdi), hedef)
            toplam.backward()
            opt.step()
            toplam_kayip += toplam.item() * girdi.size(0)
            ornek_sayisi += girdi.size(0)

        ort_kayip = toplam_kayip / max(1, ornek_sayisi)
        mevcut_lr = opt.param_groups[0]["lr"]
        zamanlayici.step()

        model.eval()
        surekli_hatalar = []
        tam_hatalar = []
        tam_dogru = 0
        with torch.no_grad():
            for i in range(0, len(gelistirme), yigin):
                dilim = gelistirme[i : i + yigin]
                girdiler = torch.from_numpy(
                    np.stack([k["girdi"] for k in dilim])
                ).to(cihaz)
                tahminler = model(girdiler).sum(dim=(1, 2, 3)).cpu().numpy()
                for ham, kayit in zip(tahminler, dilim):
                    gercek = int(kayit["sayi"])
                    ham_f = float(ham)
                    yuvarlak = max(0, int(round(ham_f)))
                    surekli_hatalar.append(abs(ham_f - gercek))
                    tam_hatalar.append(abs(yuvarlak - gercek))
                    if yuvarlak == gercek:
                        tam_dogru += 1

        surekli_omh = float(np.mean(surekli_hatalar)) if surekli_hatalar else 0.0
        omh = float(np.mean(tam_hatalar)) if tam_hatalar else 0.0
        isaret = ""

        if surekli_omh < en_iyi_omh:
            en_iyi_omh = surekli_omh
            en_iyi_tam = tam_dogru
            en_iyi_tur = t
            sabir_sayac = 0
            isaret = " *"
            ust = os.path.dirname(model_yolu)
            if ust:
                os.makedirs(ust, exist_ok=True)
            torch.save(
                {
                    "agirliklar": model.state_dict(),
                    "tur": int(t),
                    "gelistirme_surekli_omh": float(surekli_omh),
                    "gelistirme_tam_dogru": int(tam_dogru),
                    "ayarlar": {
                        "giris_genislik": int(GIRIS_GENISLIK),
                        "giris_yukseklik": int(GIRIS_YUKSEKLIK),
                        "harita_adim": int(HARITA_ADIM),
                        "gauss_sigma": float(GAUSS_SIGMA),
                        "harita_olcek": float(HARITA_OLCEK),
                        "sayim_agirlik": float(SAYIM_AGIRLIK),
                    },
                },
                model_yolu,
            )
        else:
            sabir_sayac += 1

        print(
            f"Tur {t:02d}/{tur:02d} | egitim={ort_kayip:.4f} | "
            f"gel_somh={surekli_omh:.3f} | gel_omh={omh:.2f} | "
            f"tam={tam_dogru}/{len(gelistirme)} | lr={mevcut_lr:.5f}{isaret}",
            flush=True,
        )

        if sabir_sayac >= sabir:
            print(f"Erken durdurma: {t}. turda sonlandı.", end=" ")
            break

    sure_sn = time.time() - baslangic
    print(
        f"En iyi model: {model_yolu} "
        f"(tam={en_iyi_tam}/{len(gelistirme)}, somh={en_iyi_omh:.3f}, süre={sure_sn:.1f} sn)"
    )
    return {
        "en_iyi_tur": int(en_iyi_tur),
        "gelistirme_surekli_omh": float(en_iyi_omh),
        "gelistirme_tam_dogru": int(en_iyi_tam),
        "sure_sn": float(sure_sn),
    }


def _argumanlari_coz() -> argparse.Namespace:
    cozucu = argparse.ArgumentParser(description="Yoğunluk haritası ağı eğitimi")
    cozucu.add_argument("--veri", default=VARSAYILAN_VERI_KLASORU)
    cozucu.add_argument("--gelistirme", default=VARSAYILAN_GELISTIRME_KLASORU)
    cozucu.add_argument("--cikti", default=VARSAYILAN_MODEL_YOLU)
    cozucu.add_argument("--tur", type=int, default=60)
    cozucu.add_argument("--yigin", type=int, default=16)
    cozucu.add_argument("--lr", type=float, default=1e-3)
    cozucu.add_argument("--sabir", type=int, default=12)
    cozucu.add_argument("--tohum", type=int, default=42)
    cozucu.add_argument("--ek-veri", nargs="+", help="ek eğitim setleri (ag.veri --telefon / --kucuk)")
    cozucu.add_argument("--ek-gelistirme", nargs="+", help="ek geliştirme setleri")
    cozucu.add_argument("--baslangic", help="eğitime bu modelin ağırlıklarından başla")
    return cozucu.parse_args()


if __name__ == "__main__":
    arg = _argumanlari_coz()
    egit(
        veri_klasoru=arg.veri,
        gelistirme_klasoru=arg.gelistirme,
        model_yolu=arg.cikti,
        tur=arg.tur,
        yigin=arg.yigin,
        ogrenme_orani=arg.lr,
        sabir=arg.sabir,
        tohum=arg.tohum,
        ek_veri=arg.ek_veri,
        ek_gelistirme=arg.ek_gelistirme,
        baslangic_modeli=arg.baslangic,
    )
