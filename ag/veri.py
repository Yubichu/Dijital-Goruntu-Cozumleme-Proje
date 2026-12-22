"""Sentetik eğitim verisi üretimi, hedef yoğunluk haritası ve PyTorch veri yükleyici."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ag import (
    GAUSS_SIGMA,
    GIRIS_GENISLIK,
    GIRIS_YUKSEKLIK,
    HARITA_GENISLIK,
    HARITA_YUKSEKLIK,
    VARSAYILAN_VERI_KLASORU,
    YASAKLI_TOHUMLAR,
)
from ag.telefon_sahne import CH, CW, _zemin, telefon_sahnesi
from araclar.sentetik_veri import GENISLIK, TURLER, YUKSEKLIK, jpeg, sahne_uret


def goruntu_oku_bgr(yol: str) -> np.ndarray:
    """Türkçe karakterli Windows yollarında güvenli BGR görüntü okuma."""
    dosya = Path(yol)
    if not dosya.exists():
        raise FileNotFoundError(f"Görüntü bulunamadı: {yol}")
    ham = np.fromfile(str(dosya), dtype=np.uint8)
    goruntu = cv2.imdecode(ham, cv2.IMREAD_COLOR)
    if goruntu is None:
        raise ValueError(f"Görüntü açılamadı: {yol}")
    return goruntu


def girdi_hazirla(goruntu_bgr: np.ndarray, bos_bgr: np.ndarray) -> np.ndarray:
    """BGR sahne ve boş tepsiyi (6, 256, 384) float32 [0, 1] girdisine çevirir."""
    hedef_boyut = (GIRIS_GENISLIK, GIRIS_YUKSEKLIK)
    if goruntu_bgr.shape[0] > goruntu_bgr.shape[1]:
        # dikey fotoğraf: yatay girdiye sıkıştırılırsa ekmekler ezilir; döndürmek sayıyı değiştirmez
        if bos_bgr.shape[0] > bos_bgr.shape[1]:
            bos_bgr = cv2.rotate(bos_bgr, cv2.ROTATE_90_CLOCKWISE)
        goruntu_bgr = cv2.rotate(goruntu_bgr, cv2.ROTATE_90_CLOCKWISE)
    if goruntu_bgr.shape[:2] != (GIRIS_YUKSEKLIK, GIRIS_GENISLIK):
        goruntu_bgr = cv2.resize(goruntu_bgr, hedef_boyut, interpolation=cv2.INTER_AREA)
    if bos_bgr.shape[:2] != (GIRIS_YUKSEKLIK, GIRIS_GENISLIK):
        bos_bgr = cv2.resize(bos_bgr, hedef_boyut, interpolation=cv2.INTER_AREA)
    birlesik = np.concatenate([goruntu_bgr, bos_bgr], axis=2)
    return birlesik.transpose(2, 0, 1).astype(np.float32) / 255.0


def maske_merkezi(maske: np.ndarray) -> tuple[float, float] | None:
    """İkili ekmek maskesinin (cx, cy) ağırlık merkezini döndürür."""
    ys, xs = np.where(maske)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def cokgen_merkezi(cokgen: list) -> tuple[float, float] | None:
    """Bir ekmeğin kontur listesinden moment tabanlı (cx, cy) merkezini bulur."""
    m00_top = m10_top = m01_top = 0.0
    parcalar = []
    for kontur in cokgen:
        if len(kontur) == 0:
            continue
        dizi = np.asarray(kontur, dtype=np.int32).reshape(-1, 1, 2)
        parcalar.append(dizi.reshape(-1, 2))
        m = cv2.moments(dizi)
        m00_top += m["m00"]
        m10_top += m["m10"]
        m01_top += m["m01"]
    if m00_top > 0.0:
        return float(m10_top / m00_top), float(m01_top / m00_top)
    if not parcalar:
        return None
    noktalar = np.vstack(parcalar)
    return float(noktalar[:, 0].mean()), float(noktalar[:, 1].mean())


def hedef_harita_uret(
    merkezler: list[tuple[float, float]],
    genislik: int = GENISLIK,
    yukseklik: int = YUKSEKLIK,
    sigma: float = GAUSS_SIGMA,
) -> np.ndarray:
    """Her merkez için toplamı 1 olan 2B Gauss tepe ekleyerek (64, 96) harita üretir."""
    harita = np.zeros((HARITA_YUKSEKLIK, HARITA_GENISLIK), dtype=np.float32)
    xx = np.arange(HARITA_GENISLIK, dtype=np.float32)[None, :] + 0.5
    yy = np.arange(HARITA_YUKSEKLIK, dtype=np.float32)[:, None] + 0.5
    olcek_x = HARITA_GENISLIK / genislik
    olcek_y = HARITA_YUKSEKLIK / yukseklik
    iki_sigma_kare = 2.0 * (sigma ** 2)
    for cx, cy in merkezler:
        gx = (cx + 0.5) * olcek_x
        gy = (cy + 0.5) * olcek_y
        g = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / iki_sigma_kare).astype(np.float32)
        toplam = float(g.sum())
        if toplam > 0.0:
            harita += g / toplam
    return harita


def _tek_egitim_sahnesi(gorev: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windows multiprocessing uyumlu tek sentetik sahne üreticisi."""
    i, tohum, tur, dizilim, karisik, bos_mu = gorev
    rng = np.random.default_rng([tohum, i])
    adet = 0 if bos_mu else int(rng.integers(1, 13))
    goruntu, bos, maskeler, _, _ = sahne_uret(
        rng, tur=tur, adet=adet, dizilim=dizilim, isik=True, karisik=karisik
    )
    goruntu = jpeg(goruntu, int(rng.integers(75, 96)))
    bos = jpeg(bos, 93)
    hedef_boyut = (GIRIS_GENISLIK, GIRIS_YUKSEKLIK)
    g_kucuk = cv2.resize(goruntu, hedef_boyut, interpolation=cv2.INTER_AREA)
    b_kucuk = cv2.resize(bos, hedef_boyut, interpolation=cv2.INTER_AREA)
    merkezler = [m for maske in maskeler if (m := maske_merkezi(maske)) is not None]
    hedef = hedef_harita_uret(merkezler, GENISLIK, YUKSEKLIK)
    return g_kucuk, b_kucuk, hedef


def _tek_telefon_sahnesi(gorev: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Telefonla çekilmiş gibi görünen tek sahne (ag/telefon_sahne.py)."""
    cv2.setNumThreads(1)
    i, tohum = gorev
    rng = np.random.default_rng([tohum, i])
    goruntu, bos, merkezler = telefon_sahnesi(rng)
    boyut = (GIRIS_GENISLIK, GIRIS_YUKSEKLIK)
    g = cv2.resize(jpeg(goruntu, int(rng.integers(60, 96))), boyut, interpolation=cv2.INTER_AREA)
    b = cv2.resize(jpeg(bos, int(rng.integers(60, 96))), boyut, interpolation=cv2.INTER_AREA)
    return g, b, hedef_harita_uret(merkezler, CW, CH)


def _tek_kucuk_sahne(gorev: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ekmeklerin küçük göründüğü sahne (kamera uzakta): bir sahne 0,35-0,8 katına küçültülüp
    görüntünün rastgele bir yerine konur; çevresi zemin dokusu ya da kenarın uzatılmışıdır."""
    cv2.setNumThreads(1)
    i, tohum = gorev
    rng = np.random.default_rng([tohum, i])
    if rng.random() < 0.5:
        goruntu, bos, merkezler = telefon_sahnesi(rng)
    else:
        goruntu, bos, maskeler, _, _ = sahne_uret(
            rng, tur=list(TURLER)[rng.integers(len(TURLER))], adet=int(rng.integers(0, 13)),
            dizilim=str(rng.choice(["ayrik", "degen", "yigin"], p=[0.2, 0.3, 0.5])), isik=True,
            karisik=bool(rng.random() < 0.18))
        merkezler = [m for maske in maskeler if (m := maske_merkezi(maske)) is not None]
    h, w = goruntu.shape[:2]
    oran = rng.uniform(0.35, 0.8)
    kw, kh = int(GIRIS_GENISLIK * oran), int(GIRIS_YUKSEKLIK * oran)
    x, y = int(rng.integers(0, GIRIS_GENISLIK - kw + 1)), int(rng.integers(0, GIRIS_YUKSEKLIK - kh + 1))
    zemin = None
    if rng.random() < 0.6:
        zemin = cv2.resize(np.clip(_zemin(rng), 0, 255).astype(np.float32), (GIRIS_GENISLIK, GIRIS_YUKSEKLIK),
                           interpolation=cv2.INTER_AREA)
    sonuc = []
    for resim in (goruntu, bos):
        kucuk = cv2.resize(resim, (kw, kh), interpolation=cv2.INTER_AREA)
        if zemin is None:
            tuval = cv2.copyMakeBorder(kucuk, y, GIRIS_YUKSEKLIK - kh - y, x, GIRIS_GENISLIK - kw - x,
                                       cv2.BORDER_REPLICATE)
        else:
            tuval = np.clip(zemin * rng.uniform(0.85, 1.15), 0, 255).astype(np.uint8)
            tuval[y:y + kh, x:x + kw] = kucuk
        sonuc.append(jpeg(tuval, int(rng.integers(75, 96))))
    merkezler = [(x + cx * kw / w, y + cy * kh / h) for cx, cy in merkezler]
    return sonuc[0], sonuc[1], hedef_harita_uret(merkezler, GIRIS_GENISLIK, GIRIS_YUKSEKLIK)


def telefon_seti_uret(hedef_klasor: str, adet: int, tohum: int, islemci: int = 4, kucuk: bool = False) -> None:
    """Telefon görünümlü (kucuk=True: küçük görünen ekmekli) sahneleri egitim_seti_uret ile aynı
    .npy biçiminde kaydeder."""
    if tohum in YASAKLI_TOHUMLAR:
        raise ValueError(f"Yasaklı tohum kullanılamaz: {tohum}")
    with Pool(islemci) as havuz:
        sonuclar = havuz.map(_tek_kucuk_sahne if kucuk else _tek_telefon_sahnesi, [(i, tohum) for i in range(adet)], chunksize=8)
    klasor = Path(hedef_klasor)
    klasor.mkdir(parents=True, exist_ok=True)
    for ad, k in (("goruntuler", 0), ("boslar", 1), ("hedefler", 2)):
        np.save(klasor / (ad + ".npy"), np.stack([s[k] for s in sonuclar]))
    (klasor / "meta.json").write_text(
        json.dumps({"adet": adet, "tohum": tohum, "tur": "kucuk" if kucuk else "telefon"}, indent=2), encoding="utf-8")


def npy_set_yukle(klasor: str) -> list[dict]:
    """telefon_seti_uret çıktısını değerlendirme biçiminde (girdi, sayi) yükler."""
    yol = Path(klasor)
    g, b, h = (np.load(yol / (ad + ".npy")) for ad in ("goruntuler", "boslar", "hedefler"))
    return [{"girdi": girdi_hazirla(g[i], b[i]), "sayi": int(round(float(h[i].sum())))} for i in range(len(h))]


def egitim_seti_uret(
    hedef_klasor: str = VARSAYILAN_VERI_KLASORU,
    adet: int = 2400,
    tohum: int = 10001,
    islemci: int = 4,
) -> dict:
    """Sentetik eğitim setini üretip .npy ve meta.json dosyaları olarak kaydeder."""
    if tohum in YASAKLI_TOHUMLAR:
        raise ValueError(f"Yasaklı tohum kullanılamaz: {tohum}")

    bos_adet = max(1, int(round(adet * 0.02))) if adet >= 50 else 0
    kalan = adet - bos_adet
    karisik_adet = int(round(kalan * 0.18))
    tek_tur_adet = kalan - karisik_adet
    dizilim_dongusu = ("ayrik",) * 2 + ("degen",) * 3 + ("yigin",) * 5
    tur_listesi = list(TURLER)

    dagilim = {"ayrik": 0, "degen": 0, "yigin": 0, "bos": 0, "karisik": 0}
    gorevler = []
    for j in range(kalan):
        dizilim = dizilim_dongusu[j % 10]
        dagilim[dizilim] += 1
        karisik = j >= tek_tur_adet
        if karisik:
            tur = None
            dagilim["karisik"] += 1
        else:
            tur = tur_listesi[j % len(tur_listesi)]
        gorevler.append((j, tohum, tur, dizilim, karisik, False))
    for k in range(bos_adet):
        dagilim["bos"] += 1
        gorevler.append((kalan + k, tohum, None, "ayrik", False, True))

    if islemci > 1:
        with Pool(islemci) as havuz:
            sonuclar = havuz.map(_tek_egitim_sahnesi, gorevler)
    else:
        sonuclar = [_tek_egitim_sahnesi(g) for g in gorevler]

    goruntuler = np.empty((adet, GIRIS_YUKSEKLIK, GIRIS_GENISLIK, 3), dtype=np.uint8)
    boslar = np.empty((adet, GIRIS_YUKSEKLIK, GIRIS_GENISLIK, 3), dtype=np.uint8)
    hedefler = np.empty((adet, HARITA_YUKSEKLIK, HARITA_GENISLIK), dtype=np.float32)
    for idx, (g, b, h) in enumerate(sonuclar):
        goruntuler[idx] = g
        boslar[idx] = b
        hedefler[idx] = h

    klasor = Path(hedef_klasor)
    klasor.mkdir(parents=True, exist_ok=True)
    np.save(klasor / "goruntuler.npy", goruntuler)
    np.save(klasor / "boslar.npy", boslar)
    np.save(klasor / "hedefler.npy", hedefler)

    meta = {"adet": int(adet), "tohum": int(tohum), "sigma": float(GAUSS_SIGMA), "dagilim": dagilim}
    (klasor / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


class EgitimVeriSeti(Dataset):
    """Diskteki .npy eğitim setini yükleyen ve isteğe bağlı artırma uygulayan Dataset."""

    def __init__(self, klasor: str = VARSAYILAN_VERI_KLASORU, artirma: bool = True):
        yol = Path(klasor)
        self.goruntuler = np.load(yol / "goruntuler.npy")
        self.boslar = np.load(yol / "boslar.npy")
        self.hedefler = np.load(yol / "hedefler.npy")
        self.artirma = artirma

    def __len__(self) -> int:
        return len(self.hedefler)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = girdi_hazirla(self.goruntuler[i], self.boslar[i])
        h = self.hedefler[i].copy()
        if self.artirma:
            if np.random.random() < 0.5:
                x = x[:, :, ::-1].copy()
                h = h[:, ::-1].copy()
            if np.random.random() < 0.5:
                x = x[:, ::-1, :].copy()
                h = h[::-1, :].copy()
            if np.random.random() < 0.5:
                x[:3] = np.clip(
                    x[:3] * np.random.uniform(0.88, 1.12) + np.random.uniform(-0.04, 0.04),
                    0.0,
                    1.0,
                )
        return torch.from_numpy(x), torch.from_numpy(h[None, :, :])


def hazir_set_yukle(klasor: str) -> list[dict]:
    """etiketler.json içeren hazır değerlendirme setini belleğe yükler."""
    kok = Path(klasor)
    kayitlar = json.loads((kok / "etiketler.json").read_text(encoding="utf-8"))
    sonuc = []
    for kayit in kayitlar:
        goruntu = goruntu_oku_bgr(str(kok / kayit["dosya"]))
        bos = goruntu_oku_bgr(str(kok / kayit["bos"]))
        girdi = girdi_hazirla(goruntu, bos)
        merkezler = [
            m for cokgen in kayit.get("cokgenler", []) if (m := cokgen_merkezi(cokgen)) is not None
        ]
        h, w = goruntu.shape[:2]
        if h > w:                      # girdi_hazirla dikey fotoğrafı saat yönünde döndürür: merkezler de döner
            merkezler = [(h - 1 - cy, cx) for cx, cy in merkezler]
            h, w = w, h
        hedef = hedef_harita_uret(merkezler, w, h)
        sonuc.append(
            {
                "girdi": girdi,
                "hedef": hedef,
                "sayi": int(kayit.get("sayi", len(merkezler))),
                "dizilim": kayit.get("dizilim", ""),
                "tur": kayit.get("tur", ""),
                "dosya": kayit["dosya"],
                "bos": kayit["bos"],
            }
        )
    return sonuc


if __name__ == "__main__":
    ayristirici = argparse.ArgumentParser(description="Sentetik ekmek eğitim seti üreticisi")
    ayristirici.add_argument("--hedef", default=VARSAYILAN_VERI_KLASORU)
    ayristirici.add_argument("--adet", type=int, default=2400)
    ayristirici.add_argument("--tohum", type=int, default=10001)
    ayristirici.add_argument("--islemci", type=int, default=4)
    ayristirici.add_argument("--telefon", action="store_true",
                             help="telefonla çekilmiş gibi sahneler üret (ag/telefon_sahne.py)")
    ayristirici.add_argument("--kucuk", action="store_true",
                             help="ekmeklerin küçük göründüğü sahneler üret (kamera uzakta)")
    arg = ayristirici.parse_args()

    if arg.telefon or arg.kucuk:
        telefon_seti_uret(arg.hedef, arg.adet, arg.tohum, arg.islemci, arg.kucuk)
        print(f"{arg.adet} {'küçük ekmekli' if arg.kucuk else 'telefon'} sahne -> {arg.hedef}")
        raise SystemExit
    print(f"Eğitim seti üretiliyor: {arg.adet} sahne (tohum={arg.tohum}, işlemci={arg.islemci})...")
    meta = egitim_seti_uret(arg.hedef, arg.adet, arg.tohum, arg.islemci)
    d = meta["dagilim"]
    print(
        f"Tamamlandı: {meta['adet']} sahne -> {arg.hedef} "
        f"(ayrık={d['ayrik']}, değen={d['degen']}, yığın={d['yigin']}, "
        f"boş={d['bos']}, karışık={d['karisik']})"
    )
