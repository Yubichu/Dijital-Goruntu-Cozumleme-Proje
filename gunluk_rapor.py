"""Olay defterinden günlük satış özeti ve ertesi hafta için üretim önerisi.

    python gunluk_rapor.py olaylar.csv --gun 2026-12-20 --kapanis-saati 20:00
"""

import argparse
from datetime import date, datetime, timedelta

import olay_defteri


def gunluk_ozet(satirlar, gun, kapanis_saati="20:00"):
    """Bir günün tür bazında satış, iade, ekleme, fire, kalan ve toplanan sayıları.

    Kapanış saatinden önceki hareketler günün satışıdır. Kapanıştan sonra (ve tam kapanış saatinde)
    tepsiden giden ekmek (satis ya da fire diye yazılmış olsa da) 'toplanan'dır; o saatten sonra
    geri konan ekmek toplanandan düşülür. kalan = kapanış saatindeki stok (toplamadan önce).
    Program gün içinde yeniden başlatılırsa tepsinin stoğu yeni açılış adedinden devam eder.
    olculdu: o gün en az bir hareket ya da kapanış sayımı var (yalnız açılış varsa kamera çalışmamıştır)."""
    gun_satirlari = sorted((s for s in satirlar if s["zaman"][:10] == gun),
                           key=lambda s: s["zaman"])
    sonuc = {}
    for s in gun_satirlari:
        tur = s["tur"]
        o = sonuc.setdefault(tur, {"satis": 0, "iade": 0, "ekleme": 0, "fire": 0,
                                   "toplanan": 0, "bosaldi": False, "olculdu": False, "bolgeler": {}})
        adet = int(s["adet"])
        kapanistan_sonra = s["zaman"][11:16] >= kapanis_saati
        if s["olay"] != "acilis":
            o["olculdu"] = True
        if s["olay"] == "kapanis":
            continue
        if kapanistan_sonra:
            if s["olay"] != "acilis":
                o["toplanan"] += adet if s["olay"] in ("satis", "fire") else -adet
                continue
            # kapanıştan sonra yeniden açıldı (türü değişmiş de olabilir): kapanıştaki stok kalır
            if any(s["bolge"] in t["bolgeler"] for t in sonuc.values()):
                continue
        if s["olay"] == "acilis":              # tepside artık bu tür var: başka türün stoğundan çıkar
            for diger in sonuc.values():
                if diger is not o:
                    diger["bolgeler"].pop(s["bolge"], None)
        else:
            o[s["olay"]] += adet               # satis, iade, ekleme, fire

        # Boşalma: kapanıştan önce türün bütün tepsileri AYNI ANDA boş kaldı mı? (biri boşken
        # öbüründe ekmek varsa talep karşılanmıştır)
        bolge = o["bolgeler"].setdefault(s["bolge"], {"stok": 0})
        if s["olay"] == "acilis":
            bolge["stok"] = adet
        elif s["olay"] in ("ekleme", "iade"):
            bolge["stok"] += adet
        else:                                  # satis, fire
            bolge["stok"] -= adet
            if all(b["stok"] <= 0 for b in o["bolgeler"].values()):
                o["bosaldi"] = True

    # Bölgelerin toplamından tür özeti çıkar.
    for o in sonuc.values():
        o["net"] = o["satis"] - o["iade"]
        o["kalan"] = sum(b["stok"] for b in o["bolgeler"].values())
        o["toplanan"] = max(0, o["toplanan"])  # kapanıştan sonra yalnız ekmek eklendiyse toplanan yoktur
        del o["bolgeler"]
    return sonuc


def saatlik_satis(satirlar, gun, kapanis_saati="20:00"):
    """Tür başına {saat: net satış}; iade kendi saatinden düşülür."""
    sonuc = {}
    for s in satirlar:
        if s["zaman"][:10] != gun or s["zaman"][11:16] >= kapanis_saati:
            continue
        if s["olay"] not in ("satis", "iade"):
            continue
        saat = int(s["zaman"][11:13])
        isaret = 1 if s["olay"] == "satis" else -1
        sonuc.setdefault(s["tur"], {})
        sonuc[s["tur"]][saat] = sonuc[s["tur"]].get(saat, 0) + isaret * int(s["adet"])
    return sonuc


BOSALMA_EKI = 3   # raf kapanıştan önce boşaldıysa talep satıştan fazladır: o günün satışına eklenir


def uretim_onerisi(satislar, bosalmalar, guvenlik_payi=3):
    """Geçmiş günlerin ortalaması + güvenlik payı.
    İki ek ayrı şeydir: BOSALMA_EKI yalnız raf erken boşalan günlerin satışını düzeltir (o gün
    gelen ama ekmek bulamayan müşteriler satışa yansımadı); guvenlik_payi her öneriye bir kez eklenir."""
    if not satislar:
        return None
    duzeltilmis = [satis + BOSALMA_EKI if bosaldi else satis
                   for satis, bosaldi in zip(satislar, bosalmalar)]
    return max(0, round(sum(duzeltilmis) / len(duzeltilmis)) + guvenlik_payi)


def gun_icin_oneri(satirlar, hedef_gun, guvenlik_payi=3, kapanis_saati="20:00"):
    """Hedef günden 7/14/21/28 gün önceki günlerden tür başına (öneri, hafta) döndürür."""
    hedef = date.fromisoformat(hedef_gun)
    turler = []
    for s in satirlar:
        if s["tur"] not in turler:
            turler.append(s["tur"])

    sonuc = {}
    for tur in turler:
        satislar, bosalmalar = [], []
        for hafta in (1, 2, 3, 4):
            gun = (hedef - timedelta(days=7 * hafta)).isoformat()
            ozet = gunluk_ozet(satirlar, gun, kapanis_saati)
            if tur in ozet and ozet[tur]["olculdu"]:
                satislar.append(ozet[tur]["net"])
                bosalmalar.append(ozet[tur]["bosaldi"])
        if satislar:
            sonuc[tur] = (uretim_onerisi(satislar, bosalmalar, guvenlik_payi), len(satislar))
        else:
            sonuc[tur] = None
    return sonuc


def main():
    ayar = argparse.ArgumentParser(description="Günlük ekmek raporu ve üretim önerisi.")
    ayar.add_argument("defter")
    ayar.add_argument("--gun", help="rapor günü (YYYY-MM-DD); verilmezse defterin son günü")
    ayar.add_argument("--kapanis-saati", dest="kapanis_saati", default="20:00")
    ayar.add_argument("--guvenlik-payi", dest="guvenlik_payi", type=int, default=3)
    secim = ayar.parse_args()

    try:
        kapanis = datetime.strptime(secim.kapanis_saati, "%H:%M")
    except ValueError:
        raise SystemExit("--kapanis-saati SS:DD biçiminde olmalı, ör. 20:00")
    secim.kapanis_saati = kapanis.strftime("%H:%M")      # 7:00 -> 07:00 (metin karşılaştırması için)
    try:
        satirlar = olay_defteri.oku(secim.defter)
    except (OSError, ValueError) as e:
        raise SystemExit(str(e))
    if not satirlar:
        raise SystemExit("defter boş: " + secim.defter)
    gun = secim.gun or satirlar[-1]["zaman"][:10]
    try:
        date.fromisoformat(gun)
    except ValueError:
        raise SystemExit("--gun YYYY-AA-GG biçiminde olmalı, ör. 2026-12-20")

    for tur, o in gunluk_ozet(satirlar, gun, secim.kapanis_saati).items():
        print(f"{tur} | satis {o['satis']} | iade {o['iade']} | net {o['net']} | "
              f"ekleme {o['ekleme']} | fire {o['fire']} | kalan {o['kalan']} | "
              f"toplanan {o['toplanan']}")

    for tur, saatler in saatlik_satis(satirlar, gun, secim.kapanis_saati).items():
        for saat in sorted(saatler):
            print(f"saat {saat:02d} | {tur} | {saatler[saat]}")

    hedef = (date.fromisoformat(gun) + timedelta(days=7)).isoformat()
    for tur, oneri in gun_icin_oneri(satirlar, hedef, secim.guvenlik_payi,
                                      secim.kapanis_saati).items():
        if oneri is None:
            print(f"oneri {hedef} | {tur} | veri yok")
        else:
            print(f"oneri {hedef} | {tur} | {oneri[0]} | {oneri[1]} hafta")

    bolge_tur = {s["bolge"]: s["tur"] for s in satirlar if s["zaman"][:10] == gun}
    for (denetim_gun, bolge), fark in olay_defteri.stok_denetle(satirlar).items():
        if denetim_gun == gun and fark != 0:
            print(f"UYARI {gun} | {bolge} | {bolge_tur.get(bolge, '')} | kapanis farki {fark}")


if __name__ == "__main__":
    main()