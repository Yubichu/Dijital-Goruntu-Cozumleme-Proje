"""İki olay defterini karşılaştırır: bölge başına net satış ve olay eşleşmesi.

    python -m araclar.defter_karsilastir gercek.csv olaylar.csv
"""

import argparse
from datetime import datetime

import olay_defteri

OLAYLAR = ("satis", "iade", "ekleme", "fire")


def _zaman(satir):
    return datetime.fromisoformat(satir["zaman"])


def karsilastir(gercek, olculen, pay_saniye=5):
    """Bölge tablosu, yakalama oranı (eşleşen/gerçek) ve isabet oranı (eşleşen/ölçülen)."""
    bolgeler = sorted({s["bolge"] for s in gercek} | {s["bolge"] for s in olculen})
    tablo = []
    for bolge in bolgeler:
        g = [s for s in gercek if s["bolge"] == bolge]
        o = [s for s in olculen if s["bolge"] == bolge]
        g_net = sum(s["adet"] for s in g if s["olay"] == "satis") - \
                sum(s["adet"] for s in g if s["olay"] == "iade")
        o_net = sum(s["adet"] for s in o if s["olay"] == "satis") - \
                sum(s["adet"] for s in o if s["olay"] == "iade")
        tablo.append({"bolge": bolge, "gercek": g_net, "olculen": o_net,
                      "fark": abs(g_net - o_net)})

    gercek_olaylar = [s for s in gercek if s["olay"] in OLAYLAR]
    olculen_olaylar = [s for s in olculen if s["olay"] in OLAYLAR]
    # Aynı bölge, olay ve adetteki olaylar zamana göre sıralanıp baştan eşlenir: biri pay içindeyse
    # eşleşir, değilse erken olan atlanır. Zaman tek boyutlu olduğu için bu en çok eşleşmeyi verir
    # (ör. gerçek 0 ve 5 sn, ölçülen 4 ve 9 sn: 0-4 ve 5-9 eşleşir).
    eslesen = 0
    gruplar = {(s["bolge"], s["olay"], s["adet"]) for s in gercek_olaylar + olculen_olaylar}
    for grup in gruplar:
        g = sorted(_zaman(s) for s in gercek_olaylar if (s["bolge"], s["olay"], s["adet"]) == grup)
        o = sorted(_zaman(s) for s in olculen_olaylar if (s["bolge"], s["olay"], s["adet"]) == grup)
        i = j = 0
        while i < len(g) and j < len(o):
            fark = (o[j] - g[i]).total_seconds()
            if abs(fark) <= pay_saniye:
                eslesen += 1
                i += 1
                j += 1
            elif fark > 0:          # ölçülen çok sonra: bu gerçek olay kaçırılmış
                i += 1
            else:                   # ölçülen çok önce: sahte olay
                j += 1

    yakalama = eslesen / len(gercek_olaylar) if gercek_olaylar else 1.0
    isabet = eslesen / len(olculen_olaylar) if olculen_olaylar else 1.0
    return tablo, yakalama, isabet


def main():
    ap = argparse.ArgumentParser(description="İki olay defterini karşılaştırır.")
    ap.add_argument("gercek")
    ap.add_argument("olculen")
    ap.add_argument("--pay", type=float, default=5, help="en çok zaman farkı (saniye)")
    secenek = ap.parse_args()

    tablo, yakalama, isabet = karsilastir(olay_defteri.oku(secenek.gercek),
                                          olay_defteri.oku(secenek.olculen), secenek.pay)
    print("bolge gercek olculen fark")
    for r in tablo:
        print(r["bolge"], r["gercek"], r["olculen"], r["fark"])
    print("NET FARK TOPLAMI", sum(r["fark"] for r in tablo))
    print("YAKALAMA", round(yakalama, 3))
    print("ISABET", round(isabet, 3))


if __name__ == "__main__":
    main()