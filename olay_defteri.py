"""Olay defteri: tepsideki her ekmek hareketi CSV dosyasında bir satırdır.

    zaman,bolge,tur,olay,adet
    2026-12-20T09:14:05,T2,cavdar,satis,1

olay: acilis (gün başı stok), satis, iade, ekleme, fire, kapanis (gün sonu sayımı)
"""

import csv
import os

SUTUNLAR = ["zaman", "bolge", "tur", "olay", "adet"]
ISARET = {"acilis": 1, "ekleme": 1, "iade": 1, "satis": -1, "fire": -1}     # stoğu artırır / azaltır
SAYACTAN = {"alindi": "satis", "birakildi": "iade", "eklendi": "ekleme", "firinci_aldi": "fire"}


def ekle(yol, satirlar):
    """Satırları (sözlük listesi) defterin sonuna yazar; dosya yoksa başlığıyla açar."""
    yeni = not os.path.exists(yol) or os.path.getsize(yol) == 0
    # yeni dosya BOM'lu UTF-8 açılır: Excel Türkçe karakterleri doğru gösterir
    with open(yol, "a", newline="", encoding="utf-8-sig" if yeni else "utf-8") as f:
        yaz = csv.DictWriter(f, SUTUNLAR)
        if yeni:
            yaz.writeheader()
        yaz.writerows(satirlar)


def oku(yol):
    """Defteri okur; adet tamsayı olur, satırlar zamana göre sıralanır."""
    with open(yol, newline="", encoding="utf-8-sig") as f:      # BOM'lu da BOM'suz da okunur
        metin = f.read()
    ayrac = ";" if metin.split("\n", 1)[0].count(";") > metin.split("\n", 1)[0].count(",") else ","
    okuyucu = csv.DictReader(metin.splitlines(), delimiter=ayrac)   # Excel ';' ile kaydetmiş olabilir
    if okuyucu.fieldnames is None or not set(SUTUNLAR) <= set(okuyucu.fieldnames):
        raise ValueError(f"{yol}: defter sütunları {','.join(SUTUNLAR)} olmalı")
    satirlar = [dict(s, adet=int(float(s["adet"]))) for s in okuyucu]
    return sorted(satirlar, key=lambda s: s["zaman"])


def stok_denetle(satirlar):
    """Açılış + gelen - giden ile kapanış sayımının farkı. Döndürür: {(gün, bölge): fark}; 0 = tutuyor."""
    beklenen, sayilan = {}, {}
    for s in satirlar:
        anahtar = (s["zaman"][:10], s["bolge"])
        if s["olay"] == "kapanis":
            sayilan[anahtar] = s["adet"]
        else:
            beklenen[anahtar] = beklenen.get(anahtar, 0) + ISARET[s["olay"]] * s["adet"]
    return {a: beklenen.get(a, 0) - adet for a, adet in sayilan.items()}
