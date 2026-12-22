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


def _ayrac(baslik):
    """Başlık satırındaki ayraç: ';' (Türkçe Excel) ya da ','."""
    return ";" if baslik.count(";") > baslik.count(",") else ","


def ekle(yol, satirlar):
    """Satırları (sözlük listesi) defterin sonuna yazar; dosya yoksa başlığıyla açar."""
    yeni = not os.path.exists(yol) or os.path.getsize(yol) == 0
    ayrac, sutunlar = ",", SUTUNLAR
    if not yeni:            # Excel ';' ile kaydetmiş olabilir: aynı ayraçla devam edilir
        with open(yol, newline="", encoding="utf-8-sig") as f:
            ilk = f.readline()
        ayrac = _ayrac(ilk)
        sutunlar = next(csv.reader([ilk.strip()], delimiter=ayrac), [])   # Excel'de yer değiştirmiş olabilir
        if set(SUTUNLAR) - set(sutunlar):
            raise ValueError(f"{yol}: defter sütunları {','.join(SUTUNLAR)} olmalı; dosyaya yazılmadı")
    # yeni dosya BOM'lu UTF-8 açılır: Excel Türkçe karakterleri doğru gösterir
    with open(yol, "a", newline="", encoding="utf-8-sig" if yeni else "utf-8") as f:
        yaz = csv.DictWriter(f, sutunlar, delimiter=ayrac)
        if yeni:
            yaz.writeheader()
        yaz.writerows(satirlar)


def oku(yol):
    """Defteri okur; adet tamsayı olur, satırlar zamana göre sıralanır."""
    with open(yol, newline="", encoding="utf-8-sig") as f:      # BOM'lu da BOM'suz da okunur
        metin = f.read()
    ayrac = _ayrac(metin.split("\n", 1)[0])
    okuyucu = csv.DictReader(metin.splitlines(), delimiter=ayrac)   # Excel ';' ile kaydetmiş olabilir
    if okuyucu.fieldnames is None or not set(SUTUNLAR) <= set(okuyucu.fieldnames):
        raise ValueError(f"{yol}: defter sütunları {','.join(SUTUNLAR)} olmalı")
    satirlar = []
    for s in okuyucu:
        try:
            adet = float(s["adet"])
        except (TypeError, ValueError):
            adet = -1
        if adet < 0 or adet != int(adet):
            raise ValueError(f"{yol}: adet sıfır ya da pozitif tamsayı olmalı: {s['adet']!r} ({s['zaman']})")
        satirlar.append(dict(s, adet=int(adet)))
    return sorted(satirlar, key=lambda s: s["zaman"])


def stok_denetle(satirlar):
    """Açılış + gelen - giden ile kapanış sayımının farkı. Döndürür: {(gün, bölge): fark}; 0 = tutuyor.

    Program gün içinde kapatılıp yeniden açılırsa her açılış-kapanış arası ayrı bir oturumdur:
    yeni açılış stoğu sayımla baştan alınır (önceki oturumun kalanı ikinci kez eklenmez) ve
    oturumların farkları toplanır."""
    beklenen, fark = {}, {}
    for s in sorted(satirlar, key=lambda s: s["zaman"]):
        anahtar = (s["zaman"][:10], s["bolge"])
        if s["olay"] == "kapanis":
            fark[anahtar] = fark.get(anahtar, 0) + beklenen.pop(anahtar, 0) - s["adet"]
        elif s["olay"] == "acilis":
            beklenen[anahtar] = s["adet"]          # yeni oturum: stok baştan sayılır
        else:
            beklenen[anahtar] = beklenen.get(anahtar, 0) + ISARET[s["olay"]] * s["adet"]
    return fark
