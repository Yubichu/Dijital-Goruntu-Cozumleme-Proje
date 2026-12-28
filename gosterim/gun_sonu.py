"""Örnek olay defterinden gün sonu sayfası yapar. Hesapların hepsi gunluk_rapor.py'den gelir.
ornek_defter.csv uydurma örnek veridir, gerçek bir fırının satışı değildir.

    python gosterim/gun_sonu.py          # -> ciktilar/gun_sonu.html
"""
import sys, os, html
from datetime import date, timedelta
PROJE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJE)
import olay_defteri
from gunluk_rapor import gunluk_ozet, saatlik_satis, gun_icin_oneri
BURA = os.path.dirname(os.path.abspath(__file__)); GUN = "2026-12-29"
AD = {"beyaz_somun": "Beyaz somun", "simit": "Simit", "cavdar": "Çavdar"}
S = olay_defteri.oku(os.path.join(BURA, "ornek_defter.csv"))
oz, saat = gunluk_ozet(S, GUN), saatlik_satis(S, GUN)
hedef = (date.fromisoformat(GUN) + timedelta(7)).isoformat(); on = gun_icin_oneri(S, hedef)
gunler = [(date.fromisoformat(GUN) - timedelta(7 * i)).isoformat() for i in (3, 2, 1, 0)]
kisa = lambda g: f"{int(g[8:])} {['Oca','Şub','Mar','Nis','May','Haz','Tem','Ağu','Eyl','Eki','Kas','Ara'][int(g[5:7]) - 1]}"
hepsi = {g: gunluk_ozet(S, g) for g in gunler}
top = {}
for d in saat.values():
    for h, n in d.items(): top[h] = top.get(h, 0) + n
enb = max(top.values())
sut = "".join(f'<div class="s"><b>{top.get(h, 0)}</b><i style="height:{150 * top.get(h, 0) / enb:.0f}px"></i><span>{h}</span></div>' for h in range(7, 20))
r1 = "".join(f'<tr><td>{AD[t]}</td><td class="b">{o["net"]}</td><td>{o["ekleme"]}</td><td>{o["fire"]}</td><td>{o["kalan"]}</td></tr>' for t, o in oz.items())
def hes(t):
    x = [hepsi[g][t] for g in gunler]; bos = [g for g in gunler if hepsi[g][t]["bosaldi"]]
    not_ = f'<br><small>{", ".join(kisa(g) for g in bos)}: raf erken boşaldı, 3 eklendi</small>' if bos else ""
    d = [o["net"] + (3 if o["bosaldi"] else 0) for o in x]
    return "".join(f'<td>{o["net"]}{" + 3" if o["bosaldi"] else ""}</td>' for o in x) + f'<td>{sum(d) / 4:g}'.replace(".", ",") + f'{not_}</td><td class="b">{on[t][0]}</td>'
r2 = "".join(f"<tr><td>{AD[t]}</td>{hes(t)}</tr>" for t in oz)
sayfa = f'''<!DOCTYPE html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Gün sonu raporu</title><style>
body{{margin:0;background:#fbfaf7;color:#24211c;font:19px/1.5 "Segoe UI",system-ui,sans-serif}}main{{max-width:1000px;margin:auto;padding:28px 24px 50px}}
h1{{font-size:34px;margin:0}}h2{{font-size:24px;margin:38px 0 10px}}.n{{background:#fbe9c6;padding:8px 14px;border-radius:8px;display:inline-block;margin:10px 0 0}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:10px 12px;border-bottom:1px solid #ddd7ca;text-align:right;vertical-align:top}}th:first-child,td:first-child{{text-align:left}}th{{font-weight:600;color:#6d665b;font-size:16px}}
.b{{font-weight:700;font-size:23px;color:#a85a12}}small{{color:#6d665b}}.g{{display:flex;align-items:flex-end;gap:10px;border-bottom:1px solid #ddd7ca}}
.s{{flex:1;text-align:center;font-size:16px}}.s i{{display:block;background:#a85a12;border-radius:4px 4px 0 0}}.s span{{color:#6d665b}}.k{{overflow-x:auto}}</style><main>
<h1>Gün sonu raporu, {kisa(GUN)} Salı</h1><p class="n">Örnek veri. Gerçek bir fırının satışı değil, raporun nasıl çıktığını gösteriyor.</p>
<h2>Bugün ne oldu?</h2><div class="k"><table><tr><th>Ekmek</th><th>Satılan</th><th>Fırıncı ekledi</th><th>Fırıncı aldı</th><th>Kalan</th></tr>{r1}</table></div>
<h2>Hangi saatte kaç ekmek satıldı?</h2><div class="g">{sut}</div>
<h2>Gelecek salı ({kisa(hedef)}) kaç ekmek üretilsin?</h2><div class="k"><table><tr><th>Ekmek</th>{"".join(f"<th>{kisa(g)}</th>" for g in gunler)}<th>Ortalama</th><th>Öneri</th></tr>{r2}</table></div>
<p>Öneri = son 4 salının ortalaması (yuvarlanır) + 3 yedek</p></main></html>'''
cikti = os.path.join(PROJE, "ciktilar", "gun_sonu.html")
os.makedirs(os.path.dirname(cikti), exist_ok=True)
with open(cikti, "w", encoding="utf-8") as f:
    f.write(sayfa)
print("Gun sonu raporu:", cikti); [print(AD[t], "| satilan", oz[t]["net"], "| oneri", on[t][0]) for t in oz]
