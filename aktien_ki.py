# Aktien-KI für GitHub Actions
import os, html, time
import numpy as np, pandas as pd, torch, torch.nn as nn, yfinance as yf

KERN = ("AAPL MSFT NVDA AMZN GOOGL META TSLA AMD NFLX JPM KO PEP JNJ XOM WMT "
        "NESN.SW NOVN.SW RO.SW UBSG.SW ABBN.SW").split()
MEHR = ("AVGO ORCL CRM ADBE INTC CSCO QCOM TXN IBM AMAT MU V MA BAC WFC GS MS AXP BLK C "
        "UNH LLY PFE MRK ABT TMO DHR BMY AMGN GILD PG COST HD LOW MCD SBUX NKE DIS CMCSA T "
        "VZ TMUS CVX COP SLB CAT DE BA HON GE UPS UNP LMT RTX MMM NEE DUK SO LIN SHW NEM "
        "FCX AMT PLD F GM BKNG CFR.SW ZURN.SW SREN.SW SIKA.SW GIVN.SW LONN.SW HOLN.SW "
        "SCMN.SW GEBN.SW SLHN.SW PGHN.SW").split()
KOSTEN = 0.002
BRANCHEN = [
 "AAPL MSFT NVDA AMD AVGO ORCL CRM ADBE INTC CSCO QCOM TXN IBM AMAT MU",
 "GOOGL META NFLX DIS CMCSA T VZ TMUS SCMN.SW",
 "AMZN TSLA WMT KO PEP PG COST HD LOW MCD SBUX NKE F GM BKNG NESN.SW CFR.SW",
 "JPM V MA BAC WFC GS MS AXP BLK C UBSG.SW ZURN.SW SREN.SW SLHN.SW PGHN.SW",
 "JNJ UNH LLY PFE MRK ABT TMO DHR BMY AMGN GILD NOVN.SW RO.SW LONN.SW",
 "CAT DE BA HON GE UPS UNP LMT RTX MMM ABBN.SW SIKA.SW GEBN.SW HOLN.SW",
 "XOM CVX COP SLB LIN SHW NEM FCX GIVN.SW",
 "NEE DUK SO AMT PLD"]
SEKTOR = {t: i for i, z in enumerate(BRANCHEN) for t in z.split()}

# ---------- Daten ----------
heute_dat = pd.Timestamp.today().normalize()
def lade(liste):
    d = yf.download(liste, period="10y", auto_adjust=True, group_by="ticker", progress=False)
    return d[d.index < heute_dat]          # unfertigen Tag weglassen
roh = lade(KERN + MEHR)
markt_roh = lade(["^GSPC", "^SSMI", "^VIX", "^TNX", "CHF=X"])

m = {}
for name, t in [("sp", "^GSPC"), ("smi", "^SSMI"), ("vix", "^VIX"), ("zins", "^TNX"), ("chf", "CHF=X")]:
    c = markt_roh[t]["Close"].dropna()
    if name in ("vix", "zins"):
        m[name], m[name + "5"] = c, c.diff(5)
    else:
        m[name + "5"], m[name + "20"] = c.pct_change(5), c.pct_change(20)
markt = pd.DataFrame(m).sort_index().ffill()
M_SPALTEN = list(markt.columns)

print("Lade Quartalszahlen (dauert ein paar Minuten) ...")
def quartale(t):
    try:
        e = yf.Ticker(t).get_earnings_dates(limit=40)
        s = e["Surprise(%)"].dropna()
        s.index = s.index.tz_localize(None).normalize()
        time.sleep(0.3)
        return s[~s.index.duplicated()].sort_index()
    except Exception:
        return None

basis_teile, gefunden = [], 0
for t in KERN + MEHR:
    try:
        d = roh[t].dropna()
    except KeyError:
        continue
    if len(d) < 300:
        print("Zu wenig Daten:", t); continue
    c, v = d["Close"], d["Volume"]
    r, diff = c.pct_change(), c.diff()
    auf = diff.clip(lower=0).rolling(14).mean()
    ab = (-diff.clip(upper=0)).rolling(14).mean()
    f = pd.DataFrame({
        "r1": r, "r5": c.pct_change(5), "r20": c.pct_change(20), "r60": c.pct_change(60),
        "ma20": c / c.rolling(20).mean() - 1, "ma100": c / c.rolling(100).mean() - 1,
        "vola": r.rolling(20).std(), "rsi": auf / (auf + ab),
        "vol": np.log1p(v) - np.log1p(v).rolling(20).mean()})
    f["z5"], f["z20"] = c.shift(-5) / c - 1, c.shift(-20) / c - 1
    f["aktie"] = t
    f.index.name = "datum"
    f = f.reset_index()
    # Marktumfeld: Schweizer Börse schliesst vor der US-Börse, darum dort Vortag
    mk = markt.shift(1) if t.endswith(".SW") else markt
    f = f.join(mk.reindex(f.datum, method="ffill").reset_index(drop=True))
    # Quartalszahlen: erst ab dem Tag NACH der Veröffentlichung bekannt
    s = quartale(t)
    f["ueberraschung"], f["seit_zahlen"] = 0.0, 1.0
    if s is not None and len(s):
        gefunden += 1
        pos = s.index.values.searchsorted(f.datum.values, side="left") - 1
        ok = pos >= 0
        f.loc[ok, "ueberraschung"] = s.clip(-100, 100).values[pos[ok]] / 100
        alter = (f.datum.values[ok] - s.index.values[pos[ok]]) / np.timedelta64(1, "D")
        f.loc[ok, "seit_zahlen"] = np.minimum(alter, 120) / 120
    basis_teile.append(f)
print("Quartalszahlen gefunden für", gefunden, "Aktien")

if len(basis_teile) < 60:
    raise SystemExit("Zu wenig Aktien geladen. Abbruch, alte Seite bleibt.")
BASIS = "r1 r5 r20 r60 ma20 ma100 vola rsi vol".split()
Q_SPALTEN = ["ueberraschung", "seit_zahlen"]
df = pd.concat(basis_teile, ignore_index=True).replace([np.inf, -np.inf], np.nan)
# Branchenvergleich: Wert minus Branchenmitte am selben Tag (Schweiz und USA getrennt)
gruppe = [df.datum, df.aktie.map(SEKTOR), df.aktie.str.endswith(".SW")]
BRANCHE = []
for sp in ["r5", "r20", "r60", "vola"]:
    df[sp + "_b"] = df[sp] - df.groupby(gruppe)[sp].transform("median")
    BRANCHE.append(sp + "_b")
df = df.dropna(subset=BASIS + M_SPALTEN + BRANCHE)

ABSOLUT = False   # True = Ziel ist "Kurs steigt"

def vorbereiten(h):
    mitte = df[df.aktie.isin(KERN)].groupby("datum")[f"z{h}"].median().dropna()
    d = df.assign(zukunft=df[f"z{h}"])
    d["ziel"] = (d.zukunft > (0 if ABSOLUT else d.datum.map(mitte))).astype(float)
    return d, d[d.zukunft.notna() & d.datum.isin(mitte.index)], mitte

# ---------- Netz ----------
def trainiere(h, aktien, spalten):
    bekannt = vorbereiten(h)[1]
    tage = np.sort(bekannt.datum.unique())
    a, b = int(len(tage) * 0.70), int(len(tage) * 0.85)
    d = bekannt[bekannt.aktie.isin(aktien)]
    train = d[d.datum < tage[a - h]]
    val = d[(d.datum >= tage[a]) & (d.datum < tage[b - h]) & d.aktie.isin(KERN)]
    mittel, streu = train[spalten].mean(), train[spalten].std() + 1e-9
    def X(x):
        return torch.tensor(((x[spalten] - mittel) / streu).clip(-5, 5).values, dtype=torch.float32)
    def y(x):
        return torch.tensor(x.ziel.values, dtype=torch.float32).unsqueeze(1)
    Xt, yt, Xv, yv = X(train), y(train), X(val), y(val)
    netze, verlust = [], nn.BCEWithLogitsLoss()
    for seed in range(3):
        torch.manual_seed(seed)
        netz = nn.Sequential(nn.Linear(len(spalten), 32), nn.ReLU(), nn.Dropout(0.3),
                             nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(netz.parameters(), lr=1e-3, weight_decay=1e-2)
        bester, stand, geduld = 9e9, None, 0
        for epoche in range(40):
            netz.train()
            for i in torch.randperm(len(Xt)).split(512):
                opt.zero_grad(); verlust(netz(Xt[i]), yt[i]).backward(); opt.step()
            netz.eval()
            with torch.no_grad():
                l = verlust(netz(Xv), yv).item()
            if l < bester:
                bester, geduld = l, 0
                stand = {k: w.clone() for k, w in netz.state_dict().items()}
            else:
                geduld += 1
                if geduld == 6: break
        netz.load_state_dict(stand); netze.append(netz.eval())
    def punkte(x):
        with torch.no_grad():
            return np.mean([torch.sigmoid(n(X(x))).numpy().ravel() for n in netze], axis=0)
    treffer = ((punkte(val) > 0.5) == val.ziel.values).mean()
    return punkte, treffer, tage[b]

# ---------- Jeden Vorschlag einzeln testen ----------
h, aktien, spalten = 5, KERN, BASIS
punkte, beste, start = trainiere(h, aktien, spalten)
protokoll = [("Basis", beste, "Start")]
for name, nh, na, ns in [("Mehr Aktien", None, KERN + MEHR, []),
                         ("Marktumfeld", None, None, M_SPALTEN),
                         ("Quartalszahlen", None, None, Q_SPALTEN),
                         ("Branchenvergleich", None, None, BRANCHE),
                         ("20 statt 5 Tage", 20, None, [])]:
    kh, ka, ks = nh or h, na or aktien, spalten + ns
    p, q, st = trainiere(kh, ka, ks)
    behalten = q > beste + 0.003
    protokoll.append((name, q, "behalten" if behalten else "verworfen"))
    if behalten:
        h, aktien, spalten, punkte, beste, start = kh, ka, ks, p, q, st
for z in protokoll:
    print(f"{z[0]:18s} {z[1]:.1%}  {z[2]}")
df, _, mitte = vorbereiten(h)

# ---------- Abschlusstest (nicht zur Auswahl benutzt) ----------
test = df[(df.datum >= start) & df.zukunft.notna() & df.aktie.isin(KERN)].copy()
test["p"] = punkte(test)
quote = ((test.p > 0.5) == test.ziel).mean()
ki, alle = 1.0, 1.0
for tag in np.sort(test.datum.unique())[::h]:
    g = test[test.datum == tag]
    if len(g) >= 10:
        ki *= 1 + g.nlargest(3, "p").zukunft.mean() - KOSTEN
        alle *= 1 + g.zukunft.mean()

rang = df[df.aktie.isin(aktien)].sort_values("datum").groupby("aktie").tail(1).copy()
rang["punkte"] = punkte(rang)
rang = rang.sort_values("punkte", ascending=False).head(10)

# ---------- Zweites Netz: steigt oder sinkt der Kurs? ----------
ABSOLUT = True
punkte_auf, _, start_auf = trainiere(h, aktien, spalten)
t2 = df[(df.datum >= start_auf) & df.zukunft.notna() & df.aktie.isin(KERN)]
quote_auf = ((punkte_auf(t2) > 0.5) == (t2.zukunft > 0)).mean()
immer_auf = (t2.zukunft > 0).mean()
ABSOLUT = False
rang["steigt"] = punkte_auf(rang)
brauchbar = quote_auf > immer_auf + 0.01

def richtung(p):
    return "📈 eher steigend" if p > 0.5 else "📉 eher sinkend"

def firma(t):
    try:
        return yf.Ticker(t).info.get("shortName") or t
    except Exception:
        return t

# ---------- Tipp-Tagebuch in Google Drive ----------
pfad = "data/tagebuch.csv"
os.makedirs("data", exist_ok=True)
os.makedirs("public", exist_ok=True)
neu = pd.DataFrame({"datum": rang.datum.dt.strftime("%Y-%m-%d"), "aktie": rang.aktie,
                    "tage": h, "punkte": rang.punkte.round(3)}).head(3)
buch = pd.concat([pd.read_csv(pfad), neu]) if os.path.exists(pfad) else neu
buch = buch.drop_duplicates(["datum", "aktie", "tage"])
buch.to_csv(pfad, index=False)

def ergebnis(z):
    tag, sp = pd.Timestamp(z.datum), f"z{int(z.tage)}"
    x = df[(df.datum == tag) & (df.aktie == z.aktie)]
    vergleich = df[(df.datum == tag) & df.aktie.isin(KERN)][sp].median()
    if x.empty or pd.isna(x[sp].iloc[0]) or pd.isna(vergleich):
        return "offen"
    w = x[sp].iloc[0]
    return f"{'✅' if w > vergleich else '❌'} {w:+.1%}"

# ---------- HTML-Seite ----------
e = html.escape
def block(inhalt):
    return f'<div style="border-bottom:1px solid #ddd;padding:10px 0">{inhalt}</div>'
tipps = "".join(block(
    f"<b>{i}. {e(firma(z.aktie))}</b> <small>{e(z.aktie)}</small> "
    f"<b style='float:right'>{z.punkte:.1%}</b><br><small>{richtung(z.steigt)} · Steigt: {z.steigt:.0%}</small>")
    for i, z in enumerate(rang.itertuples(), 1))
tests = "".join(block(f"{e(n)}: {q:.1%} <i>{s}</i>") for n, q, s in protokoll)
tagebuch = "".join(block(f"{z.datum} · {e(z.aktie)} · {ergebnis(z)}")
                   for z in buch.tail(15).iloc[::-1].itertuples())
seite = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"></head>
<body style="margin:0;background:#fff;color:#111;font-family:sans-serif">
<div style="max-width:440px;margin:auto;padding:14px;background:#fff;color:#111">
<h2>Aktien-KI</h2><p>Stand {rang.datum.max().date()} · Horizont {h} Handelstage<br>
Abschlusstest: Treffer <b>{quote:.1%}</b> · KI Top 3 <b>{ki-1:+.1%}</b> · Alle halten <b>{alle-1:+.1%}</b></p>
<h3>Steigt oder sinkt?</h3><p>Richtung im Test richtig: <b>{quote_auf:.1%}</b><br>
Vergleich «immer steigend»: <b>{immer_auf:.1%}</b><br>
<b>{"Im Test etwas besser als der Vergleich." if brauchbar else "⚠️ Nicht klar besser als der Vergleich: nicht darauf verlassen."}</b></p>
<h3>Top 10</h3>{tipps}<h3>Was hat geholfen?</h3>{tests}<h3>Tipp-Tagebuch</h3>{tagebuch}
<p><small>Werte schätzen, ob eine Aktie im angegebenen Horizont besser läuft als die Mitte der 20 Kernaktien. Keine Finanzberatung.</small></p></div></body></html>"""
with open("public/index.html", "w", encoding="utf-8") as datei:
    datei.write(seite)
