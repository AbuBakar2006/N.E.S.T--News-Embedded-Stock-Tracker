"""Generate the N.E.S.T. pipeline diagram (extended: 5 model types + TF-IDF text model) as a standalone SVG.

Usage: python tools/make_pipeline_diagram.py assets/pipeline_diagram.svg
"""
import sys
from xml.sax.saxutils import escape

OUT = sys.argv[1]
W, H = 1240, 1330
INK, QUIET, EDGE = "#1f2328", "#57606a", "#8c959f"
ACCENT, ACCENT_FILL, BAND = "#2f6fdb", "#eaf1fd", "#f6f8fa"
NEW = "#1a7f37"                      # marks what was added for the 5-model requirement
FONT = "Segoe UI, Helvetica, Arial, sans-serif"

parts = []


def text(x, y, s, size=13, weight=400, fill=INK, anchor="middle"):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
                 f'text-anchor="{anchor}">{escape(s)}</text>')


def rect(x, y, w, h, fill="#ffffff", stroke=EDGE, sw=1.25, rx=8, dashed=False):
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}"{dash}/>')


def box(x, y, w, h, name, lines=(), accent=False, new=False):
    stroke = ACCENT if accent else NEW if new else EDGE
    rect(x, y, w, h, ACCENT_FILL if accent else "#ffffff", stroke, 2 if accent else 1.5 if new else 1.25, dashed=new)
    total = 20 + 18 * len(lines)
    base = y + (h - total) / 2 + 15
    text(x + w / 2, base, name, 15, 600)
    for i, line in enumerate(lines):
        text(x + w / 2, base + 20 + 18 * i, line, 13, 400, INK if accent else QUIET)


def arrow(d, dashed=False, head=True, color=EDGE):
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    end = f' marker-end="url(#{"arrow-new" if color == NEW else "arrow"})"' if head else ""
    parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.5"{dash}{end}/>')


# ---- title and legend -------------------------------------------------------------------------------
text(40, 42, "N.E.S.T. pipeline, extended: 5 model types and a TF-IDF text model", 22, 600, anchor="start")
text(40, 68, "Does FinBERT headline sentiment improve next-trading-day direction prediction over price-only features?",
     14, 400, QUIET, anchor="start")
rect(40, 84, 26, 16, "#ffffff", NEW, 1.5, 4, dashed=True)
text(74, 97, "added for the course’s 5-model requirement", 13, 400, NEW, anchor="start")
rect(560, 84, 26, 16, ACCENT_FILL, ACCENT, 2, 4)
text(594, 97, "test data, used once", 13, 400, QUIET, anchor="start")

# ---- 1. data paths ---------------------------------------------------------------------------------
cols = [40, 270, 500, 730, 960]
bw, bh = 190, 84
yp, yn, yt = 150, 290, 420                 # price lane / news lane / text lane box tops
text(40, yp - 12, "PRICE PATH", 12, 600, QUIET, anchor="start")
text(40, yn - 12, "NEWS PATH", 12, 600, QUIET, anchor="start")
text(cols[3], yt - 12, "TEXT PATH", 12, 600, NEW, anchor="start")

box(cols[0], yp, bw, bh, "Price files", ["7,693 daily series", "0.59 GB, FNSPID"])
box(cols[0], yn, bw, bh, "News files", ["28.6M rows, 29 GB", "2 CSVs, streamed"])
box(cols[1], yp, bw, yn + bh - yp, "Stock selection",
    ["318 tickers screened", "news on ≥ 90% of trading", "days in every year", "2019–2023", "",
     "→ 7 stocks: AMD, BABA,", "CVX, GOOG, INTC, T, WMT"])
box(cols[2], yp, bw, bh, "Splice handling", ["2 segments per stock", "(break at 2020-07-06)"])
box(cols[3], yp, bw, bh, "Price features", ["18, past-only windows", "+ next-day target"])
box(cols[2], yn, bw, bh, "Filter & align news", ["51,211 headlines", "safe + same-day rules"])
box(cols[3], yn, bw, bh, "FinBERT sentiment", ["44,089 unique headlines", "T4 GPU, 62 seconds"])
box(cols[4], yn, bw, bh, "Sentiment features", ["8 per stock-day", "× 4 variants"])
box(cols[3], yt, bw, bh, "TF-IDF text features", ["headline words per", "stock-day, fit on train"], new=True)

mp, mn, mt = yp + bh / 2, yn + bh / 2, yt + bh / 2
arrow(f"M{cols[0] + bw} {mp}H{cols[1]}")
arrow(f"M{cols[0] + bw} {mn}H{cols[1]}")
arrow(f"M{cols[1] + bw} {mp}H{cols[2]}")
arrow(f"M{cols[1] + bw} {mn}H{cols[2]}")
arrow(f"M{cols[2] + bw} {mp}H{cols[3]}")
arrow(f"M{cols[2] + bw} {mn}H{cols[3]}")
arrow(f"M{cols[3] + bw} {mn}H{cols[4]}")
arrow(f"M{cols[2] + bw / 2} {yn + bh}V{mt}H{cols[3]}", color=NEW)       # aligned headlines -> TF-IDF

# ---- 2. modelling dataset band ---------------------------------------------------------------------
band_y, band_h = 556, 64
arrow(f"M{cols[3] + bw} {mp}H1185V{band_y}")
arrow(f"M{cols[4] + bw / 2} {yn + bh}V{band_y}")
arrow(f"M{cols[3] + bw / 2} {yt + bh}V{band_y}", color=NEW)
rect(40, band_y, 1160, band_h, BAND)
text(620, band_y + 27, "Modelling dataset: 8,393 stock-days × 26 features (+ TF-IDF text)", 16, 600)
text(620, band_y + 48, "target y = 1 if the next session’s adjusted close is higher  ·  checked by a "
     "truncation test for look-ahead (0 / 35 mismatches)", 13, 400, QUIET)

# ---- 3. chronological split ------------------------------------------------------------------------
sy, sh = 688, 70
arrow(f"M620 {band_y + band_h}V{sy - 22}")
text(40, sy - 10, "CHRONOLOGICAL SPLIT BY DATE (same boundaries for all 7 stocks)", 12, 600, QUIET, anchor="start")
x_tr, x_va, x_te, x_end = 40, 852, 1026, 1200
rect(x_tr, sy, x_va - x_tr, sh, "#ffffff", EDGE, 1.25, 6)
rect(x_va, sy, x_te - x_va, sh, "#ffffff", EDGE, 1.25, 6)
rect(x_te, sy, x_end - x_te, sh, ACCENT_FILL, ACCENT, 2, 6)
text((x_tr + x_va) / 2, sy + 30, "Train 70%  ·  2019-01-02 → 2022-06-21", 15, 600)
text((x_tr + x_va) / 2, sy + 51, "5,768 rows  ·  fit models, scaling and TF-IDF vocabulary here only", 13, 400, QUIET)
text((x_va + x_te) / 2, sy + 30, "Validation 15%", 15, 600)
text((x_va + x_te) / 2, sy + 51, "1,309 rows, to 2023-03", 13, 400, QUIET)
text((x_te + x_end) / 2, sy + 30, "Test 15%", 15, 600)
text((x_te + x_end) / 2, sy + 51, "1,316 rows, to 2023-12", 13, 400, INK)

# ---- 4. models -------------------------------------------------------------------------------------
my, mh = 806, 330
box(40, my, 180, mh, "Baselines", ["no training", "", "Majority class", "Persistence", "Contrarian"])
gx, gw = 250, 760
rect(gx, my, gw, mh, "#ffffff", EDGE, 1.25)
text(gx + gw / 2, my + 26, "16 models = 5 model types × 3 feature sets + 1 text model", 15, 600)
cx0, cw, cgap = gx + 172, 136, 10
heads = [("A  price only", "18 features"), ("B  sentiment only", "8 features"), ("C  combined", "26 features"),
         ("D  headline text", "TF-IDF words")]
for i, (h1, h2) in enumerate(heads):
    cx = cx0 + i * (cw + cgap) + cw / 2
    text(cx, my + 58, h1, 13, 600, NEW if i == 3 else INK)
    text(cx, my + 75, h2, 12, 400, NEW if i == 3 else QUIET)
rows = [("Logistic regression", "LogReg", False), ("Gradient boosting", "HGB", False),
        ("Random forest", "RF", True), ("SVM (RBF kernel)", "SVM", True), ("Neural net (MLP)", "MLP", True)]
for r, (label, short, is_new) in enumerate(rows):
    ry = my + 90 + r * 46
    text(gx + 16, ry + 23, label, 13, 600, NEW if is_new else INK, anchor="start")
    for i in range(3):
        cx = cx0 + i * (cw + cgap)
        rect(cx, ry, cw, 36, "#ffffff", NEW if is_new else EDGE, 1.5 if is_new else 1.25, 6, dashed=is_new)
        text(cx + cw / 2, ry + 23, f"{'ABC'[i]} · {short}", 13)
    if r == 0:                                                 # the text model: TF-IDF + logistic regression
        cx = cx0 + 3 * (cw + cgap)
        rect(cx, ry, cw, 36, "#ffffff", NEW, 1.5, 6, dashed=True)
        text(cx + cw / 2, ry + 23, "D · LogReg", 13)
box(1040, my, 160, mh, "Model selection", ["on validation only", "", "222 fits:", "small grid per", "model type",
                                           "+ variant", "", "→ 16 frozen", "configurations"])
arrow(f"M{gx + 100} {sy + sh}V{my}")                       # train -> models
text(gx + 110, sy + sh + 30, "fit", 12, 400, QUIET, anchor="start")
arrow(f"M{(x_va + x_te) / 2} {sy + sh}V{my - 24}H1120V{my}")   # validation -> selection
text(1128, my - 30, "score", 12, 400, QUIET, anchor="start")
arrow(f"M{gx + gw} {my + mh / 2}H1040")                    # models -> selection

# ---- 5. evaluation ---------------------------------------------------------------------------------
ey, eh = 1210, 92
bus = 1176
box(250, ey, 300, eh, "Test evaluation, run once", ["16 models + 3 baselines", "paired bootstrap CIs, Holm"],
    accent=True)
box(590, ey, 270, eh, "Walk-forward check", ["14 quarters, 224 refits", "after the test, never for selection"])
box(900, ey, 300, eh, "Result: no measurable gain", ["ΔAUC combined − price, 5 model types",
                                                     "test −0.008 to +0.016",
                                                     "walk-forward −0.006 to +0.007"])
arrow(f"M1120 {my + mh}V{bus}H400V{ey}")                   # frozen configs -> test
arrow(f"M{x_end} {sy + sh / 2}H1222V{bus}H1120", head=False)  # test data joins the bus
text(1212, bus - 8, "test rows", 12, 400, QUIET, anchor="end")
arrow(f"M130 {my + mh}V{ey + eh / 2}H250")                 # baselines -> test
arrow(f"M550 {ey + eh / 2}H590", dashed=True)
arrow(f"M860 {ey + eh / 2}H900")

markers = "".join(
    f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
    f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{col}"/></marker>'
    for mid, col in (("arrow", EDGE), ("arrow-new", NEW)))
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
       f'font-family="{FONT}"><defs>{markers}</defs>'
       f'<rect width="{W}" height="{H}" fill="#ffffff"/>' + "".join(parts) + "</svg>")
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write(svg)
print("wrote", OUT)
