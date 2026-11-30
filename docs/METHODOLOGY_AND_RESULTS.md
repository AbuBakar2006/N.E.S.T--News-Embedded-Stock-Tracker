# N.E.S.T. — Methodology and results summary (report-ready)

All numbers are copied from executed notebook output (`notebooks/NEST_Stock_Prediction.ipynb`; a full end-to-end
re-run in a fresh kernel reproduced every value). Section numbers follow the 13-section reference notebook; see
[NOTEBOOK_GUIDE.md](NOTEBOOK_GUIDE.md) for the mapping to Steps 1–7. Intervals are 95 % date-level bootstrap intervals (2,000 replicates).

---

## Abstract
We test whether sentiment extracted from financial-news headlines improves next-trading-day stock-direction
prediction beyond historical price features. Using FNSPID, we select — by a pre-specified coverage rule applied to
all tickers — seven US-listed stocks (AMD, BABA, CVX, GOOG, INTC, T, WMT) over 2019–2023, score 44,089 unique
headlines with FinBERT, align them to trading sessions with a leakage-safe rule, and compare price-only,
sentiment-only and combined classifiers of five types (logistic regression, gradient boosting, random forest,
RBF SVM, small MLP), plus a TF-IDF model on the raw headline text, under a chronological 70/15/15 split. On the
held-out test period the combined model does not outperform the price-only model for any type (ΔAUC −0.008 to
+0.016, all 95 % intervals including zero); a 14-quarter walk-forward evaluation with four times the sample
confirms the null (ΔAUC −0.006 to +0.007), ruling out gains above ≈ 0.013 AUC for the linear and tree models. Raw
headline words do no better than FinBERT. No model is significantly better than chance after a Holm correction
across 16 models, and performance is strongly regime-dependent. We also
document a splice in the FNSPID price files (two download snapshots joined at 2020-07-06) that corrupts naïvely
computed returns, and show how to handle it.

## 1. Data
- **Source:** FNSPID (Dong, Fan & Peng, 2024), Hugging Face `Zihan1004/FNSPID` (CC BY-NC 4.0).
- **News:** `All_external.csv` (13,057,514 rows) and `nasdaq_exteral_data.csv` (15,549,299 rows), streamed in
  500k-row chunks (0 malformed lines). 63–75 % of rows carry no ticker and are excluded. For the studied tickers,
  every `All_external` record also appears in the Nasdaq file; the sources are merged and exactly de-duplicated.
- **Prices:** one CSV per ticker (7,693 files).
- **Data-quality findings:**
  - ≈ 99.9 % of headlines in the study window are stamped 00:00 UTC (date-level precision; 60 headlines carry a
    time of day).
  - **Price splice at 2020-07-06:** rows from that date are adjusted for later corporate actions, earlier rows are
    not (e.g. AAPL 364.11 → 93.46, TSLA 1,208.66 → 91.44, GOOG 1,464.70 → 74.79, T 30.08 → 23.03), and the
    adjusted-close ratio jumps on the same date for dividend payers. Naïve returns would contain a −95 % GOOG day
    and a −23 % T day.
  - Only 31–45 % of ticker-tagged headlines name the company; 9.3 % are repeated boilerplate titles; 3,464
    day-title pairs are tagged to more than one of the seven stocks; the publisher field is 92 % missing.
  - 42 % of price files end in 2020 although many of those companies kept trading (archive not updated), so
    survivorship cannot be measured from FNSPID itself.

## 2. Stock selection
All tickers were screened (318 passed a necessary-condition pre-filter). The rule: in every calendar year of the
window, ≥ 1 tagged headline on ≥ 90 % of trading days, and complete prices. Qualifying counts by window start
year: 2016: 1, 2017: 4, 2018: 5, **2019: 7**, 2020: 13. The 2019 start balances panel size against length
(≈ 1,245 sessions per stock, spanning pre-COVID, the 2020 crash, 2021 and the 2022 bear market). All seven
qualifying tickers were kept (no hand-picking): AMD, BABA, CVX, GOOG, INTC, T, WMT. Familiar mega-caps such as
AAPL and MSFT were excluded by the data (AAPL has no headlines in 2021; MSFT none before 2022).

## 3. Methodology
**Prediction cut-off and target.** At the close of session *t*, predict $y_t = 1[P_{t+1} > P_t]$ using adjusted
closes and the next trading session (ties = down).

**News alignment.** Safe (primary): a headline dated *D* is assigned to the first session strictly after *D* —
leakage-free whatever the publication time. Same-day (sensitivity only): first session on or after *D*; may contain
after-close news. Weekend/holiday headlines (7–13 %) roll forward. A training-period lead-lag analysis shows
headline counts correlate most with the *same* session's absolute return (mean Spearman 0.18 at lag 0 vs 0.10 at
lag −1 and 0.08 at lag +1; 6/7 stocks), consistent with US publication dates and largely reactive news.

**Sentiment.** FinBERT (`ProsusAI/finbert`, revision `0bc2ac10…`), inference only, on 44,089 unique headlines
(62 s on a T4). Labels: neutral 65.3 %, positive 18.7 %, negative 16.0 %. Same-session FinBERT sentiment is
positively correlated with same-session returns for 6/7 stocks (ρ 0.05–0.26, train), whereas VADER is ≈ 0;
FinBERT–VADER agreement is low (ρ = 0.36). Daily features per stock and session (four variants: safe/same ×
all headlines/company-naming non-repeated headlines): has-news flag, abnormal log headline count (vs trailing 60
sessions), mean net sentiment $p_{pos}-p_{neg}$, dispersion, shares of positive/negative headlines, 5-session
mean, deviation from the 20-session mean. No-news sessions are filled neutrally with the has-news flag.

**Price features (18).** Lagged log-returns $r_t…r_{t-4}$; 5/20-session momentum; RSI(14); close relative to
MA5/MA20/MA50; MA5/MA20; 5/20-session volatility and ratio; intraday range; relative volume and volume change.
All computed within price segments from data available at the close of *t* (verified by a truncation test: 0/35
mismatches when recomputing on data truncated at random dates).

**Splits and preprocessing.** Date-based 70/15/15: train 2019-01-02 → 2022-06-21 (5,768 rows, 51.9 % up),
validation 2022-06-22 → 2023-03-20 (1,309, 49.0 %), test 2023-03-21 → 2023-12-15 (1,316, 52.0 %). Features are
standardised per stock with training-period statistics only.

**Models and selection.** Baselines: majority class, persistence, contrarian. Experiments A (price), B (sentiment),
C (combined) with five model types: logistic regression (4 values of C), histogram gradient boosting (16
configurations), random forest (8; 300 trees), RBF SVM (6) and a small MLP (8; no early stopping, because its
hold-out would be a random split). Experiment D: TF-IDF on each stock-day's aligned headlines (vocabulary fitted on
training rows only) with logistic regression (6). For B/C/D the variant (safe/all vs safe/co) is also chosen.
Selection by validation ROC-AUC over 222 configurations (ties within 0.002 → simpler model). Same-day variants are
excluded from selection. The test split is evaluated once per model.

**Extension note.** Random forest, SVM, MLP and D were added after the original six models (logistic regression and
boosting on A/B/C) had been evaluated, to meet a course requirement of at least five models. Their grids, selection
rule and evaluation were fixed and documented before they were run; re-running the extended pipeline reproduced
the original six selections and test metrics exactly.

**Inference.** Date-level paired bootstrap (all stocks of a resampled date kept together, because daily returns
are cross-correlated: mean pairwise ρ = 0.32).

## 4. Results

### 4.1 Test split
| Model | Variant | Val AUC | Test acc. [95 % CI] | Test bal. acc. | Test ROC-AUC [95 % CI] |
|---|---|---|---|---|---|
| Majority class | – | – | 0.520 [0.485, 0.555] | 0.500 | – |
| Persistence | – | – | 0.501 [0.473, 0.529] | 0.500 | – |
| Contrarian | – | – | 0.499 [0.471, 0.527] | 0.500 | – |
| A price · LogReg | – | 0.489 | 0.516 [0.483, 0.549] | 0.505 | 0.511 [0.476, 0.545] |
| A price · HGB | – | 0.529 | 0.503 [0.476, 0.530] | 0.500 | 0.491 [0.461, 0.521] |
| A price · Random forest | – | 0.507 | 0.518 [0.486, 0.549] | 0.506 | 0.501 [0.472, 0.530] |
| A price · SVM | – | 0.496 | 0.503 [0.473, 0.533] | 0.497 | 0.491 [0.458, 0.522] |
| A price · MLP | – | 0.480 | 0.504 [0.476, 0.533] | 0.497 | 0.497 [0.469, 0.527] |
| B sentiment · LogReg | safe/all | 0.512 | 0.520 [0.485, 0.555] | 0.500 | 0.523 [0.493, 0.553] |
| B sentiment · HGB | safe/all | 0.511 | 0.533 [0.504, 0.563] | 0.520 | 0.527 [0.498, 0.556] |
| B sentiment · Random forest | safe/co | 0.523 | 0.516 [0.485, 0.546] | 0.501 | 0.501 [0.472, 0.531] |
| B sentiment · SVM | safe/all | 0.536 | 0.518 [0.483, 0.554] | 0.498 | 0.524 [0.493, 0.553] |
| B sentiment · MLP | safe/all | 0.508 | 0.516 [0.486, 0.545] | 0.503 | 0.491 [0.459, 0.523] |
| C combined · LogReg | safe/co | 0.498 | 0.516 [0.487, 0.546] | 0.506 | 0.512 [0.479, 0.544] |
| C combined · HGB | safe/all | 0.530 | 0.501 [0.474, 0.528] | 0.498 | 0.485 [0.454, 0.515] |
| C combined · Random forest | safe/all | 0.505 | 0.515 [0.482, 0.547] | 0.503 | 0.495 [0.466, 0.525] |
| C combined · SVM | safe/all | 0.497 | 0.521 [0.486, 0.557] | 0.501 | 0.506 [0.474, 0.538] |
| C combined · MLP | safe/all | 0.522 | 0.492 [0.465, 0.520] | 0.487 | 0.489 [0.458, 0.520] |
| D text · TF-IDF + LogReg | safe/all | 0.498 | 0.520 [0.485, 0.555] | 0.500 | 0.479 [0.448, 0.509] |

Paired C − A test-AUC differences: LogReg +0.0011 [−0.0133, +0.0158], HGB −0.0061 [−0.0262, +0.0132], random
forest −0.0051 [−0.0203, +0.0109], SVM +0.0160 [−0.0248, +0.0553], MLP −0.0083 [−0.0421, +0.0253]; all p ≥ 0.45,
Holm-adjusted p = 1.0. Balanced-accuracy differences are also centred on zero. B − A AUC is not significant for any
type (smallest p = 0.073, HGB +0.0354). AUC > 0.5 after Holm correction across 16 models: none (smallest adjusted
p = 0.54, sentiment-only HGB; nominal one-sided p = 0.034). Text model: D − B (LogReg) −0.0444 [−0.0859, −0.0042],
p = 0.025, with heavy overfitting (train AUC 0.72, validation 0.50). Several models predict *up* for 74–100 % of rows.

### 4.2 Per stock (test; ≈ 188 days each, AUC SE ≈ 0.04)
C − A AUC per stock ranges from −0.095 to +0.152 across the five types, with mixed signs and larger swings for the
flexible SVM and MLP; no stock improves under all five model types.

### 4.3 Sensitivity to alignment and headline set (frozen configurations)
No variant has a test AUC significantly above 0.5. Across the 11 B/C/D models, same-day minus safe test AUC is never
significant (all p ≥ 0.078). Same-day variants often had the highest *validation* AUCs (e.g. 0.540 for
sentiment-only HGB, 0.536 for sentiment-only MLP) but did not hold up on test (0.513, 0.483) — evidence that
admitting possibly leaky variants into selection would have produced optimistic choices.

### 4.4 Walk-forward (14 quarters, 2020-Q3 → 2023-Q4, expanding window, 5,754 rows per model, 224 refits)
Pooled AUC lies between 0.488 and 0.515 for all 16 models (CIs ≈ ±0.016). C − A: LogReg −0.0043 [−0.0099, +0.0012],
HGB +0.0026 [−0.0076, +0.0128], random forest −0.0061 [−0.0131, +0.0010], SVM +0.0072 [−0.0114, +0.0269], MLP +0.0062
[−0.0110, +0.0243]; Holm-adjusted p ≥ 0.49. The test-split TF-IDF deficit does not replicate (D − B +0.0041
[−0.0097, +0.0167]). The most persistent weak signal is the sentiment-only SVM (test 0.524; walk-forward 0.515
[0.500, 0.530], one-sided p = 0.02, Holm-adjusted p = 0.33). Quarterly AUCs range from ≈ 0.42 to ≈ 0.59; price
models are above 0.5 in 2020-Q3 – 2021-Q1 and below 0.5 in 2021-Q3 – 2022-Q2. C beats A in 4–9 of 14 quarters
depending on the model type.

### 4.5 Interpretation
Permutation importances of the five combined models on test are ≤ 0.018 AUC and mostly within noise; the sentiment
block's total importance is between −0.006 and +0.011 across model types. The return autocorrelation structure
flipped between regimes (contrarian 47.7 % vs persistence 52.3 % on validation, after negative lag-1
autocorrelation in training), explaining why price models tuned on 2019–2022 lose their edge. Days with
company-naming headlines are not predicted better than days without.

## 5. Answers to the research questions
- **Primary:** no measurable improvement from adding sentiment, for any of five model types; for the linear and
  tree models, gains above ≈ 0.013 AUC are ruled out.
- **Q1:** sentiment alone shows at most a trace of signal (best test AUC 0.527; sentiment-only SVM 0.524 on test and
  0.515 in walk-forward), not robust to multiple-testing correction. Raw headline words do no better than FinBERT.
- **Q2:** no feature is robustly important out of sample.
- **Q3:** per-stock effects are small, mixed in sign and within per-stock noise.
- **Q4:** performance is regime-dependent; models tuned in one regime lose their edge in the next.

## 6. Limitations
Near-random next-day direction; noisy and imprecisely tagged headlines (titles only); date-only timestamps (the
safe rule discards same-day pre-open news); FNSPID price splice and un-updated price files; selection on news
coverage favours large, continuously listed, heavily covered firms (selection/survivorship bias); distribution
shift in news volume and in return dynamics; limited compute (free T4, small grids); one market, period, horizon
and seven stocks; the random forest, SVM, MLP and TF-IDF models are a documented post-hoc extension added after
the original six models were evaluated on test.

## 7. Future work
Intraday-timestamped news tested against open-to-close returns; scoring article bodies/summaries; entity-linked
relevance filtering; longer horizons and market-/sector-adjusted (abnormal) returns; a broader cross-section of
less-covered stocks.

## 8. Reproducibility
Seed 42; scikit-learn 1.6.1, pandas 2.2.3, scipy 1.16.3, VADER 3.3.2; FinBERT revision
`0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`; Colab T4. Original analysis: numpy 2.1.3, torch 2.11.0+cu130,
transformers 5.20.1, Python 3.13.15. Extension (Nov 2026): numpy 2.4.6, torch 2.14.1+cu130, transformers 5.22.1,
Python 3.13.16 — the original six models reproduced exactly on this image. Full configuration in
`MyDrive/NEST/reproducibility.json`; result tables `results_table.csv`, `results_differences.csv`,
`results_auc_vs_chance.csv`, `results_sensitivity.csv`, `results_walkforward.csv`,
`results_walkforward_differences.csv`; figures in `MyDrive/NEST/figures/`.
