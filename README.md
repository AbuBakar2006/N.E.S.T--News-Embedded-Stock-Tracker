# N.E.S.T. — News-Embedded Stock Tracker

**Does financial-news headline sentiment improve next-trading-day stock-direction prediction beyond what
historical prices already tell us?**

N.E.S.T. answers this with a leakage-controlled, reproducible machine-learning pipeline: FNSPID prices and
headlines → FinBERT sentiment → price-only, sentiment-only and combined classifiers → a single held-out test
evaluation plus a walk-forward robustness check.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Colab](https://img.shields.io/badge/Run%20in-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![FinBERT](https://img.shields.io/badge/NLP-FinBERT-FFD21E?logo=huggingface&logoColor=black)
![Data](https://img.shields.io/badge/Data-FNSPID%20(CC%20BY--NC%204.0)-lightgrey)

> **Academic study, not financial advice.** Predictive accuracy on historical data is not evidence that a
> trading strategy would be profitable.

---

## Contents
- [Key finding](#key-finding)
- [Quickstart](#quickstart)
- [Repository structure](#repository-structure)
- [Data](#data)
- [Method](#method)
- [Results](#results)
- [Documentation](#documentation)
- [References](#references)

---

## Key finding
On a held-out test period (**2023-03-21 → 2023-12-15**, 7 stocks, **1,316 stock-days**) and in a
**14-quarter walk-forward** evaluation (**5,754** out-of-sample stock-days per model):

- Adding FinBERT headline sentiment to price features gives **no measurable improvement for any of five model
  types**: test ROC-AUC differences of −0.008 to +0.016 and walk-forward differences of −0.006 to +0.007, with
  every 95 % interval including zero.
- Raw headline words (TF-IDF) do no better than FinBERT sentiment.
- No model is significantly better than chance after a Holm correction across 16 models, and performance
  depends strongly on the market regime.

A null result is a valid finding here. It is consistent with the weak-form efficient-market view that daily
direction is very hard to predict from public information.

---

## Quickstart
The fastest way to see everything is to **open the notebook on GitHub**. All outputs and figures are saved in it.

To re-run it:

1. Open [`notebooks/NEST_Stock_Prediction.ipynb`](notebooks/NEST_Stock_Prediction.ipynb) in
   [Google Colab](https://colab.research.google.com/): *File → Upload notebook*, or *Open notebook → GitHub* and
   paste this repository's URL.
2. *Runtime → Change runtime type →* **T4 GPU** (recommended; CPU also works, but FinBERT then takes about an
   hour).
3. *Runtime → Run all*, then approve the Google Drive prompt from cell 1.1. Caches go to `MyDrive/NEST/cache`,
   so later runs skip the slow steps.

| Stage | First run | Later runs |
|---|---|---|
| Download and stream the news CSVs (≈ 29 GB) | ≈ 20 min | cached |
| Universe screen (stock selection) | ≈ 3 min | cached |
| FinBERT scoring of 44,089 headlines | ≈ 1 min on T4 (≈ 1 h on CPU) | cached |
| Model selection, evaluation, walk-forward | ≈ 20 min | ≈ 20 min |

For a local (non-Colab) setup, troubleshooting and details of what is cached where, see
**[docs/SETUP.md](docs/SETUP.md)**.

---

## Repository structure
```
.
├── notebooks/
│   ├── NEST_Stock_Prediction.ipynb        # main notebook, Steps 1–7, with all outputs
│   └── reference/
│       └── NEST_Stock_Prediction_report_sections.ipynb
│                                           # same pipeline in 13 sections (numbering cited in the report)
├── report/
│   └── NEST_Report.pdf                    # full paper-style report
├── docs/
│   ├── SETUP.md                           # installation, running, caching, troubleshooting
│   ├── NOTEBOOK_GUIDE.md                  # step-by-step map of the notebook
│   └── METHODOLOGY_AND_RESULTS.md         # methodology, results, limitations, future work
├── figures/                               # figures exported from the notebook outputs
├── assets/
│   ├── pipeline_diagram.png / .svg        # pipeline overview diagram
├── tools/
│   └── make_pipeline_diagram.py           # regenerates the pipeline diagram (standard library only)
├── requirements.txt
└── README.md
```

---

## Data
- **FNSPID** (Dong, Fan & Peng, 2024), Hugging Face dataset
  [`Zihan1004/FNSPID`](https://huggingface.co/datasets/Zihan1004/FNSPID), licence **CC BY-NC 4.0**.
  The notebook downloads three files:
  - `Stock_price/full_history.zip` (daily OHLCV, one CSV per ticker, 7,693 files)
  - `Stock_news/All_external.csv` (≈ 5.7 GB)
  - `Stock_news/nasdaq_exteral_data.csv` (≈ 23 GB)
- **Stocks:** AMD, BABA, CVX, GOOG, INTC, T, WMT. These are *every* FNSPID ticker with at least one headline on
  ≥ 90 % of trading days in every year of the window. The rule was fixed before any modelling, so nothing was
  hand-picked.
- **Window:** 2019-01-01 → 2023-12-15 (1,249 trading sessions per stock).

No data is stored in this repository; the notebook downloads it.

---

## Method
![N.E.S.T. pipeline](assets/pipeline_diagram.png)

1. **Load:** stream the news CSVs in 500k-row chunks, keep 4 columns, and cache them as Parquet. Merge and
   de-duplicate the two news sources.
2. **Clean:** detect a **splice in the FNSPID price files at 2020-07-06**, where two download snapshots were
   joined. Returns and features are computed only within each segment, and the label that crosses the splice is
   dropped.
3. **Align:** about 99.9 % of headlines carry only a date, so a headline dated *D* is used from the **first
   session after *D***, which is leakage-safe. Same-day alignment appears only as a sensitivity analysis.
4. **Sentiment:** score 44,089 unique headlines with **FinBERT** (`ProsusAI/finbert`, inference only), then
   aggregate per stock and session: mean probabilities, net tone, dispersion, abnormal news volume and rolling
   tone.
5. **Features and target:** 18 past-only price features and 8 sentiment features. The target is whether the next
   session's adjusted close is above today's.
6. **Split:** chronological 70 / 15 / 15 with the same date boundaries for every stock, and per-stock
   standardisation fitted on train only.

   | Split | Dates |
   |---|---|
   | Train | 2019-01-02 → 2022-06-21 |
   | Validation | 2022-06-22 → 2023-03-20 |
   | Test | 2023-03-21 → 2023-12-15 |
7. **Models:**
   - Baselines: majority class, persistence, contrarian.
   - Experiments **A** price-only, **B** sentiment-only and **C** combined, each with logistic regression,
     histogram gradient boosting, random forest, RBF SVM and MLP.
   - Experiment **D**: TF-IDF headline text with logistic regression.
   - In total that is 16 models, selected on validation only and evaluated **once** on test.
8. **Evaluation:**
   - Date-level paired bootstrap 95 % confidence intervals, with a Holm correction.
   - A 14-quarter walk-forward check.
   - Per-stock results, sensitivity analyses, permutation importance and failure analysis.

---

## Results
Test split (2023-03-21 → 2023-12-15, 1,316 stock-days). Intervals are 95 % date-level bootstrap intervals.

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

*Variant:* `safe` means next-session news alignment. `all` means all tagged headlines are used, and `co` means
only headlines that name the company.

<p align="center">
  <img src="figures/11_graph13_14_test_accuracy_auc.png" width="85%" alt="Test accuracy and ROC-AUC by model"><br>
  <img src="figures/15_walk_forward_quarterly_auc.png" width="85%" alt="Walk-forward quarterly ROC-AUC">
</p>

All 16 exported figures are in [`figures/`](figures/).

---

## Documentation
- 📄 **[Full report (PDF)](report/NEST_Report.pdf):** abstract, related work, data, methodology, results,
  discussion, limitations and references.
- 🧭 **[Notebook guide](docs/NOTEBOOK_GUIDE.md):** what each step and section of the notebook does.
- 🔬 **[Methodology and results](docs/METHODOLOGY_AND_RESULTS.md):** a condensed, report-ready write-up.
- ⚙️ **[Setup](docs/SETUP.md):** environment, running, caching and troubleshooting.

---

## References
- Dong, Z., Fan, X. & Peng, Z. (2024). *FNSPID: A Comprehensive Financial News Dataset in Time Series.*
  arXiv:2402.06698.
- Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063.
- Malo, P. et al. (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *JASIST*.
- Hutto, C. & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis. *ICWSM*.
- Fama, E. (1970). Efficient capital markets: A review of theory and empirical work. *Journal of Finance*.
- Tetlock, P. (2007). Giving content to investor sentiment. *Journal of Finance*.
- López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley.

The full reference list is in the [report](report/NEST_Report.pdf).

---

<sub>The FNSPID data is used under CC BY-NC 4.0 (non-commercial). This project is for academic purposes only.</sub>
