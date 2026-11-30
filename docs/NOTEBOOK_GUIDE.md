# Notebook guide

The main notebook, [`notebooks/NEST_Stock_Prediction.ipynb`](../notebooks/NEST_Stock_Prediction.ipynb), is
organised into **7 steps**. Each code cell has a markdown cell above it that explains the step.

The report cites section numbers from the 13-section version of the same pipeline,
[`notebooks/reference/NEST_Stock_Prediction_report_sections.ipynb`](../notebooks/reference/NEST_Stock_Prediction_report_sections.ipynb).
The **Report §** column below maps each step to those numbers. Both notebooks run the same code and produce the
same results.

---

## Step 1: Data loading and understanding
| § | What it does | Report § |
|---|---|---|
| 1.1 | Imports, random seeds, Google Drive mount and the single `CONFIG` dictionary | 2.1 |
| 1.2 | Runtime inspection (RAM, disk, GPU) and library versions | 2.2 |
| 1.3 | Download the FNSPID price archive (7,693 per-ticker CSVs) and index it | 3.1 |
| 1.4 | Price data-quality summary for candidate tickers (gaps, duplicates, last date) | 3.2 |
| 1.5 | Stream the two large news CSVs (≈ 29 GB) in 500k-row chunks and cache them as Parquet | 3.3 |
| 1.6 | Wait for the news scan (≈ 28.6 M rows, 0 malformed lines) | 3.4 |
| 1.7 – 1.8 | News coverage per ticker in each source; date-only timestamps; untagged rows | 3.5 – 3.6 |
| 1.9 | **Universe screen:** news coverage on ≥ 90 % of trading days in every year, applied to every ticker | 3.7 |
| 1.10 | Source overlap, de-duplication and headline relevance (does the headline name the company?) | 3.8 |
| 1.11 | Freeze the 7 selected stocks and cache the study-window news | 3.9 – 3.10 |

## Step 2: Exploratory data analysis
| § | What it does | Report § |
|---|---|---|
| 2.1 | Figure helper that displays each figure inline and saves a high-resolution PNG | 2.3 |
| 2.2 | Raw vs adjusted close, showing anomalies concentrated on 2020-07-06 | 4.1 |
| 2.3 | **Splice detection:** price files stitched from two snapshots at 2020-07-06 | 4.2 |
| 2.4 | Segment-aware daily returns, class balance (≈ 51 % up days) and outliers | 4.3 |
| 2.5 | Price figures: growth of $1, rolling volatility, return distribution and volume | 4.4 |
| 2.6 | News EDA: weekend dating, volume, publishers (92 % missing), duplicates and cross-tagging | 4.5 |
| 2.7 | News figures: monthly volume, company-naming share, weekday profile | 4.6 |
| 2.8 | Summary table: each finding and what the pipeline does about it | 4.7 |

## Step 3: Preprocessing, sentiment and features
| § | What it does | Report § |
|---|---|---|
| 3.1 | Trading calendar, chronological 70/15/15 split and **leakage-safe news alignment** (headline → next session) | 5.1 – 5.2 |
| 3.2 | News-calendar check and lead-lag between news volume and absolute returns (train only) | 5.3 |
| 3.3 | Coverage gaps per split and survivorship check | 5.4 |
| 3.4 – 3.5 | Cache the aligned headline table, then a preprocessing summary | 5.5 – 5.6 |
| 3.6 | Load **FinBERT** (`ProsusAI/finbert`) and check its labels on unambiguous sentences | 6.1 |
| 3.7 | FinBERT inference on the 44,089 unique headlines (checkpointed and resumable) | 6.2 |
| 3.8 | Sanity checks and comparison with VADER (train only) | 6.3 |
| 3.9 – 3.10 | Aggregate sentiment per (stock, session) for 2 alignments × 2 headline sets | 6.4 – 6.5 |
| 3.11 | 18 past-only price features and the target, plus a **truncation leakage test** (0 mismatches) | 7.1 |
| 3.12 | 8 sentiment features per variant, using past-only rolling windows | 7.2 |
| 3.13 – 3.14 | Assemble the modelling datasets for experiments A/B/C/D; train-only feature inspection | 7.3 – 7.4 |
| 3.15 | **Graph 11:** train / validation / test timeline | — |

## Step 4: Baselines and five classifiers
| § | What it does | Report § |
|---|---|---|
| 4.1 | Feature sets, per-stock standardisation fitted on train only, and model factories | 8.1 |
| 4.2 | Train the baselines and the five model types (LogReg, HGB, RF, SVM, MLP) | — |

## Step 5: Hyperparameter tuning (validation only)
| § | What it does | Report § |
|---|---|---|
| 5.1 | Metrics and baseline functions | 9.1 |
| 5.2 | Grid search on validation: experiments × model types × hyperparameters × variants (222 configurations) | 9.2 |
| 5.3 | Validation findings, recorded before the test set is touched | 9.3 |
| 5.4 | **Graph 12:** validation performance comparison | — |

## Step 6: Test evaluation (single run)
| § | What it does | Report § |
|---|---|---|
| 6.1 | Final test evaluation of the baselines and the frozen configurations | 10.1 |
| 6.2 | Date-level paired bootstrap: 95 % CIs, C − A differences, AUC vs chance with Holm correction | 10.2 |
| 6.3 | Per-stock metrics and per-stock sentiment effect | 10.3 |
| 6.4 | Sensitivity analysis over the alignment and headline-set variants | 10.4 |
| 6.5 | Results table (saved to CSV) | 10.5 |
| 6.6 | Summary of the final test results | 10.6 |
| 6.7 / 6.7.1 | **Graphs 13 & 14:** test accuracy and ROC-AUC; confusion matrices for all 16 models | — |
| 6.8 | **Graph 15:** feature-set ablation (A vs B vs C) | — |

## Step 7: Feature importance, walk-forward and error analysis
| § | What it does | Report § |
|---|---|---|
| 7.1 | Logistic coefficients and permutation importance (test ROC-AUC drop, 30 shuffles) | 11.1 |
| 7.2 – 7.3 | Walk-forward over 14 quarters with expanding-window refits, pooled with a paired bootstrap | 11.2 – 11.3 |
| 7.4 | Failure analysis by size of the next-day move, volatility regime and news availability | 11.4 |
| 7.5 – 7.6 | Section summary and reproducibility record | 11.5, 13.3 |

The reference notebook also contains Section 1 (problem, research questions, hypothesis), Section 12 (answers to
the research questions, limitations, future work) and Section 13 (references). The
[report](../report/NEST_Report.pdf) covers the same material.
