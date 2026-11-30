# Setup and running guide

The pipeline is a single Jupyter notebook,
[`notebooks/NEST_Stock_Prediction.ipynb`](../notebooks/NEST_Stock_Prediction.ipynb). It was developed and executed
on **Google Colab**, which is the recommended way to run it.

---

## Option A: Google Colab (recommended)

1. **Open the notebook:**
   - In Colab, go to *File → Open notebook → GitHub*, paste this repository's URL and pick
     `notebooks/NEST_Stock_Prediction.ipynb`.
   - Or download the file and use *File → Upload notebook*.
2. **Choose a runtime:** *Runtime → Change runtime type*.
   - **T4 GPU:** FinBERT scores the 44,089 headlines in about 1 minute.
   - **CPU:** everything works, but FinBERT takes about 1 hour. Its scores are cached after the first run.
3. **Run:** *Runtime → Run all*.
   - Cell **1.1** mounts Google Drive. Approve the prompt so that caches survive runtime resets.
   - If Drive is not mounted, caches fall back to `/content/nest_data/cache` and are lost when the runtime
     resets.
4. **Disk space:** the raw news CSVs are about 29 GB and go to the VM's local disk (`/content/nest_data/raw`), not
   to Drive. A standard Colab VM has enough space.

Colab already includes every required library. The one exception is `vaderSentiment==3.3.2`, used only in
section 3.8 as a comparison for FinBERT, and that cell installs it automatically.

---

## Option B: Local machine

The notebook expects Colab paths (`/content/...`). To run it locally:

```bash
git clone https://github.com/AbuBakar2006/N.E.S.T--News-Embedded-Stock-Tracker.git
cd N.E.S.T--News-Embedded-Stock-Tracker

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# GPU users: install the CUDA build of PyTorch from https://pytorch.org first

jupyter lab notebooks/NEST_Stock_Prediction.ipynb
```

Then make two small path edits. The Drive mount is skipped automatically when `google.colab` is not available.

```python
# cell 1.1: caches, figures and results go under LOCAL_DIR when Google Drive is absent
LOCAL_DIR = Path("./nest_data")            # raw downloads (~29 GB) + cache/ + figures/ + results_*.csv

# cell 1.2 (runtime_report): measure free space on the local folder instead of /content
du = shutil.disk_usage(".")
```

Requirements: Python 3.10 or newer, at least 30 GB of free disk space and at least 12 GB of RAM. The news files
are streamed in chunks, so they never need to fit in memory.

---

## What gets cached, and where

The paths below are on Colab. Locally they sit under the folders set in cell 1.1.

| Path | Contents | Created in |
|---|---|---|
| `/content/nest_data/raw/` | Downloaded FNSPID price zip and news CSVs | 1.3, 1.5 |
| `MyDrive/NEST/cache/` | Parquet caches: news chunks, selected and aligned headlines, FinBERT scores | 1.5 – 3.9 |
| `MyDrive/NEST/figures/` | High-resolution PNG of every figure | Step 2 onward |
| `MyDrive/NEST/results_*.csv` | Results table, paired differences, AUC vs chance, sensitivity, walk-forward | 6.5, 7.3 |

Delete `MyDrive/NEST/cache` to force a full recomputation from scratch.

---

## Reproducibility
- One `CONFIG` dictionary in cell 1.1 holds every tunable choice: dataset files, window, coverage rule and
  company-name patterns.
- Seeds are fixed (`SEED = 42` for Python, NumPy and model `random_state`), and `PYTHONHASHSEED` is set.
- Cell 1.2 prints the runtime and library versions. The saved run used Python 3.13, pandas 2.2.3,
  NumPy 2.4.6, scikit-learn 1.6.1, PyTorch 2.14.1 and transformers 5.22.1.
- The FinBERT model is `ProsusAI/finbert`, used for inference only. Its scores are cached (section 3.7), so
  re-runs reuse exactly the same sentiment values.
- The test split is evaluated only once, in Step 6, after every model configuration has been frozen on
  validation.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: vaderSentiment` | `!pip install vaderSentiment==3.3.2`, then re-run section 3.8. |
| Out of disk while downloading news | Make sure the raw files go to `/content/nest_data/raw` (the local VM disk), not Drive. |
| The runtime disconnected during the news scan | Re-run from cell 1.5. Files that finished (marked by `_DONE.json`) are skipped; delete the partial folder of an unfinished file first. |
| FinBERT is very slow | Switch to a T4 GPU runtime. On CPU it takes about 1 h, and only the first time. |
| `unauthenticated requests to the HF Hub` warning | This is harmless. Optionally set an `HF_TOKEN` secret in Colab for higher rate limits. |
| Figures not shown inline | Set `SHOW_PLOTS_INLINE = True` in section 2.1. |

---

## Regenerating the pipeline diagram
The diagram script uses only the Python standard library:

```bash
python tools/make_pipeline_diagram.py assets/pipeline_diagram.svg
```

Convert the SVG to PNG with any SVG tool, for example a browser export or `rsvg-convert`.
