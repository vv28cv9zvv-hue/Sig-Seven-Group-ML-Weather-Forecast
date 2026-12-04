# ERA5 Rolling-Window Weather Forecasting — code and materials

This folder contains the data, the code and the four selected models behind the report
**“ML for Rolling-Window Weather Forecasting”** (Six–Seven Group, CSS5230).

Everything runs offline on a normal laptop. There are exactly three commands to remember.

---

## 1. Install (once)

```bash
python -m pip install -r requirements.txt
```

Python 3.10 or newer. A GPU is optional: if CUDA is available training uses it, otherwise it
falls back to the CPU automatically.

---

## 2. Run the four models selected in the report

```bash
python run_best_models.py
```

No questions asked — it loads the four models from `best_models/`, predicts the 2026 test period
and writes a result folder. It takes about ten seconds and does not need training, a GPU, or the
raw GRIB files.

Output: **`results/L3L7L3L3/`**

| File | Content |
|---|---|
| `fig1_predicted_vs_observed.png` | prediction against observation, three regression targets |
| `fig2_test_series.png` | daily observed and predicted series over 2026 |
| `fig3_residuals.png` | residual histograms |
| `fig4_roc_rain.png` | ROC curve for rain, against the two baselines |
| `fig5_scores_vs_baselines.png` | RMSE / AUC of this run against climate and persistence |
| `results.xlsx` | `summary`, `predictions` (daily, all four targets), `baselines` |
| `README.md` | configuration of the run and its scores |

`L3L7L3L3` is read as **L**ightGBM T=3 for Tmax, T=7 for Tmin, T=3 for Humidity, T=3 for Rain —
one letter and one window per target, in the order Tmax, Tmin, Humidity, Rain.
**L** = LightGBM, **R** = Random forest.

---

## 3. Train every model combination

```bash
python train_models.py
```

Trains 2 algorithms × 4 windows × 4 targets = **32 models** into `model_storage/`.
On one consumer GPU this takes about 15 minutes; on a CPU it takes a few hours.

The split is the one used in the report and never changes:

| Period | Years | Used for |
|---|---|---|
| training | 2020–2024 | fitting |
| validation | 2025 | early stopping, window choice |
| test | 2026 (1 Jan – 31 Oct) | scored once |

Hyper-parameters are read from `config/hpo_choices.json`, which holds the values selected for the
report, so the run starts training immediately. Delete that file, or add `--retune`, to repeat the
6-candidate search per target and algorithm.

Useful options:

```bash
python train_models.py --tasks Tmax --windows 3,7     # a subset
python train_models.py --retune                       # search hyper-parameters again
```

---

## 4. Run a combination of your own

```bash
python run_selected_model.py
```

A small window opens with four drop-down lists, one per target, filled with whatever is in
`model_storage/`. **The Run button stays disabled until all four targets have a model.** If
`model_storage/` is empty the script says so and stops — run `train_models.py` first, or copy the
four files from `best_models/` into `model_storage/`.

If no graphical interface is available (or with `--console`), the same choice is offered as a
numbered menu in the terminal.

Output: `results/<code>/`, with the same five figures, workbook and README as above.

---

## 5. What is in the folder

```
data/grib/            14 raw ERA5 files, 2020–2026, single level and 750 hPa   (317 MB)
data/reference/       climate curve, test-period observations, previous-day values
data/processed/       daily grid + targets + test-period design matrices
src/pipeline.py       GRIB -> hourly NetCDF -> daily fields -> rolling-window features
src/trees.py          histogram gradient boosting and random forest (PyTorch, CUDA or CPU)
src/inference.py      prediction from a saved model with numpy only
src/train.py          tuning, early stopping, refit, model export
src/evaluate.py       metrics, figures, Excel workbook, run README
best_models/          the four models selected in the report (ready to run)
model_storage/        output of train_models.py
results/              one folder per run
```

`data/processed/daily/` already holds the daily fields, so a first training run only rebuilds the
rolling-window tables (about 30 seconds). To rebuild everything from the raw GRIB files:

```bash
python -m src.pipeline --force
```

---

## 6. Two things worth knowing

* **Retraining is stochastic.** Tree building samples rows and columns, so a retrained model is not
  bit-identical to the one shipped in `best_models/`; scores move by about 1 % in RMSE and 0.005 in
  AUC. The four shipped models reproduce the report exactly.
* **The rain label is generous.** A day counts as rainy if *any* of the four centre points exceeds
  0.1 mm, which makes 72 % of the days rainy. Read the rain scores with that base rate in mind.
