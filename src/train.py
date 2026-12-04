"""Training protocol: hyper-parameter search, early stopping, final refit, saving.

The protocol is the one described in the report:

* hyper-parameters are searched once per (target, algorithm) on an inner
  chronological split (fit 2020-2023, score 2024) and then held fixed across all
  window lengths, so the window comparison is not confounded by tuning;
* the number of boosting rounds is chosen by early stopping on the 2025
  validation year;
* the final model is refitted on train + validation (2020-2025) and scored once
  on 2026.

Running this file is not required to use the package: the four selected models
are already in best_models/.
"""
import json
import time
import pickle

import numpy as np
import pandas as pd
import torch

from . import config as C
from .metrics import reg_metrics, clf_metrics

GBDT_GRID = [
    dict(max_depth=4, learning_rate=0.05, colsample_bytree=0.5, min_child_samples=20, subsample=0.8),
    dict(max_depth=5, learning_rate=0.05, colsample_bytree=0.5, min_child_samples=20, subsample=0.8),
    dict(max_depth=6, learning_rate=0.03, colsample_bytree=0.3, min_child_samples=30, subsample=0.7),
    dict(max_depth=5, learning_rate=0.08, colsample_bytree=0.3, min_child_samples=10, subsample=1.0),
    dict(max_depth=7, learning_rate=0.05, colsample_bytree=0.3, min_child_samples=20, subsample=0.8),
    dict(max_depth=6, learning_rate=0.05, colsample_bytree=0.2, min_child_samples=40, subsample=0.8, reg_lambda=5.0),
]
RF_GRID = [
    dict(max_depth=6, min_samples_leaf=5, max_features="sqrt"),
    dict(max_depth=8, min_samples_leaf=5, max_features="sqrt"),
    dict(max_depth=10, min_samples_leaf=2, max_features="sqrt"),
    dict(max_depth=8, min_samples_leaf=10, max_features="sqrt"),
    dict(max_depth=8, min_samples_leaf=5, max_features=0.3),
    dict(max_depth=10, min_samples_leaf=5, max_features=0.3),
]
CHOICES = C.CONFIG_DIR / "hpo_choices.json"


def make_model(algo, task, params):
    import inspect
    from .trees import TorchGBDT, TorchRF
    kind = "classification" if task == "Rain" else "regression"
    cls = TorchGBDT if algo == "LightGBM" else TorchRF
    kw = dict(n_estimators=1200 if algo == "LightGBM" else 300, task=kind, n_bins=32)
    if algo == "LightGBM":
        kw["early_stopping"] = 50
    kw.update(params)
    allowed = set(inspect.signature(cls.__init__).parameters) - {"self"}
    return cls(**{k: v for k, v in kw.items() if k in allowed})


def load_features(window):
    path = C.FEATURES / f"daily_features_T{window}.parquet"
    if not path.exists():
        raise SystemExit(f"{path.name} is missing - run  python train_models.py  once so the "
                         f"pipeline can rebuild it, or call src.pipeline.build_all()")
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def load_choices():
    if CHOICES.exists():
        return json.loads(CHOICES.read_text(encoding="utf-8"))
    return {}


def save_choices(choices):
    C.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CHOICES.write_text(json.dumps(choices, indent=2), encoding="utf-8")


def tune(df, task, algo, log=print):
    """Inner chronological split: fit <= 2023, score 2024."""
    grid = GBDT_GRID if algo == "LightGBM" else RF_GRID
    d = df[df.date <= C.INNER_TRAIN_END]
    v = df[df.date.dt.year == C.INNER_VAL_YEAR]
    feats = [c for c in df.columns if c not in C.DROP_COLUMNS]
    X, y = d[feats].values.astype("float32"), d[task].values.astype("float32")
    Xv, yv = v[feats].values.astype("float32"), v[task].values.astype("float32")
    best = None
    for i, g in enumerate(grid):
        t0 = time.time()
        m = make_model(algo, task, g)
        if algo == "LightGBM":
            m.fit(X, y, eval_set=(Xv, yv))
        else:
            m.fit(X, y)
        p = m.predict_proba(Xv)[:, 1] if task == "Rain" else m.predict(Xv)
        sc = clf_metrics(yv, p)["roc_auc"] if task == "Rain" else -reg_metrics(yv, p)["RMSE"]
        log(f"      candidate {i}: {sc:+.4f}  ({time.time() - t0:.0f} s)  {g}")
        if best is None or sc > best[0]:
            best = (sc, g)
    return best[1], best[0]


def train_all(tasks=None, windows=None, retune=False, log=print):
    from .trees import export_state
    from . import pipeline

    C.ensure_dirs()
    tasks = tasks or C.TARGETS_LIST
    windows = windows or C.WINDOWS

    # ---------------------------------------------------------------- dataset
    if not (C.FEATURES / f"daily_features_T{windows[0]}.parquet").exists():
        log("[data] features not found - running the pipeline on the raw GRIB files")
        pipeline.build_all(log=log)

    # ------------------------------------------------------- hyper-parameters
    choices = load_choices()
    missing = [(t, a) for t in tasks for a in C.ALGORITHMS
               if retune or t not in choices or a not in choices.get(t, {})]
    if missing:
        df_ref = load_features(C.HPO_REFERENCE_WINDOW)
        for task, algo in missing:
            log(f"[tune] {algo} / {task} on T={C.HPO_REFERENCE_WINDOW}")
            params, score = tune(df_ref, task, algo, log=log)
            choices.setdefault(task, {})[algo] = {"params": params, "inner_score": round(float(score), 4)}
        save_choices(choices)
        log(f"[tune] choices saved to {CHOICES.relative_to(C.ROOT)}")

    # ------------------------------------------------------------------ train
    torch.manual_seed(42)
    rows = []
    t_all = time.time()
    for window in windows:
        df = load_features(window)
        feats = [c for c in df.columns if c not in C.DROP_COLUMNS]
        tr, va, te = df[df.split == "train"], df[df.split == "validation"], df[df.split == "test"]
        log(f"[T={window}] train {len(tr)}, validation {len(va)}, test {len(te)}, features {len(feats)}")

        for task in tasks:
            for algo in C.ALGORITHMS:
                params = choices[task][algo]["params"]
                p = dict(params)
                if task == "Rain":
                    p["n_estimators"] = 800 if algo == "LightGBM" else 300
                    p["early_stopping"] = 50
                Xtr, ytr = tr[feats].values.astype("float32"), tr[task].values.astype("float32")
                Xva, yva = va[feats].values.astype("float32"), va[task].values.astype("float32")
                Xte = te[feats].values.astype("float32")
                t0 = time.time()

                m = make_model(algo, task, p)
                if algo == "LightGBM":
                    m.fit(Xtr, ytr, eval_set=(Xva, yva))
                    n_trees = m.best_iteration_
                else:
                    m.fit(Xtr, ytr)
                    n_trees = m.n_estimators
                pv = m.predict_proba(Xva)[:, 1] if task == "Rain" else m.predict(Xva)

                Xall = np.vstack([Xtr, Xva])
                yall = np.concatenate([ytr, yva])
                p2 = dict(p)
                p2["n_estimators"] = n_trees
                if algo == "LightGBM":
                    p2["early_stopping"] = 10_000
                mfinal = make_model(algo, task, p2)
                mfinal.fit(Xall, yall)
                pt = mfinal.predict_proba(Xte)[:, 1] if task == "Rain" else mfinal.predict(Xte)

                def score(y, pr):
                    if task == "Rain":
                        return clf_metrics(y, pr)["roc_auc"]
                    return reg_metrics(y, pr)["RMSE"]
                rows.append(dict(target=task, algorithm=algo, window=window, n_trees=n_trees,
                                 n_features=len(feats), n_train=len(tr) + len(va),
                                 validation_score=round(float(score(yva, pv)), 4),
                                 test_score=round(float(score(te[task].values.astype("float64"), pt)), 4),
                                 metric="ROC_AUC" if task == "Rain" else "RMSE",
                                 seconds=round(time.time() - t0, 1)))

                name = f"{algo}_{task}_T{window}.pkl"
                with open(C.MODEL_STORAGE / name, "wb") as f:
                    pickle.dump({"state": export_state(mfinal), "params": p2, "n_trees": n_trees,
                                 "features": feats, "trained_on": ["train", "validation"]}, f)
                log(f"    {algo:<13}{task:<9} T={window:<3} trees={n_trees:<4} "
                    f"val {rows[-1]['validation_score']:.4f}  test {rows[-1]['test_score']:.4f}  "
                    f"({rows[-1]['seconds']:.0f} s)")

    report = pd.DataFrame(rows)
    report.to_csv(C.MODEL_STORAGE / "training_report.csv", index=False)
    log(f"[done] {len(report)} models in {C.MODEL_STORAGE.name}/ in {(time.time() - t_all) / 60:.1f} min")
    return report
