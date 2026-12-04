"""Run a set of models on the 2026 test period and write a full result folder.

A result folder contains
    fig1_predicted_vs_observed.png    scatter of prediction against observation
    fig2_test_series.png              daily series over the test period
    fig3_residuals.png                residual histograms
    fig4_roc_rain.png                 ROC curve for the rain target
    fig5_scores_vs_baselines.png      score of the run against the two baselines
    results.xlsx                      summary, predictions, baselines
    README.md                         what was run and what the numbers mean
"""
import json
import datetime as dt

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from . import config as C
from .dataset import load_test_features, load_reference, baseline_predictions
from .inference import load_model, predict_frame
from .metrics import reg_metrics, clf_metrics

OBS, PRED, CLIM, PERS = "#2c3e50", "#c0392b", "#2980b9", "#7f8c8d"
plt.rcParams.update({"figure.dpi": 140, "font.size": 8.5, "axes.grid": True,
                     "grid.alpha": 0.25, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False})

REG_TASKS = ["Tmax", "Tmin", "Humidity"]


def folder_tag(selection):
    return "".join(C.ALGO_TAG[selection[t]["algo"]] + str(selection[t]["window"]) for t in C.TARGETS_LIST)


def _pretty_algo(a):
    return "Random Forest" if a == "RandomForest" else a


def _score_row(task, model_name, window, y, p):
    if task == "Rain":
        m = clf_metrics(y, p)
        return dict(Target=task, Model=model_name, Window=window,
                    **{k: m[k] for k in ("roc_auc", "accuracy", "precision", "recall", "f1")})
    m = reg_metrics(y, p)
    return dict(Target=task, Model=model_name, Window=window,
                **{k: m[k] for k in ("MAE", "RMSE", "R2", "MAPE")})


# --------------------------------------------------------------------- figures
def fig_scatter(path, ref, preds, metrics):
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.4))
    for a, t in zip(ax, REG_TASKS):
        y, p = ref[t].values, preds[t]
        a.scatter(y, p, s=7, alpha=0.45, color=PRED, edgecolors="none")
        lo, hi = np.nanmin([y.min(), p.min()]), np.nanmax([y.max(), p.max()])
        a.plot([lo, hi], [lo, hi], color="k", lw=0.8, ls="--")
        a.set_xlabel(f"observed {t} ({C.UNITS[t]})")
        a.set_ylabel(f"predicted {t} ({C.UNITS[t]})")
        a.set_title(f"{t}:  R² = {metrics[t]['R2']:.3f}   RMSE = {metrics[t]['RMSE']:.3f}", fontsize=8.5)
        a.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_series(path, ref, preds):
    fig, ax = plt.subplots(3, 1, figsize=(10.2, 6.4), sharex=True)
    d = pd.to_datetime(ref["date"])
    for a, t in zip(ax, REG_TASKS):
        a.plot(d, ref[t], lw=0.9, color=OBS, label="observed")
        a.plot(d, preds[t], lw=0.9, color=PRED, label="predicted")
        a.set_ylabel(f"{t} ({C.UNITS[t]})")
        a.legend(loc="upper right", fontsize=7.5, ncol=2, framealpha=0.9)
    ax[-1].set_xlabel("test period (2026)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_residuals(path, preds, ref):
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.2))
    for a, t in zip(ax, REG_TASKS):
        r = preds[t] - ref[t].values
        a.hist(r, bins=35, color=PRED, alpha=0.8)
        a.axvline(0, color="k", lw=0.8)
        a.set_xlabel(f"prediction − observation ({C.UNITS[t]})")
        a.set_ylabel("test days")
        a.set_title(f"{t}: sd = {r.std():.3f}", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_roc(path, ref, preds, base):
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    y = ref["Rain"].values.astype(int)
    for name, score, col, ls in [("selected model", preds["Rain"], PRED, "-"),
                                 ("climate curve", base["climate"]["Rain"], CLIM, "--"),
                                 ("persistence", base["persistence"]["Rain"], PERS, ":")]:
        fpr, tpr, _ = roc_curve(y, score)
        auc = np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)
        ax.plot(fpr, tpr, color=col, ls=ls, lw=1.5, label=f"{name} (AUC {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("Rain / no-rain, 2026 test period", fontsize=9)
    ax.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_scores(path, metrics, base_metrics):
    fig, ax = plt.subplots(1, 4, figsize=(11.0, 3.2))
    names = ["selected", "climate", "persistence"]
    cols = [PRED, CLIM, PERS]
    for a, t in zip(ax[:3], REG_TASKS):
        vals = [metrics[t]["RMSE"], base_metrics["climate"][t]["RMSE"], base_metrics["persistence"][t]["RMSE"]]
        a.bar(names, vals, color=cols, width=0.62)
        for i, v in enumerate(vals):
            a.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        a.set_title(f"{t} RMSE ({C.UNITS[t]})", fontsize=8.5)
        a.set_ylim(0, max(vals) * 1.18)
    vals = [metrics["Rain"]["roc_auc"], base_metrics["climate"]["Rain"]["roc_auc"],
            base_metrics["persistence"]["Rain"]["roc_auc"]]
    ax[3].bar(names, vals, color=cols, width=0.62)
    for i, v in enumerate(vals):
        ax[3].text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax[3].set_title("Rain ROC-AUC", fontsize=8.5)
    ax[3].set_ylim(min(vals) * 0.9, 1.0)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------ excel
def write_excel(path, summary, predictions, baselines):
    frames = {"summary": summary, "predictions": predictions, "baselines": baselines}
    try:
        with pd.ExcelWriter(path, engine="xlsxwriter") as xw:
            for name, df in frames.items():
                df.to_excel(xw, sheet_name=name, index=False)
                ws = xw.sheets[name]
                for i, col in enumerate(df.columns):
                    width = max(11, min(26, int(max([len(str(col))] + [len(str(v)) for v in df[col].head(80)]) * 1.15)))
                    ws.set_column(i, i, width)
                ws.freeze_panes(1, 0)
    except Exception:
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as xw:
                for name, df in frames.items():
                    df.to_excel(xw, sheet_name=name, index=False)
        except Exception:
            path = path.with_suffix(".csv")
            summary.to_csv(path, index=False)
            print(f"  [warn] no Excel engine available, wrote {path.name} instead")


# ------------------------------------------------------------------------- main
def run(selection, note=""):
    """selection: {target: {"path", "algo", "window"}} -> result folder (Path)."""
    ref = load_reference()
    dates = pd.to_datetime(ref["date"])

    preds, metrics, models = {}, {}, {}
    for t in C.TARGETS_LIST:
        spec = selection[t]
        m = load_model(spec["path"], name=f"{spec['algo']}_T{spec['window']}")
        feats = load_test_features(spec["window"])
        if len(feats) != len(ref) or not (pd.to_datetime(feats["date"]).values == dates.values).all():
            feats = feats.set_index("date").reindex(dates).reset_index()
        preds[t] = predict_frame(m, feats)
        models[t] = m
        metrics[t] = _score_row(t, _pretty_algo(spec["algo"]), spec["window"], ref[t].values, preds[t])

    # ---------------------------------------------------------------- baselines
    base = {k: baseline_predictions(dates, k) for k in ("climate", "persistence")}
    base_metrics = {}
    for kind in ("climate", "persistence"):
        base_metrics[kind] = {}
        for t in C.TARGETS_LIST:
            base_metrics[kind][t] = _score_row(t, kind, "-", ref[t].values, base[kind][t])

    # ------------------------------------------------------------- result folder
    tag = folder_tag(selection)
    out = C.RESULTS / tag
    out.mkdir(parents=True, exist_ok=True)

    fig_scatter(out / "fig1_predicted_vs_observed.png", ref, preds, metrics)
    fig_series(out / "fig2_test_series.png", ref, preds)
    fig_residuals(out / "fig3_residuals.png", preds, ref)
    fig_roc(out / "fig4_roc_rain.png", ref, preds, base)
    fig_scores(out / "fig5_scores_vs_baselines.png", metrics, base_metrics)

    # ------------------------------------------------------------------- tables
    summary = pd.DataFrame([metrics[t] for t in C.TARGETS_LIST])
    summary.insert(0, "Run", tag)
    base_rows = []
    for kind in ("climate", "persistence"):
        for t in C.TARGETS_LIST:
            base_rows.append(base_metrics[kind][t])
    baselines = pd.DataFrame(base_rows)

    predictions = pd.DataFrame({"date": ref["date"]})
    for t in C.TARGETS_LIST:
        predictions[f"{t}_actual"] = ref[t].values
        predictions[f"{t}_predicted"] = np.round(preds[t], 4)
        if t == "Rain":
            predictions["Rain_actual_label"] = np.where(ref[t].values > 0, "Yes", "No")
            predictions["Rain_predicted_label"] = np.where(preds[t] >= 0.5, "Yes", "No")
            predictions["Rain_correct"] = np.where(
                predictions["Rain_actual_label"] == predictions["Rain_predicted_label"], "Yes", "No")
        else:
            predictions[f"{t}_error"] = np.round(preds[t] - ref[t].values, 4)
            predictions[f"{t}_error_pct"] = np.round(np.abs(preds[t] / ref[t].values - 1) * 100, 3)

    write_excel(out / "results.xlsx", summary, predictions, baselines)

    cfg = {t: {"model": selection[t]["algo"], "window": selection[t]["window"],
               "file": str(selection[t]["path"]).split("/")[-1].split("\\")[-1],
               "n_trees": models[t].n_trees} for t in C.TARGETS_LIST}
    (out / "config.json").write_text(json.dumps(
        {"run": tag, "created": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
         "test_period": [str(dates.min().date()), str(dates.max().date())],
         "n_test_days": int(len(ref)), "models": cfg, "note": note}, indent=2), encoding="utf-8")

    _write_readme(out, tag, cfg, summary, baselines, note)
    _print_summary(tag, summary)
    return out


def _print_summary(tag, summary):
    print()
    print(f"  run {tag} finished")
    for _, r in summary.iterrows():
        if r["Target"] == "Rain":
            print(f"    {r['Target']:<9} {r['Model']:<14} T={int(r['Window']):<3} "
                  f"AUC {r['roc_auc']:.4f}  acc {r['accuracy']:.3f}  F1 {r['f1']:.3f}")
        else:
            print(f"    {r['Target']:<9} {r['Model']:<14} T={int(r['Window']):<3} "
                  f"RMSE {r['RMSE']:.3f}  MAE {r['MAE']:.3f}  R2 {r['R2']:.4f}")


def _write_readme(out, tag, cfg, summary, baselines, note):
    lines = [f"# Run `{tag}`", "",
             "Created by `run_best_models.py` or `run_selected_model.py` on "
             f"{dt.datetime.now():%Y-%m-%d %H:%M}.", "",
             "## Models used", "",
             "| Target | Model | Window | Trees | File |", "|---|---|---|---|---|"]
    for t in C.TARGETS_LIST:
        c = cfg[t]
        lines.append(f"| {t} | {_pretty_algo(c['model'])} | T = {c['window']} | {c['n_trees']} | `{c['file']}` |")
    lines += ["", "## Scores on the 2026 test period", "",
              "Regression targets", "",
              "| Target | Model | Window | MAE | RMSE | MAPE (%) | R² |",
              "|---|---|---|---|---|---|---|"]
    for _, r in summary[summary.Target != "Rain"].iterrows():
        lines.append(f"| {r['Target']} | {r['Model']} | T = {int(r['Window'])} | {r['MAE']:.3f} | "
                     f"{r['RMSE']:.3f} | {r['MAPE']:.2f} | {r['R2']:.4f} |")
    lines += ["", "Rain / no-rain", "",
              "| Target | Model | Window | ROC-AUC | Accuracy | Precision | Recall | F1 |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in summary[summary.Target == "Rain"].iterrows():
        lines.append(f"| {r['Target']} | {r['Model']} | T = {int(r['Window'])} | {r['roc_auc']:.4f} | "
                     f"{r['accuracy']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |")
    lines += ["", "## Baselines", "",
              "| Target | Baseline | Metric | Value |", "|---|---|---|---|"]
    for _, r in baselines.iterrows():
        if r["Target"] == "Rain":
            lines.append(f"| Rain | {r['Model']} | ROC-AUC | {r['roc_auc']:.4f} |")
        else:
            lines.append(f"| {r['Target']} | {r['Model']} | RMSE | {r['RMSE']:.4f} |")
    lines += ["", "## Files", "",
              "| File | Content |", "|---|---|",
              "| `fig1_predicted_vs_observed.png` | scatter of prediction against observation, three regression targets |",
              "| `fig2_test_series.png` | daily observed and predicted series over the test period |",
              "| `fig3_residuals.png` | residual histograms, prediction minus observation |",
              "| `fig4_roc_rain.png` | ROC curve for rain, selected model against the two baselines |",
              "| `fig5_scores_vs_baselines.png` | RMSE / AUC of this run against climate and persistence |",
              "| `results.xlsx` | `summary` (scores), `predictions` (daily), `baselines` |",
              "| `config.json` | exact configuration of this run |", ""]
    if note:
        lines += [f"> {note}", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
