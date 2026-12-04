"""Evaluation metrics used across all experiments."""
import numpy as np
from sklearn.metrics import roc_auc_score


def reg_metrics(y, yhat):
    y = np.asarray(y, dtype="float64"); yhat = np.asarray(yhat, dtype="float64")
    ok = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[ok], yhat[ok]
    err = yhat - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    # MAPE: unstable when the target crosses zero (temperature in degC) -> denominator floored
    denom = np.maximum(np.abs(y), 0.1)
    mape = float(np.mean(np.abs(err) / denom) * 100)
    return dict(MAE=mae, RMSE=rmse, RMSE_unit="", MAPE=mape, R2=float(r2),
                n=int(ok.sum()), bias=float(np.mean(err)),
                mape_frac_abs_lt_1=float(np.mean(np.abs(y) < 1.0)))


def clf_metrics(y, score, threshold=None):
    y = np.asarray(y).astype(int); score = np.asarray(score, dtype="float64")
    auc = float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else float("nan")
    if threshold is None:
        if len(np.unique(score)) <= 2:      # persistence: scores are 0/1
            pred = (score > 0.5).astype(int)
        else:
            pred = (score >= 0.5).astype(int)
    else:
        pred = (score >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    acc = (tp + tn) / max(1, len(y))
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return dict(roc_auc=auc, accuracy=float(acc), precision=float(prec), recall=float(rec),
                f1=float(f1), tp=tp, fp=fp, fn=fn, tn=tn, n=int(len(y)))
