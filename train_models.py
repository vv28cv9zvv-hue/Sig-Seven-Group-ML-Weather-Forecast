#!/usr/bin/env python
"""Module 1 - train every model combination for every target.

Running this file with no arguments trains
    2 algorithms x 4 window lengths x 4 targets = 32 models
and stores them in  model_storage/  as
    LightGBM_Tmax_T3.pkl, RandomForest_Rain_T30.pkl, ...

The split is identical to the one used in the report
    training   2020-2024
    validation 2025        (early stopping and window choice)
    test       2026        (scored once, never used for tuning)

Hyper-parameters are looked up in config/hpo_choices.json, which ships with the
package and holds the values selected for the report.  Delete that file, or pass
--retune, to repeat the search (6 candidates per target and algorithm).

Examples
    python train_models.py                 # everything
    python train_models.py --tasks Tmax    # one target
    python train_models.py --windows 3,7   # two windows
    python train_models.py --retune        # search hyper-parameters again
"""
import argparse
import sys
import time


def main():
    ap = argparse.ArgumentParser(description="train all model / window combinations")
    ap.add_argument("--tasks", default="", help="comma separated subset of Tmax,Tmin,Humidity,Rain")
    ap.add_argument("--windows", default="", help="comma separated subset of 3,7,14,30")
    ap.add_argument("--retune", action="store_true", help="ignore config/hpo_choices.json")
    a = ap.parse_args()

    from src import config as C
    from src import train

    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()] or None
    windows = [int(w) for w in a.windows.split(",") if w.strip()] or None

    print("=" * 78)
    print("  ERA5 rolling-window weather forecasting - training")
    print(f"  package : {C.ROOT}")
    print(f"  targets : {tasks or C.TARGETS_LIST}")
    print(f"  windows : {windows or C.WINDOWS}")
    print(f"  device  : see below (CUDA is used automatically when available)")
    print("=" * 78)
    try:
        import torch
        print(f"  torch {torch.__version__}  cuda_available={torch.cuda.is_available()}"
              + (f"  ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    except Exception as e:                      # torch is needed for training only
        print(f"  [error] PyTorch is required for training: {e}")
        return 1
    print()

    t0 = time.time()
    report = train.train_all(tasks=tasks, windows=windows, retune=a.retune)
    print()
    print(f"  {len(report)} models written to {C.MODEL_STORAGE}")
    print(f"  now run:  python run_best_models.py    or    python run_selected_model.py")
    print(f"  total {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
