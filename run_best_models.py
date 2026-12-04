#!/usr/bin/env python
"""Module 3 - run the four models selected in the report, with no questions asked.

    Tmax      LightGBM,  T = 3
    Tmin      LightGBM,  T = 7
    Humidity  LightGBM,  T = 3
    Rain      LightGBM,  T = 3

The models are already trained and live in  best_models/, so this script runs in
a few seconds and does not need training, a GPU, or the raw GRIB files.

Output: results/L3L7L3L3/  (figures, results.xlsx, README.md)
"""
import sys


BEST = {                      # target -> file in best_models/
    "Tmax": "LightGBM_Tmax_T3.pkl",
    "Tmin": "LightGBM_Tmin_T7.pkl",
    "Humidity": "LightGBM_Humidity_T3.pkl",
    "Rain": "LightGBM_Rain_T3.pkl",
}


def main():
    from src import config as C
    import re
    from src import evaluate

    print("=" * 78)
    print("  running the four models selected in the report")
    print("=" * 78)

    selection = {}
    for task, fname in BEST.items():
        path = C.BEST_MODELS / fname
        if not path.exists():                       # fall back to whatever is there
            cands = sorted(C.BEST_MODELS.glob(f"*_{task}_T*.pkl"))
            if not cands:
                print(f"  [error] no model for {task} in {C.BEST_MODELS}")
                return 1
            path = cands[0]
        m = re.match(r"(\w+?)_(Tmax|Tmin|Humidity|Rain)_T(\d+)\.pkl", path.name)
        algo, window = m.group(1), int(m.group(3))
        selection[task] = {"path": path, "algo": algo, "window": window}
        print(f"  {task:<9} {algo:<13} T={window:<3} {path.name}")

    print()
    print(f"  {len(selection)} of 4 targets configured - running on the 2026 test period ...")
    out = evaluate.run(selection, note="Produced by run_best_models.py with the models selected in the report.")
    print()
    print(f"  results written to: {out}")
    print(f"    figures  : fig1 ... fig5")
    print(f"    tables   : results.xlsx  (summary / predictions / baselines)")
    print(f"    log      : README.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
