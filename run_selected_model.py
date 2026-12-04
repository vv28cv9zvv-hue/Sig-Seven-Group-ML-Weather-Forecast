#!/usr/bin/env python
"""Module 2 - choose one model per target and run it.

The list of selectable models is read from  model_storage/ , so this script only
works after train_models.py has produced something.  All four targets must be
assigned before the run button becomes active.

Two interfaces, same logic:
    * a small window with four drop-down lists (default when tkinter is available)
    * a numbered menu in the terminal (fallback, and with --console)

    python run_selected_model.py            # automatic
    python run_selected_model.py --gui      # force the window
    python run_selected_model.py --console  # force the terminal menu

Output: results/<code>/  where the code is the initials of the four models and
their window lengths, e.g. L3L3L3R7 = LightGBM T3, LightGBM T3, LightGBM T3,
Random Forest T7 (order: Tmax, Tmin, Humidity, Rain).
"""
import re
import sys

from src import config as C

PATTERN = re.compile(r"^(LightGBM|RandomForest)_(Tmax|Tmin|Humidity|Rain)_T(\d+)\.pkl$")


def scan_storage():
    """{target: [ {algo, window, path}, ... ]} sorted by algorithm then window."""
    found = {t: [] for t in C.TARGETS_LIST}
    for p in sorted(C.MODEL_STORAGE.glob("*.pkl")):
        m = PATTERN.match(p.name)
        if not m:
            continue
        algo, task, window = m.group(1), m.group(2), int(m.group(3))
        found[task].append({"algo": algo, "window": window, "path": p})
    for t in found:
        found[t].sort(key=lambda d: (d["algo"], d["window"]))
    return found


def label(spec):
    algo = "Random Forest" if spec["algo"] == "RandomForest" else "LightGBM"
    return f"{algo:<13} T = {spec['window']}"


# --------------------------------------------------------------------- console
def pick_console(avail):
    print()
    print("  Model selection - one model per target, all four are required")
    print("  " + "-" * 66)
    selection = {}
    for task in C.TARGETS_LIST:
        options = avail[task]
        print(f"\n  {task}")
        for i, spec in enumerate(options, 1):
            print(f"    {i:2d})  {label(spec)}")
        while True:
            try:
                raw = input(f"  select 1-{len(options)} for {task}: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  no selection - cancelled")
                return None
            if raw.isdigit() and 1 <= int(raw) <= len(options):
                selection[task] = options[int(raw) - 1]
                break
            print("    please type one of the numbers above")
    return selection


# ------------------------------------------------------------------------- gui
def pick_gui(avail):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("Select a model for each target")
    root.resizable(False, False)

    header = tk.Frame(root, padx=16, pady=12)
    header.pack(fill="x")
    tk.Label(header, text="Choose one model per target", font=("Segoe UI", 11, "bold")).pack(anchor="w")
    tk.Label(header, text=f"models read from {C.MODEL_STORAGE.name}/  ({sum(len(v) for v in avail.values())} files)",
             fg="#555").pack(anchor="w")

    body = tk.Frame(root, padx=16, pady=4)
    body.pack(fill="both")
    variables, lookup = {}, {}
    for row, task in enumerate(C.TARGETS_LIST):
        tk.Label(body, text=task, width=10, anchor="w").grid(row=row, column=0, pady=5, sticky="w")
        labels = [label(s) for s in avail[task]]
        lookup[task] = dict(zip(labels, avail[task]))
        var = tk.StringVar(value="")
        cb = ttk.Combobox(body, textvariable=var, values=labels, state="readonly", width=28)
        cb.grid(row=row, column=1, pady=5, sticky="w")
        variables[task] = var

    footer = tk.Frame(root, padx=16, pady=12)
    footer.pack(fill="x")
    status = tk.Label(footer, text="0 of 4 selected", fg="#b03a2e")
    status.pack(side="left")
    run_btn = ttk.Button(footer, text="Run", state="disabled")

    result = {}

    def refresh(*_):
        n = sum(1 for v in variables.values() if v.get())
        status.config(text=f"{n} of 4 selected",
                      fg="#1e8449" if n == 4 else "#b03a2e")
        run_btn.config(state="normal" if n == 4 else "disabled")

    def go():
        for task, var in variables.items():
            result[task] = lookup[task][var.get()]
        root.destroy()

    def cancel():
        root.destroy()

    for v in variables.values():
        v.trace_add("write", refresh)
    run_btn.config(command=go)
    run_btn.pack(side="right")
    ttk.Button(footer, text="Cancel", command=cancel).pack(side="right", padx=8)
    root.bind("<Return>", lambda e: go() if all(v.get() for v in variables.values()) else None)
    root.bind("<Escape>", lambda e: cancel())
    root.mainloop()
    return result or None


# ------------------------------------------------------------------------ main
def main():
    mode = "auto"
    if "--console" in sys.argv:
        mode = "console"
    if "--gui" in sys.argv:
        mode = "gui"

    print("=" * 78)
    print("  ERA5 rolling-window weather forecasting - run a chosen combination")
    print("=" * 78)

    avail = scan_storage()
    total = sum(len(v) for v in avail.values())
    if total == 0:
        print()
        print(f"  model_storage/ is empty - there is no model to choose from.")
        print()
        print(f"  1. run   python train_models.py   to train all 32 models into {C.MODEL_STORAGE.name}/")
        print(f"  2. or copy the four files from best_models/ into {C.MODEL_STORAGE.name}/")
        print(f"  3. then run this script again")
        print()
        print(f"  (model_storage path: {C.MODEL_STORAGE})")
        return 2

    missing = [t for t in C.TARGETS_LIST if not avail[t]]
    if missing:
        print(f"  [error] no model for {', '.join(missing)} in model_storage/")
        print(f"          run train_models.py --tasks {','.join(missing)} first")
        return 2

    print(f"  {total} models found in {C.MODEL_STORAGE.name}/")
    for t in C.TARGETS_LIST:
        print(f"    {t:<9} {len(avail[t])} candidate(s)")
    print()

    selection = None
    if mode in ("auto", "gui"):
        try:
            selection = pick_gui(avail)
        except Exception as e:                       # no tkinter, no display, ...
            if mode == "gui":
                print(f"  [error] could not open a window: {e}")
                return 1
            print(f"  (no graphical interface available - {type(e).__name__}; using the terminal menu)")
            selection = pick_console(avail)
    else:
        selection = pick_console(avail)

    if not selection:
        print("  cancelled - nothing was run")
        return 1

    print()
    print("  configured:")
    for t in C.TARGETS_LIST:
        s = selection[t]
        print(f"    {t:<9} {s['algo']:<13} T={s['window']}")
    print()

    from src import evaluate
    out = evaluate.run(selection, note="Produced by run_selected_model.py with a user-chosen combination.")
    print()
    print(f"  results written to: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
