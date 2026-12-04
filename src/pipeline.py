"""Data pipeline: raw GRIB -> hourly NetCDF -> daily fields -> rolling-window features.

This is the exact chain used for the report, rewritten so that it runs from the
package root with relative paths.  Stage boundaries:

  1. decode   data/grib/era5_<year>_<low|high>.grib  ->  data/processed/hourly/*.nc
  2. merge    all years, physical unit fixes, daily aggregation -> daily grid + targets
  3. features 5 spatial statistics per daily field, T lags, calendar terms -> T3/T7/T14/T30

Nothing is fitted here, so no information from 2025/2026 leaks into the design
matrix: the only data-dependent step (the rolling window) looks strictly backwards.
"""
import os
import json
import time
import datetime as dt

import numpy as np
import pandas as pd
import xarray as xr

from . import config as C

LOW_VARS = ["u10", "v10", "t2m", "d2m", "u100", "v100", "tprate", "ssrd", "strd", "tcc"]
HIGH_VARS = ["z750", "r750", "u750", "v750"]
RAW_LOW = ["10u", "10v", "2t", "2d", "100u", "100v", "avg_tprate", "ssrd", "strd", "tcc"]
RAW_HIGH = ["z", "r", "u", "v"]
SHORTNAME_MAP = {"10u": "u10", "10v": "v10", "2t": "t2m", "2d": "d2m",
                 "100u": "u100", "100v": "v100", "avg_tprate": "tprate",
                 "ssrd": "ssrd", "strd": "strd", "tcc": "tcc",
                 "z": "z750", "r": "r750", "u": "u750", "v": "v750"}
G = 9.80665
STATS = ["mean", "std", "min", "max", "c4"]


# --------------------------------------------------------------------------- 1
def _parse_step_end(step_range):
    s = str(step_range)
    if "-" in s:
        s = s.split("-")[-1]
    return int(s)


def read_grib(path, log=print):
    """Decode one file message by message.  Returns (store, lat, lon, report)."""
    import eccodes

    t0 = time.time()
    base = os.path.basename(path)
    is_high = ("_high" in base) or ("高空" in base)
    expected = RAW_HIGH if is_high else RAW_LOW

    store, meta, n_msg = {}, {}, 0
    with open(path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            n_msg += 1
            sn = eccodes.codes_get(gid, "shortName")
            try:
                vdate = eccodes.codes_get(gid, "validityDate")
                vtime = eccodes.codes_get(gid, "validityTime")
            except Exception:
                vdate = eccodes.codes_get(gid, "dataDate")
                vtime = eccodes.codes_get(gid, "dataTime")
                hr = _parse_step_end(eccodes.codes_get(gid, "stepRange"))
                ts = dt.datetime.strptime(f"{vdate}{vtime:04d}", "%Y%m%d%H%M") + dt.timedelta(hours=hr)
                vdate, vtime = int(ts.strftime("%Y%m%d")), int(ts.strftime("%H%M"))
            vals = eccodes.codes_get_values(gid)
            if sn not in store:
                store[sn] = []
                meta[sn] = dict(
                    Ni=eccodes.codes_get(gid, "Ni"), Nj=eccodes.codes_get(gid, "Nj"),
                    lat=eccodes.codes_get_array(gid, "latitudes"),
                    lon=eccodes.codes_get_array(gid, "longitudes"))
            store[sn].append(((vdate, vtime), vals.astype(np.float32)))
            eccodes.codes_release(gid)

    ni, nj = meta[expected[0]]["Ni"], meta[expected[0]]["Nj"]
    lat = meta[expected[0]]["lat"].reshape(nj, ni)
    lon = meta[expected[0]]["lon"].reshape(nj, ni)

    out, n_ts = {}, {}
    for sn, lst in store.items():
        times = np.array([dt.datetime(k[0] // 10000, (k[0] // 100) % 100, k[0] % 100,
                                      k[1] // 100, k[1] % 100) for k, _ in lst],
                         dtype="datetime64[s]")
        data = np.stack([v for _, v in lst])
        order = np.argsort(times)
        out[sn] = (times[order], data[order])
        n_ts[sn] = int(len(times))

    report = {"file": base, "n_messages": n_msg,
              "variables": sorted(SHORTNAME_MAP.get(k, k) for k in out),
              "missing_variables": sorted(SHORTNAME_MAP.get(k, k) for k in set(expected) - set(out)),
              "n_timestamps": n_ts,
              "missing_values": {sn: int(np.isnan(d).sum()) for sn, (_, d) in out.items()},
              "read_seconds": round(time.time() - t0, 1)}
    return out, lat, lon, report


def to_dataset(store, lat, lon):
    ds = xr.Dataset()
    nt = len(next(iter(store.values()))[0])
    for sn, (times, data) in store.items():
        if len(times) != nt:
            raise ValueError(f"{sn}: {len(times)} steps, expected {nt}")
        name = SHORTNAME_MAP.get(sn, sn)
        ds[name] = xr.DataArray(data.reshape(nt, lat.shape[0], lat.shape[1]).astype("float32"),
                                dims=("time", "latitude", "longitude"),
                                coords={"time": times, "latitude": lat[:, 0], "longitude": lon[0, :]})
    return ds


def decode_all(force=False, log=print):
    """Stage 1: every GRIB file -> one compressed NetCDF per year and level."""
    C.HOURLY.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in os.listdir(C.GRIB) if p.endswith(".grib"))
    if not files:
        raise SystemExit(f"no .grib files found in {C.GRIB}")
    reports = []
    for name in files:
        year = name[5:9] if name.startswith("era5_") else name[:4]
        level = "high" if ("_high" in name or "高空" in name) else "low"
        out = C.HOURLY / f"era5_{year}_{level}.nc"
        if out.exists() and not force:
            log(f"[skip] {out.name}")
            continue
        log(f"[decode] {name}")
        store, lat, lon, rep = read_grib(str(C.GRIB / name))
        ds = to_dataset(store, lat, lon)
        ds.to_netcdf(str(out), engine="h5netcdf",
                     encoding={v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in ds.data_vars})
        rep.update(output=out.name, output_mb=round(out.stat().st_size / 1e6, 1))
        reports.append(rep)
        log(f"         {rep['n_messages']} messages -> {rep['output_mb']} MB in {rep['read_seconds']} s")
        del ds, store
    return reports


# --------------------------------------------------------------------------- 2
def _es(t_c):
    """Magnus saturation vapour pressure (hPa)."""
    return 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))


def build_daily(log=print):
    """Stage 2: merge years, convert units, aggregate to UTC days, build targets."""
    years = sorted(int(p.split("_")[1]) for p in os.listdir(C.HOURLY) if p.endswith("_low.nc"))
    if not years:
        raise SystemExit("no hourly files; run the decoder first")
    log(f"[merge] years {years}")

    lows, highs, lat_ref, lon_ref = [], [], None, None
    for y in years:
        lo = xr.open_dataset(C.HOURLY / f"era5_{y}_low.nc", engine="h5netcdf")
        hi = xr.open_dataset(C.HOURLY / f"era5_{y}_high.nc", engine="h5netcdf")
        if list(lo.time.values) != list(hi.time.values):
            raise SystemExit(f"{y}: low/high time axes differ")
        if lat_ref is None:
            lat_ref, lon_ref = lo.latitude.values, lo.longitude.values
        lows.append(lo[LOW_VARS].load())
        highs.append(hi[HIGH_VARS].load())
        lo.close(); hi.close()

    ds = xr.concat([xr.merge([l, h]) for l, h in zip(lows, highs)], dim="time")
    t = pd.DatetimeIndex(ds.time.values)
    log(f"[merge] {ds.sizes['time']} hourly steps, {t[0]} .. {t[-1]}")
    gaps = int((np.diff(t.values).astype("timedelta64[h]").astype(int) != 1).sum())
    dup = int(pd.Series(t).duplicated().sum())
    log(f"[check] duplicate timestamps: {dup}; non-hourly steps: {gaps}")
    if dup:
        raise SystemExit("duplicate timestamps - stop")
    if ds.sizes["latitude"] != 12 or ds.sizes["longitude"] != 12:
        log(f"[warn] grid is {ds.sizes['latitude']}x{ds.sizes['longitude']}, expected 12x12")

    # ---------------------------------------------------- physical preprocessing
    t2m = ds["t2m"].values.astype("float32") - np.float32(273.15)
    d2m = ds["d2m"].values.astype("float32") - np.float32(273.15)
    rh = 100.0 * _es(d2m) / _es(t2m)
    n_clip = int(((rh < 0) | (rh > 100)).sum())
    rh = np.clip(rh, 0.0, 100.0).astype("float32")

    tprate = ds["tprate"].values.astype("float32")
    n_neg = int((tprate < 0).sum())
    tp_h = np.clip(tprate, 0, None) * np.float32(3600.0)         # mm per hour
    ssrd_h = ds["ssrd"].values.astype("float32") / np.float32(1e6)
    strd_h = ds["strd"].values.astype("float32") / np.float32(1e6)
    ws10 = np.sqrt(ds["u10"].values.astype("float32") ** 2 + ds["v10"].values.astype("float32") ** 2)
    ws100 = np.sqrt(ds["u100"].values.astype("float32") ** 2 + ds["v100"].values.astype("float32") ** 2)
    ws750 = np.sqrt(ds["u750"].values.astype("float32") ** 2 + ds["v750"].values.astype("float32") ** 2)
    z750 = ds["z750"].values.astype("float32") / np.float32(G)

    daily_inst = {
        "t2m_mean": ("mean", t2m), "t2m_max": ("max", t2m), "t2m_min": ("min", t2m),
        "d2m_mean": ("mean", d2m),
        "rh2m_mean": ("mean", rh), "rh2m_min": ("min", rh),
        "tcc_mean": ("mean", ds["tcc"].values.astype("float32")),
        "ws10_mean": ("mean", ws10), "ws10_max": ("max", ws10),
        "ws100_mean": ("mean", ws100), "ws750_mean": ("mean", ws750),
        "z750_mean": ("mean", z750),
        "r750_mean": ("mean", ds["r750"].values.astype("float32")),
        "r750_min": ("min", ds["r750"].values.astype("float32")),
        "u750_mean": ("mean", ds["u750"].values.astype("float32")),
        "v750_mean": ("mean", ds["v750"].values.astype("float32")),
    }
    # accumulated / averaged fields describe the hour ENDING at the timestamp,
    # so they belong to the UTC day in which the interval starts
    daily_acc = {"tp_sum": ("sum", tp_h), "tp_max": ("max", tp_h),
                 "ssrd_sum": ("sum", ssrd_h), "strd_sum": ("sum", strd_h)}

    day_inst = t.normalize()
    day_acc = pd.DatetimeIndex(t - pd.Timedelta(hours=1)).normalize()

    fields, days = {}, None
    for name, (how, arr) in daily_inst.items():
        df = pd.DataFrame(arr.reshape(len(t), -1), index=day_inst)
        agg = getattr(df.groupby(level=0), how)()
        fields[name] = agg.values.astype("float32")
        days = agg.index
    for name, (how, arr) in daily_acc.items():
        df = pd.DataFrame(arr.reshape(len(t), -1), index=day_acc)
        agg = getattr(df.groupby(level=0), how)().reindex(days)
        fields[name] = np.nan_to_num(agg.values.astype("float32"), nan=0.0)
    fields["t2m_range"] = (fields["t2m_max"] - fields["t2m_min"]).astype("float32")

    nd, npt = len(days), len(lat_ref) * len(lon_ref)
    log(f"[daily] {nd} days x {npt} points x {len(fields)} fields")

    ds_daily = xr.Dataset({k: (("date", "latitude", "longitude"), v.reshape(nd, len(lat_ref), len(lon_ref)))
                           for k, v in fields.items()},
                          coords={"date": pd.DatetimeIndex(days), "latitude": lat_ref, "longitude": lon_ref})
    C.DAILY.mkdir(parents=True, exist_ok=True)
    ds_daily.to_netcdf(str(C.DAILY / "era5_daily_grid.nc"), engine="h5netcdf",
                       encoding={k: {"zlib": True, "complevel": 4} for k in fields})

    # ---------------------------------------------------------------- targets
    rows, cols = C.CENTER_ROWS, C.CENTER_COLS
    cube = lambda k: fields[k].reshape(nd, len(lat_ref), len(lon_ref))
    c4 = lambda k: cube(k)[:, rows, :][:, :, cols]
    tp4 = c4("tp_sum")
    tg = pd.DataFrame({
        "date": pd.DatetimeIndex(days),
        "Tmax": c4("t2m_max").mean(axis=(1, 2)),
        "Tmin": c4("t2m_min").mean(axis=(1, 2)),
        "Humidity": c4("rh2m_mean").mean(axis=(1, 2)),
        "Precip_center4_mean": tp4.mean(axis=(1, 2)),
        "Precip_center4_max": tp4.max(axis=(1, 2)),
    })
    tg["Rain"] = (tp4 > C.RAIN_THRESHOLD_MM).any(axis=(1, 2)).astype(int)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            tg[f"Tmax_p{i}{j}"] = cube("t2m_max")[:, r, c]
            tg[f"Tmin_p{i}{j}"] = cube("t2m_min")[:, r, c]
            tg[f"Humidity_p{i}{j}"] = cube("rh2m_mean")[:, r, c]
            tg[f"Rain_p{i}{j}"] = (cube("tp_sum")[:, r, c] > C.RAIN_THRESHOLD_MM).astype(int)

    yr = tg["date"].dt.year
    tg["split"] = np.where(yr <= C.TRAIN_END_YEAR, "train",
                           np.where(yr == C.VALIDATION_YEAR, "validation", "test"))

    C.TARGETS.mkdir(parents=True, exist_ok=True)
    tg.to_parquet(C.TARGETS / "targets_daily.parquet", index=False)

    checks = {
        "n_days": int(nd), "date_start": str(days[0].date()), "date_end": str(days[-1].date()),
        "n_grid_points": int(npt), "n_daily_fields": len(fields),
        "duplicate_hourly_timestamps": dup, "hourly_gaps": gaps,
        "missing_values_hourly": {k: int(np.isnan(ds[k].values).sum()) for k in ds.data_vars},
        "rh_values_clipped_to_0_100": n_clip,
        "negative_tprate_values_clipped": n_neg,
        "Tmax_below_Tmin": int((tg["Tmax"] < tg["Tmin"]).sum()),
        "humidity_out_of_range": int(((tg["Humidity"] < 0) | (tg["Humidity"] > 100)).sum()),
        "negative_daily_precip": int((tg["Precip_center4_mean"] < 0).sum()),
        "rainy_days": int(tg["Rain"].sum()), "rain_prevalence": float(tg["Rain"].mean()),
        "split_counts": tg["split"].value_counts().to_dict(),
        "target_stats": {c: {"mean": float(tg[c].mean()), "std": float(tg[c].std()),
                             "min": float(tg[c].min()), "max": float(tg[c].max())}
                         for c in ["Tmax", "Tmin", "Humidity", "Rain"]},
    }
    with open(C.PROCESSED / "data_check.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=2)
    log(f"[check] missing values in hourly panel: "
        f"{sum(checks['missing_values_hourly'].values())}; rainy days {checks['rainy_days']}/{nd}")
    log("[daily] saved daily grid and targets")
    return checks


# --------------------------------------------------------------------------- 3
def build_features(log=print):
    """Stage 3: rolling-window design matrices for every T."""
    ds = xr.open_dataset(C.DAILY / "era5_daily_grid.nc", engine="h5netcdf")
    fields = list(ds.data_vars)
    rows, cols = C.CENTER_ROWS, C.CENTER_COLS
    D = ds.sizes["date"]
    log(f"[features] {D} days, {len(fields)} daily fields")

    S = np.empty((D, len(fields), len(STATS)), dtype="float32")
    for i, f in enumerate(fields):
        a = ds[f].values
        flat = a.reshape(D, -1)
        S[:, i, 0] = flat.mean(1)
        S[:, i, 1] = flat.std(1)
        S[:, i, 2] = flat.min(1)
        S[:, i, 3] = flat.max(1)
        S[:, i, 4] = a[:, rows, :][:, :, cols].mean(axis=(1, 2))

    dates = pd.DatetimeIndex(ds.date.values)
    tg = pd.read_parquet(C.TARGETS / "targets_daily.parquet").set_index("date").reindex(dates)
    if not tg[C.TARGETS_LIST].notna().all().all():
        raise SystemExit("target table has gaps")

    names = [f"{f}_{s}" for f in fields for s in STATS]
    doy = dates.day_of_year.values
    lat_c = float(np.mean(ds.latitude.values[rows]))
    lon_c = float(np.mean(ds.longitude.values[cols]))
    C.FEATURES.mkdir(parents=True, exist_ok=True)

    summary = {}
    for T in C.WINDOWS:
        n = D - T
        blocks, colnames = [], []
        for j in range(T):
            idx = np.arange(n) + (T - 1) - j
            blocks.append(S[idx].reshape(n, -1))
            colnames += [f"{nm}_lag{j + 1}" for nm in names]
        X = np.concatenate(blocks, axis=1).astype("float32")
        tgt_idx = np.arange(n) + T
        df = pd.DataFrame(X, columns=colnames)
        for c in C.TARGETS_LIST:
            df[c] = tg[c].values[tgt_idx]
        df["date"] = dates[tgt_idx]
        d = dates[tgt_idx]
        df["doy_sin"] = np.sin(2 * np.pi * d.day_of_year.values / 365.25)
        df["doy_cos"] = np.cos(2 * np.pi * d.day_of_year.values / 365.25)
        df["month"] = d.month.values
        df["latitude"] = np.float32(lat_c)
        df["longitude"] = np.float32(lon_c)
        df["split"] = np.where(d.year <= C.TRAIN_END_YEAR, "train",
                               np.where(d.year == C.VALIDATION_YEAR, "validation", "test"))
        df.to_parquet(C.FEATURES / f"daily_features_T{T}.parquet", index=False)
        summary[T] = {"n_samples": int(n), "n_features": int(df.shape[1]),
                      "split_counts": {k: int(v) for k, v in df["split"].value_counts().items()}}
        log(f"           T={T:2d}: {n} samples x {df.shape[1]} columns, {summary[T]['split_counts']}")
    with open(C.FEATURES / "features_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def build_all(force=False, log=print):
    """Run the stages whose outputs are missing.

    The daily grid ships with the package, so a first training run only has to
    rebuild the rolling-window tables (about half a minute).  Deleting
    data/processed/daily/ forces a full re-decode of the fourteen GRIB files.
    """
    C.ensure_dirs()
    if force or not (C.DAILY / "era5_daily_grid.nc").exists():
        if force or not list(C.HOURLY.glob("era5_*_low.nc")):
            decode_all(force=force, log=log)
        build_daily(log=log)
    missing = [T for T in C.WINDOWS if not (C.FEATURES / f"daily_features_T{T}.parquet").exists()]
    if force or missing:
        build_features(log=log)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="build the dataset from the raw GRIB files")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    build_all(force=a.force)
    print(f"done in {time.time() - t0:.0f} s")
