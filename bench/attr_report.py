#!/usr/bin/env python3
"""
Report how well a neatify() run preserved edge attributes.

Compares an output against its input on the things a routing model actually
consumes: how much length carries no class at all, how the length is
distributed over classes, and whether the speed on an edge still matches the
class it claims. That last one is the sneaky failure -- per-column ``"first"``
aggregation can take ``class`` from one contributing edge and
``speed_max_kmh`` from another, so an edge ends up labelled motorway while
carrying a residential speed.

Usage:
    python bench/attr_report.py --in bench/data/koeln_road.parquet \
        --out bench/out/koeln_stock.parquet --crs EPSG:25832 --label stock
"""

import argparse

import geopandas as gpd
import numpy as np
import pandas as pd

ATTRS = ["class", "subclass", "speed_max_kmh", "surface"]

# CPFlow's edge_speed(): per-edge speed where present, else a class default,
# else the mode default. This is what actually drives travel time, so it is
# the metric that decides whether an attribute fix matters downstream.
# Kept in sync with SPEED_DEFAULTS in code/simplify_final_raw.R.
SPEED_DEFAULTS = {
    "motorway": 90, "trunk": 70, "primary": 50, "secondary": 40,
    "standard_gauge": 40, "narrow_gauge": 30, "broad_gauge": 40,
}
MODE_DEFAULT = {"road": 50, "rail": 40}


def effective_speed(gdf):
    """Reproduce ``edge_speed()`` so travel time can be compared like-for-like."""
    spd = (
        gdf["speed_max_kmh"].values.astype(float)
        if "speed_max_kmh" in gdf
        else np.full(len(gdf), np.nan)
    )
    spd = np.where(np.isnan(spd) | (spd <= 0), np.nan, spd)
    cls = gdf["class"].values if "class" in gdf else np.full(len(gdf), None)
    fallback = np.array([SPEED_DEFAULTS.get(c, np.nan) for c in cls], dtype=float)
    spd = np.where(np.isnan(spd), fallback, spd)
    mode = gdf["mode"].values if "mode" in gdf else np.full(len(gdf), "road")
    mode_spd = np.array([MODE_DEFAULT.get(m, 20) for m in mode], dtype=float)
    return np.where(np.isnan(spd), mode_spd, spd)


def _km(gdf, crs):
    return gdf.to_crs(crs).geometry.length.values / 1000.0


def summarize(gdf, crs, label):
    km = _km(gdf, crs)
    total = km.sum()
    out = {"label": label, "edges": len(gdf), "km": total}

    cls = gdf["class"] if "class" in gdf else pd.Series(index=gdf.index, dtype=object)
    null = cls.isna().values
    out["null_class_pct"] = 100 * null.mean() if len(gdf) else np.nan
    out["null_class_km"] = km[null].sum()

    spd = gdf["speed_max_kmh"].values.astype(float) if "speed_max_kmh" in gdf else None
    if spd is not None:
        ok = ~np.isnan(spd)
        out["null_speed_pct"] = 100 * (~ok).mean()
        out["mean_speed_kmh"] = (
            np.average(spd[ok], weights=km[ok]) if ok.any() else np.nan
        )

    eff = effective_speed(gdf)
    # network effective speed = total km / total hours (length-weighted harmonic
    # mean); an arithmetic mean would not preserve travel time
    out["eff_speed_kmh"] = total / (km / eff).sum()
    out["hours"] = (km / eff).sum()

    by_class = (
        pd.DataFrame({"class": cls.values, "km": km, "speed": spd})
        .groupby("class", dropna=False)
        .agg(km=("km", "sum"), speed=("speed", "mean"))
    )
    return out, by_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="outp", required=True, action="append")
    ap.add_argument("--label", action="append", default=None)
    ap.add_argument("--crs", default="EPSG:25832")
    a = ap.parse_args()

    labels = a.label or [f"run{i}" for i in range(len(a.outp))]

    rows, tables = [], {}
    src = gpd.read_parquet(a.inp)
    r, t = summarize(src, a.crs, "INPUT")
    rows.append(r)
    tables["INPUT"] = t

    for path, lab in zip(a.outp, labels, strict=False):
        g = gpd.read_parquet(path)
        r, t = summarize(g, a.crs, lab)
        rows.append(r)
        tables[lab] = t

    summary = pd.DataFrame(rows).set_index("label")
    pd.set_option("display.width", 200)
    print("\n=== summary ===")
    print(summary.round(2).to_string())

    print("\n=== km by class ===")
    km = pd.DataFrame({k: v["km"] for k, v in tables.items()}).fillna(0)
    print(km.round(0).to_string())

    print("\n=== mean speed_max_kmh by class ===")
    sp = pd.DataFrame({k: v["speed"] for k, v in tables.items()})
    print(sp.round(1).to_string())


if __name__ == "__main__":
    main()
