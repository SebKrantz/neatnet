#!/usr/bin/env python3
"""
Check the vectorised `nodes.split()` against the original point-by-point one.

The original is reconstructed here from the pre-patch source so both can run in
the same process on the same input. Rail is the case that matters: it is
mis-noded, so `induce_nodes` finds thousands of points to split on, where a road
extract finds none.

Usage:
    python bench/test_split.py bench/data/germany_rail.parquet --crs EPSG:25832
"""

import argparse
import hashlib
import time
from collections import Counter

import geopandas as gpd
import pandas as pd
import shapely

from neatnet.nodes import _fill_attrs, _identify_degree_mismatch, _snap_n_split
from neatnet.nodes import split as split_new


def split_original(split_points, cleaned_streets, crs, *, eps=1e-4):
    """Verbatim pre-patch implementation (neatnet 0.1.6 / upstream 227fedb)."""
    split_points = gpd.GeoSeries(split_points, crs=crs)
    for split in split_points.drop_duplicates():
        ix = cleaned_streets.sindex.query(split, predicate="dwithin", distance=eps)
        row = cleaned_streets.iloc[ix]
        edge = row.geometry
        if edge.shape[0] == 1:
            row = row.iloc[0]
            lines_split = _snap_n_split(edge.item(), split, eps)
            if lines_split.shape[0] > 1:
                gdf_split = gpd.GeoDataFrame(geometry=lines_split, crs=crs)
                gdf_split = _fill_attrs(gdf_split, row)
                gdf_split["_status"] = "changed"
                cleaned_streets = pd.concat(
                    [cleaned_streets.drop(edge.index[0]), gdf_split], ignore_index=True
                )
        elif edge.shape[0] > 1:
            to_be_dropped, to_be_added = [], []
            for i, e in edge.items():
                lines_split = _snap_n_split(e, split, eps)
                if lines_split.shape[0] > 1:
                    to_be_dropped.append(i)
                    to_be_added.append(lines_split)
            if to_be_added:
                gdf_split = pd.DataFrame(
                    {"geometry": to_be_added, "_orig": to_be_dropped}
                ).explode("geometry")
                gdf_split = pd.concat(
                    [
                        gdf_split.drop(columns="_orig").reset_index(drop=True),
                        row.drop(columns="geometry")
                        .loc[gdf_split["_orig"]]
                        .reset_index(drop=True),
                    ],
                    axis=1,
                )
                gdf_split["_status"] = "changed"
                cleaned_streets = pd.concat(
                    [cleaned_streets.drop(to_be_dropped), gdf_split], ignore_index=True
                )
                cleaned_streets = gpd.GeoDataFrame(
                    cleaned_streets, geometry="geometry", crs=crs
                )
    return cleaned_streets.reset_index(drop=True)


def fingerprint(gdf):
    return Counter(
        hashlib.md5(w).hexdigest()
        for w in shapely.to_wkb(shapely.normalize(gdf.geometry.values))
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slice")
    ap.add_argument("--crs", default="EPSG:25832")
    ap.add_argument("--sizes", nargs="*", type=int,
                    default=[5_000, 20_000, 60_000])
    a = ap.parse_args()

    base = gpd.read_parquet(a.slice).to_crs(a.crs)
    base = base[base.geometry.notna() & ~base.geometry.is_empty].reset_index(drop=True)
    base = base[~base.geometry.normalize().duplicated()].copy().reset_index(drop=True)

    print(f"{'edges':>9} {'points':>8} {'original':>10} {'vectorised':>11} "
          f"{'speedup':>8}  identical")
    for n in a.sizes:
        sub = base.iloc[:n].copy().reset_index(drop=True)
        pts = _identify_degree_mismatch(sub, {"predicate": "dwithin",
                                              "distance": 1e-4})
        if pts.empty:
            print(f"{len(sub):>9,} {0:>8} -- no split points --")
            continue

        t0 = time.time()
        old = split_original(pts, sub.copy(), sub.crs)
        t_old = time.time() - t0

        t0 = time.time()
        new = split_new(pts, sub.copy(), sub.crs)
        t_new = time.time() - t0

        same = fingerprint(old) == fingerprint(new)
        print(f"{len(sub):>9,} {len(pts):>8,} {t_old:>9.2f}s {t_new:>10.2f}s "
              f"{t_old / max(t_new, 1e-9):>7.1f}x  "
              f"{'YES' if same else 'NO'} ({len(old):,} vs {len(new):,} rows)")


if __name__ == "__main__":
    main()
