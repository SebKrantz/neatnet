#!/usr/bin/env python3
"""
Micro-benchmark for `nodes.split()` scaling.

`split()` loops over split points and rebuilds the whole frame with
`pd.concat` on every point that lands on an edge, so cost grows with
(n_points x n_edges). This measures that curve directly on real data.

Usage:
    python bench/micro_split.py bench/data/nrw_road.parquet --crs EPSG:25832
"""

import argparse
import time

import geopandas as gpd
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slice")
    ap.add_argument("--crs", default="EPSG:25832")
    a = ap.parse_args()

    from neatnet.nodes import _identify_degree_mismatch, split

    gdf = gpd.read_parquet(a.slice).to_crs(a.crs)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)
    gdf = gdf[~gdf.geometry.normalize().duplicated()].copy().reset_index(drop=True)
    print(f"edges: {len(gdf):,}")

    t0 = time.time()
    pts = _identify_degree_mismatch(gdf, {"predicate": "dwithin", "distance": 1e-4})
    print(f"degree-mismatch points: {len(pts):,}  ({time.time() - t0:.1f}s)")

    for n_edges in (5_000, 20_000, 60_000, len(gdf)):
        sub = gdf.iloc[:n_edges]
        p = _identify_degree_mismatch(sub, {"predicate": "dwithin", "distance": 1e-4})
        # cap points so the smaller frames are comparable
        for n_pts in (200, 1000):
            if len(p) < n_pts:
                continue
            pp = p.iloc[:n_pts]
            t0 = time.time()
            split(pp, sub, sub.crs)
            print(f"  edges={n_edges:>7,} points={n_pts:>5,} "
                  f"split={time.time() - t0:>7.2f}s")


if __name__ == "__main__":
    main()
