#!/usr/bin/env python3
"""
Instrument `geometry.voronoi_skeleton` to size up its inner work.

Records, per call: number of densified points fed to Qhull, number of Voronoi
ridges, number of unique line pairs, and the wall time split between the Qhull
call and the ridge-selection loop. The loop masks the full ridge array once per
unique pair, so `pairs * ridges` is the quantity that should predict cost.

Usage:
    python bench/micro_voronoi.py bench/data/koeln_road.parquet --crs EPSG:25832
"""

import argparse
import time

import geopandas as gpd
import numpy as np

CALLS = []


def instrument():
    import neatnet.artifacts as A
    import neatnet.geometry as G

    orig = G.voronoi_skeleton
    from scipy import spatial

    orig_voronoi = spatial.Voronoi
    state = {"qhull_t": 0.0, "npts": 0, "nridges": 0}

    def timed_voronoi(points, *a, **kw):
        t0 = time.time()
        v = orig_voronoi(points, *a, **kw)
        state["qhull_t"] = time.time() - t0
        state["npts"] = len(points)
        state["nridges"] = len(v.ridge_points)
        return v

    def wrapper(*a, **kw):
        state.update(qhull_t=0.0, npts=0, nridges=0)
        G.spatial.Voronoi = timed_voronoi
        t0 = time.time()
        try:
            return orig(*a, **kw)
        finally:
            CALLS.append(
                (state["npts"], state["nridges"], time.time() - t0, state["qhull_t"])
            )

    G.voronoi_skeleton = wrapper
    A.voronoi_skeleton = wrapper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slice")
    ap.add_argument("--crs", default="EPSG:25832")
    ap.add_argument("--max-segment-length", type=float, default=1.0)
    a = ap.parse_args()

    instrument()
    import neatnet

    gdf = gpd.read_parquet(a.slice).to_crs(a.crs)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)

    t0 = time.time()
    out = neatnet.neatify(gdf, max_segment_length=a.max_segment_length)
    total = time.time() - t0

    arr = np.array(CALLS)  # npts, nridges, total_t, qhull_t
    print(f"\nin={len(gdf):,} out={len(out):,} total={total:.1f}s "
          f"max_segment_length={a.max_segment_length}")
    print(f"voronoi_skeleton calls: {len(arr):,}")
    if len(arr):
        print(f"  time in voronoi_skeleton : {arr[:, 2].sum():7.1f}s "
              f"({100 * arr[:, 2].sum() / total:.0f}% of total)")
        print(f"  of which Qhull           : {arr[:, 3].sum():7.1f}s")
        print(f"  ridge-loop (remainder)   : {(arr[:, 2] - arr[:, 3]).sum():7.1f}s")
        for q in (50, 90, 99, 100):
            print(f"  p{q:<3} points={np.percentile(arr[:, 0], q):>10,.0f} "
                  f"ridges={np.percentile(arr[:, 1], q):>10,.0f} "
                  f"sec={np.percentile(arr[:, 2], q):>7.2f}")
        print(f"  total densified points fed to Qhull: {arr[:, 0].sum():,.0f}")


if __name__ == "__main__":
    main()
