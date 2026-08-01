#!/usr/bin/env python3
"""
Stage-level profile of neatify(): cumulative wall time, call count and RSS
delta per internal function.

Monkeypatches the functions *at their point of use* (neatnet.simplify and
neatnet.nodes both hold their own references), so the numbers reflect what
actually runs rather than what the module defines.

Usage:
    python bench/profile_stages.py bench/data/nrw_road.parquet --crs EPSG:25832
"""

import argparse
import time
from collections import defaultdict

import geopandas as gpd
import psutil

STATS = defaultdict(lambda: {"n": 0, "t": 0.0, "rss_peak": 0})
_PROC = psutil.Process()
_DEPTH = [0]


def _wrap(name, fn):
    def inner(*a, **kw):
        # only time the outermost invocation of a recursive/nested stage
        top = _DEPTH[0] == 0
        _DEPTH[0] += 1
        t0 = time.time()
        try:
            return fn(*a, **kw)
        finally:
            _DEPTH[0] -= 1
            dt = time.time() - t0
            s = STATS[name]
            s["n"] += 1
            s["t"] += dt
            s["rss_peak"] = max(s["rss_peak"], _PROC.memory_info().rss)
            del top

    inner.__name__ = getattr(fn, "__name__", name)
    return inner


def instrument():
    import neatnet.artifacts as A
    import neatnet.continuity as C
    import neatnet.nodes as N
    import neatnet.simplify as S

    targets = [
        (S, "fix_topology"), (S, "consolidate_nodes"), (S, "get_artifacts"),
        (S, "neatify_loop"), (S, "neatify_singletons"), (S, "neatify_pairs"),
        (S, "neatify_clusters"), (S, "induce_nodes"), (S, "continuity"),
        (S, "remove_interstitial_nodes"), (S, "split"),
        (N, "remove_interstitial_nodes"), (N, "get_components"),
        (N, "isolate_bowtie_nodes"), (N, "split"), (N, "induce_nodes"),
        (N, "_identify_degree_mismatch"),
        (A, "get_artifacts"), (A, "FaceArtifacts"), (A, "weld_edges"),
        (C, "continuity"),
    ]
    for mod, attr in targets:
        if hasattr(mod, attr):
            setattr(mod, attr, _wrap(f"{mod.__name__.split('.')[-1]}.{attr}",
                                     getattr(mod, attr)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slice")
    ap.add_argument("--crs", default="EPSG:25832")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    instrument()
    import neatnet

    gdf = gpd.read_parquet(a.slice)
    if a.limit:
        gdf = gdf.iloc[: a.limit].copy()
    gdf = gdf.to_crs(a.crs)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)

    t0 = time.time()
    out = neatnet.neatify(gdf)
    total = time.time() - t0

    print(f"\nin={len(gdf):,} out={len(out):,} total={total:.1f}s")
    print(f"{'stage':<42} {'calls':>8} {'sec':>9} {'%':>6} {'rss_gb':>8}")
    for name, s in sorted(STATS.items(), key=lambda kv: -kv[1]["t"]):
        print(f"{name:<42} {s['n']:>8,} {s['t']:>9.1f} "
              f"{100 * s['t'] / total:>5.1f}% {s['rss_peak'] / 1e9:>8.2f}")


if __name__ == "__main__":
    main()
