#!/usr/bin/env python3
"""
Run neatify() on a slice and report wall time + peak RSS.

Reports peak resident set size sampled from a background thread (the process
high-water mark from `resource` only ratchets up, which hides *when* the peak
happened; the sampler gives a coarse timeline).

Usage:
    python bench/run_neatify.py bench/data/nrw_road.parquet --crs EPSG:25832 \
        --out bench/out/nrw_road_neat.parquet
"""

import argparse
import threading
import time
from pathlib import Path

import geopandas as gpd
import psutil


class RSSSampler(threading.Thread):
    """Sample this process' RSS (plus children) every `interval` seconds."""

    def __init__(self, interval=0.25):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = 0
        self.trace = []
        self._stop = threading.Event()
        self._proc = psutil.Process()

    def run(self):
        t0 = time.time()
        while not self._stop.is_set():
            try:
                rss = self._proc.memory_info().rss
                for c in self._proc.children(recursive=True):
                    try:
                        rss += c.memory_info().rss
                    except psutil.Error:
                        pass
            except psutil.Error:
                break
            self.peak = max(self.peak, rss)
            self.trace.append((time.time() - t0, rss))
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        self.join(timeout=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slice")
    ap.add_argument("--crs", default="EPSG:25832")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="only use the first N edges (for scaling curves)")
    ap.add_argument("--chunked", action="store_true",
                    help="use neatify_chunked instead of neatify")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--tile-target", type=int, default=150_000)
    ap.add_argument("--halo", type=float, default=2_000)
    ap.add_argument("--label", default="")
    ap.add_argument("--voronoi-budget", default=None,
                    help="int, or 'none' to disable the densification cap")
    ap.add_argument("--preserve-attrs", default=None,
                    help="'1' for whole-row inheritance, or a key column name "
                         "(e.g. 'class') to allow same-class gap filling")
    a = ap.parse_args()

    import neatnet
    import neatnet.geometry

    if a.voronoi_budget is not None:
        budget = None if a.voronoi_budget.lower() == "none" else int(a.voronoi_budget)
        neatnet.geometry.set_voronoi_point_budget(budget)

    gdf = gpd.read_parquet(a.slice)
    if a.limit:
        gdf = gdf.iloc[: a.limit].copy()
    # chunked mode projects each tile itself and requires geographic input
    gdf = gdf.to_crs("EPSG:4326" if a.chunked else a.crs)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)

    preserve = a.preserve_attrs
    if preserve is not None:
        preserve = True if preserve in ("1", "true", "True") else preserve

    sampler = RSSSampler()
    sampler.start()
    t0 = time.time()
    if a.chunked:
        out = neatnet.neatify_chunked(
            gdf, tile_target=a.tile_target, n_jobs=a.n_jobs, halo=a.halo,
            verbose=True, **({"preserve_attrs": preserve} if preserve else {}),
        )
    else:
        out = neatnet.neatify(gdf, **({"preserve_attrs": preserve} if preserve else {}))
    dt = time.time() - t0
    sampler.stop()

    print(
        f"RESULT label={a.label or Path(a.slice).stem} in={len(gdf)} out={len(out)} "
        f"seconds={dt:.1f} peak_rss_gb={sampler.peak / 1e9:.2f}"
    )
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(a.out)


if __name__ == "__main__":
    main()
