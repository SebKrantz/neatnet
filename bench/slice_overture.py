#!/usr/bin/env python3
"""
Cut a bbox slice out of the CPFlow Overture edge tables.

`all_edges_new.parquet` (endpoint coordinates, no geometry) and
`split_segments.parquet` (WKB geometry) are row-aligned -- verified by
comparing the `id` column of several row groups -- so the cheap coordinate
columns can drive the row mask and only the matching row groups of the big
geometry file need to be touched.

Usage:
    python bench/slice_overture.py --bbox 5.8 50.3 9.5 52.5 --mode road \
        --out bench/data/nrw_road.parquet
"""

import argparse
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import shapely

CPFLOW = Path("/Users/sebastiankrantz/Documents/CPCS/GlobalFreightModel")
COORDS = CPFLOW / "map_data/overture/all_edges_new.parquet"
GEOMS = CPFLOW / "map_data/overture/split_segments.parquet"


def slice_bbox(minx, miny, maxx, maxy, mode=None):
    coords = pq.ParquetFile(COORDS)
    geoms = pq.ParquetFile(GEOMS)
    assert coords.num_row_groups == geoms.num_row_groups

    frames = []
    n_scanned = 0
    for rg in range(coords.num_row_groups):
        t = coords.read_row_group(rg, columns=["mode", "FX", "FY", "TX", "TY"])
        fx = t.column("FX").to_numpy()
        fy = t.column("FY").to_numpy()
        tx = t.column("TX").to_numpy()
        ty = t.column("TY").to_numpy()
        # edge bbox overlaps query bbox
        keep = (
            (np.minimum(fx, tx) <= maxx)
            & (np.maximum(fx, tx) >= minx)
            & (np.minimum(fy, ty) <= maxy)
            & (np.maximum(fy, ty) >= miny)
        )
        if mode is not None:
            keep &= np.asarray(t.column("mode").to_pylist()) == mode
        n_scanned += len(keep)
        if not keep.any():
            continue
        g = geoms.read_row_group(rg)
        idx = np.flatnonzero(keep)
        g = g.take(idx)
        df = g.to_pandas()
        frames.append(
            gpd.GeoDataFrame(
                df.drop(columns=["geometry"]),
                geometry=shapely.from_wkb(df["geometry"].values),
                crs="EPSG:4326",
            )
        )
    import pandas as pd

    out = (
        gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
        if frames
        else gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    )
    return out, n_scanned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", nargs=4, type=float, required=True,
                    metavar=("MINX", "MINY", "MAXX", "MAXY"))
    ap.add_argument("--mode", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    gdf, n = slice_bbox(*a.bbox, mode=a.mode)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(a.out)
    print(f"{len(gdf):,} edges of {n:,} scanned -> {a.out}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
