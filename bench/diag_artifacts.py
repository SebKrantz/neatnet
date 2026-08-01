#!/usr/bin/env python3
"""
Report what `get_artifacts()` actually finds on a slice: the detected FAI
threshold, artifact count/area, and -- critically -- the size distribution of
the rook-contiguity clusters that `neatify_clusters()` will process as single
units. One oversized cluster is enough to blow up Voronoi skeletonisation.

Usage:
    python bench/diag_artifacts.py bench/data/koeln_road.parquet --crs EPSG:25832
"""

import argparse
import warnings

import geopandas as gpd
import numpy as np
from libpysal import graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slice")
    ap.add_argument("--crs", default="EPSG:25832")
    ap.add_argument("--threshold", type=float, default=None)
    a = ap.parse_args()

    from neatnet.artifacts import get_artifacts
    from neatnet.nodes import consolidate_nodes, fix_topology

    gdf = gpd.read_parquet(a.slice).to_crs(a.crs)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)
    print(f"input edges: {len(gdf):,}")

    streets = fix_topology(gdf, eps=1e-4)
    streets = consolidate_nodes(streets, tolerance=2.1)
    print(f"after fix_topology + consolidate_nodes: {len(streets):,}")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        artifacts, threshold = get_artifacts(streets, threshold=a.threshold,
                                             threshold_fallback=7)
        for x in w:
            print(f"  WARN: {str(x.message)[:110]}")
    print(f"threshold used: {threshold}")
    print(f"artifacts: {len(artifacts):,}")
    if artifacts.empty:
        return
    ar = artifacts.area.values
    print(f"artifact area m2: median={np.median(ar):,.0f} "
          f"p90={np.percentile(ar, 90):,.0f} max={ar.max():,.0f}")

    rook = graph.Graph.build_contiguity(artifacts, rook=True)
    comp = rook.component_labels
    sizes = np.bincount(np.asarray(comp))
    print(f"rook clusters: {len(sizes):,}")
    print(f"  singles={np.sum(sizes == 1):,} pairs={np.sum(sizes == 2):,} "
          f"clusters>2={np.sum(sizes > 2):,}")
    print(f"  cluster size: median={np.median(sizes):.0f} "
          f"p99={np.percentile(sizes, 99):.0f} max={sizes.max():,}")

    # geometry of the biggest cluster -- this is what Voronoi has to chew through
    big = int(np.argmax(sizes))
    sel = artifacts[np.asarray(comp) == big]
    geom = sel.union_all()
    b = geom.bounds
    print(f"largest cluster: {sizes.max():,} artifacts, "
          f"area={geom.area / 1e6:,.1f} km2, "
          f"extent={(b[2] - b[0]) / 1000:,.1f} x {(b[3] - b[1]) / 1000:,.1f} km")
    # how much linework would be densified at 1 m
    edges = streets.iloc[streets.sindex.query(geom, predicate="intersects")]
    print(f"  streets intersecting it: {len(edges):,}, "
          f"total length={edges.length.sum() / 1000:,.0f} km "
          f"-> ~{edges.length.sum():,.0f} densified points at 1 m")


if __name__ == "__main__":
    main()
