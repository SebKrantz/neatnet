#!/usr/bin/env python3
"""
Compare two neatify outputs.

Two kinds of comparison, because two kinds of question get asked:

* **Structure** -- edges, nodes, connected components, total length. This is
  what matters downstream, and it is comparable across coordinate systems.
* **Agreement** -- how much of each network's length lies within a tolerance of
  the other. Runs that differ only in projection or in tile decomposition
  produce different coordinates for the same road, so an exact geometry
  comparison says "100% different" while the networks are in fact the same.
  Exact multiset equality is still reported when both inputs share a CRS, since
  for behaviour-preserving refactors that is the strongest possible check.

Usage:
    python bench/compare.py A.parquet B.parquet [--tolerance 10]
"""

import argparse
import hashlib
from collections import Counter

import geopandas as gpd
import numpy as np
import shapely
from scipy.sparse import coo_matrix, csgraph

METRIC = "EPSG:6933"  # equal-area cylindrical, metres, global coverage


def to_metric(gdf):
    if gdf.crs is None:
        return gdf
    return gdf.to_crs(METRIC)


def describe(gdf, label):
    g = to_metric(gdf)
    geom = g.geometry.values
    coords = shapely.get_coordinates(
        np.concatenate([shapely.get_point(geom, 0), shapely.get_point(geom, -1)])
    )
    nodes, inv = np.unique(coords.round(3), axis=0, return_inverse=True)
    n = len(geom)
    inv = inv.ravel()
    m = coo_matrix(
        (np.ones(n), (inv[:n], inv[n:])), shape=(len(nodes), len(nodes))
    )
    ncomp = csgraph.connected_components(m, directed=False)[0]
    km = shapely.length(geom).sum() / 1000
    print(f"{label:<30} edges={n:>9,} nodes={len(nodes):>9,} "
          f"comps={ncomp:>7,} km={km:>11,.1f}")
    return g, km


def agreement(a, b, tolerance):
    """Share of `a`'s length lying within `tolerance` metres of `b`."""
    buf = shapely.union_all(shapely.buffer(b.geometry.values, tolerance))
    inside = shapely.intersection(a.geometry.values, buf)
    return shapely.length(inside).sum() / max(shapely.length(a.geometry.values).sum(), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tolerance", type=float, default=10.0,
                    help="metres; how far apart two renderings of the same road "
                         "may be and still count as agreeing")
    ap.add_argument("--no-agreement", action="store_true")
    args = ap.parse_args()

    ga = gpd.read_parquet(args.a)
    gb = gpd.read_parquet(args.b)
    ma, km_a = describe(ga, "A " + args.a.split("/")[-1])
    mb, km_b = describe(gb, "B " + args.b.split("/")[-1])
    print(f"{'length delta':<30} {100 * (km_b - km_a) / max(km_a, 1e-9):+.2f}%")

    if ga.crs == gb.crs:
        ca = Counter(hashlib.md5(w).hexdigest()
                     for w in shapely.to_wkb(shapely.normalize(ga.geometry.values)))
        cb = Counter(hashlib.md5(w).hexdigest()
                     for w in shapely.to_wkb(shapely.normalize(gb.geometry.values)))
        if ca == cb:
            print("\nIDENTICAL geometry multisets")
            return 0
        only_a, only_b = sum((ca - cb).values()), sum((cb - ca).values())
        print(f"exact-match: {only_a:,} only in A, {only_b:,} only in B")

    if not args.no_agreement:
        ab = agreement(ma, mb, args.tolerance)
        ba = agreement(mb, ma, args.tolerance)
        print(f"\nwithin {args.tolerance:g} m: "
              f"{100 * ab:.2f}% of A's length is covered by B, "
              f"{100 * ba:.2f}% of B's by A")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
