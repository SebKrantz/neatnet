#!/usr/bin/env python3
"""
Render before/after linework for a bbox, for visual QA of a neatify run.

Usage:
    python bench/render.py --before bench/data/olpe_road.parquet \
        --after bench/out/olpe_neat.parquet --crs EPSG:25832 \
        --bbox 7.86 51.02 7.93 51.07 --out bench/out/olpe.png
"""

import argparse

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shapely


def load(path, crs, bbox):
    g = gpd.read_parquet(path)
    if g.crs is None:
        g = g.set_crs(crs)
    g = g.to_crs("EPSG:4326")
    if bbox:
        g = g[g.intersects(shapely.box(*bbox))]
    return g.to_crs(crs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--crs", default="EPSG:25832")
    ap.add_argument("--bbox", nargs=4, type=float, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--titles", nargs=2, default=["before", "after"])
    a = ap.parse_args()

    b = load(a.before, a.crs, a.bbox)
    c = load(a.after, a.crs, a.bbox)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor="white")
    for ax, g, t in zip(axes, (b, c), a.titles, strict=True):
        if len(g):
            g.plot(ax=ax, linewidth=0.8, color="#1a1a1a")
            # draw endpoints so junction structure is visible
            pts = shapely.points(
                shapely.get_coordinates(
                    shapely.get_point(g.geometry.values, 0)
                )
            )
            gpd.GeoSeries(pts, crs=g.crs).plot(ax=ax, color="#d62728", markersize=6)
            pts2 = shapely.points(
                shapely.get_coordinates(
                    shapely.get_point(g.geometry.values, -1)
                )
            )
            gpd.GeoSeries(pts2, crs=g.crs).plot(ax=ax, color="#d62728", markersize=6)
        ax.set_title(f"{t}  ({len(g):,} edges)", fontsize=13)
        ax.set_aspect("equal")
        ax.axis("off")
    if a.bbox and len(b):
        for ax in axes:
            ax.set_xlim(*axes[0].get_xlim() if False else ax.get_xlim())
    # share extent from the "before" panel
    xlim, ylim = axes[0].get_xlim(), axes[0].get_ylim()
    axes[1].set_xlim(xlim)
    axes[1].set_ylim(ylim)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130, bbox_inches="tight")
    print(f"wrote {a.out}  before={len(b):,} after={len(c):,}")


if __name__ == "__main__":
    main()
