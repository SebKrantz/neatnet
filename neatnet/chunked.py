"""
Partitioned execution of :func:`neatnet.neatify` for networks too large to
simplify in one pass.

Why this exists
---------------
``neatify`` holds the whole network, its polygonised faces, its COINS strokes
and every intermediate frame in memory at once, and the transient churn of
Voronoi skeletonisation inflates the heap far beyond the data itself. Measured
on Overture road extracts that works out at roughly 60-130 kB of peak RSS per
input edge, so a continental or global network exhausts any machine long before
it finishes -- and a single process cannot use more than one core either.

The algorithm itself, though, is *local*: face artifacts are small, and every
edit neatnet makes is confined to the neighbourhood of one. That makes the work
partitionable. This module splits the network into tiles sized by edge count,
runs the unmodified ``neatify`` on each in a separate process -- which both
parallelises the work and hands the heap back to the OS when the worker exits --
and reassembles the results.

Seams
-----
Tiling a network naively breaks it at the tile boundaries. Three things keep
that from happening here:

* **Halo.** Each tile is processed together with every edge within ``halo``
  metres of its core, so an artifact near a boundary is simplified with its full
  surroundings present, exactly as it would be in a single global pass. Only the
  core's share of the result is kept; the halo is context, then discarded.
* **A shared artifact threshold.** ``neatify`` normally derives the face-artifact
  index threshold from the distribution of face sizes it can see, which differs
  from tile to tile and would make simplification inconsistent across the map.
  The threshold is estimated once, from a sample of tiles, and passed to all.
* **A seam weld.** Whatever small disagreements remain between two tiles'
  renderings of the same boundary geometry are repaired by welding endpoints
  that land within ``seam_weld`` metres of each other across a seam.

Tiles are projected individually to a local azimuthal-equidistant CRS centred on
the tile, so neatnet's metre-based parameters mean the same thing everywhere --
which a single global projection cannot offer.
"""

import os
import shutil
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

__all__ = ["neatify_chunked", "tile_network"]

_WGS84 = "EPSG:4326"


# ---------------------------------------------------------------------------
# tiling
# ---------------------------------------------------------------------------


def tile_network(
    points: np.ndarray,
    tile_target: int = 100_000,
    max_depth: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a set of representative points into tiles of bounded population.

    Recursively halves the point set at the median of its longer axis until no
    cell holds more than ``tile_target`` points. Splitting on the median rather
    than on a fixed grid is what makes this usable globally: road density spans
    several orders of magnitude between empty desert and the Ruhr, and a regular
    grid would produce either unusably large tiles in cities or millions of empty
    ones over the ocean.

    Parameters
    ----------
    points : numpy.ndarray
        ``(n, 2)`` array of representative coordinates, one per edge.
    tile_target : int = 100_000
        Maximum number of points assigned to a single tile.
    max_depth : int = 24
        Recursion limit, a backstop against pathological inputs (e.g. many
        thousands of edges sharing one exact coordinate, which no split
        separates).

    Returns
    -------
    labels : numpy.ndarray
        Tile index for each input point.
    bounds : numpy.ndarray
        ``(n_tiles, 4)`` array of ``minx, miny, maxx, maxy`` core bounds. Tiles
        tessellate the input extent: bounds of adjacent tiles meet exactly, so
        every point falls in exactly one core.
    """

    labels = np.zeros(len(points), dtype=np.int64)
    # each entry: (indices, minx, miny, maxx, maxy, depth)
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    pad = 1e-6
    stack = [(np.arange(len(points)), lo[0] - pad, lo[1] - pad,
              hi[0] + pad, hi[1] + pad, 0)]
    bounds = []

    while stack:
        idx, minx, miny, maxx, maxy, depth = stack.pop()
        if len(idx) <= tile_target or depth >= max_depth:
            labels[idx] = len(bounds)
            bounds.append((minx, miny, maxx, maxy))
            continue
        sub = points[idx]
        axis = 0 if (maxx - minx) >= (maxy - miny) else 1
        cut = float(np.median(sub[:, axis]))
        # median can coincide with a bound when many points share a coordinate;
        # fall back to the midpoint so the split always makes progress
        lo_b, hi_b = (minx, maxx) if axis == 0 else (miny, maxy)
        if not (lo_b < cut < hi_b):
            cut = 0.5 * (lo_b + hi_b)
        left = sub[:, axis] < cut
        if left.all() or (~left).all():
            labels[idx] = len(bounds)
            bounds.append((minx, miny, maxx, maxy))
            continue
        if axis == 0:
            stack.append((idx[left], minx, miny, cut, maxy, depth + 1))
            stack.append((idx[~left], cut, miny, maxx, maxy, depth + 1))
        else:
            stack.append((idx[left], minx, miny, maxx, cut, depth + 1))
            stack.append((idx[~left], minx, cut, maxx, maxy, depth + 1))

    return labels, np.asarray(bounds, dtype=float)


def _local_crs(minx, miny, maxx, maxy):
    """Azimuthal-equidistant CRS centred on a tile.

    Distances from the tile centre are true, so neatnet's metre-based
    thresholds behave the same at the equator and at 70 degrees north. A single
    global projected CRS cannot do that: an equal-area world projection
    distorts distance by tens of percent at the extremes, which silently
    rescales every tolerance in the algorithm.
    """
    lon0 = 0.5 * (minx + maxx)
    lat0 = 0.5 * (miny + maxy)
    return (
        f"+proj=aeqd +lat_0={lat0:.8f} +lon_0={lon0:.8f} "
        "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    )


def _representative_points(geoms):
    """Midpoint of each linestring -- a cheap, always-on-the-line tile key."""
    return shapely.get_coordinates(
        shapely.line_interpolate_point(geoms, 0.5, normalized=True)
    )


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------


def _run_tile(args):
    """Simplify one tile in a worker process. Returns (tile_id, path, stats)."""
    (tile_id, shard, out_path, core, crs_def, threshold, kwargs, budget) = args

    import geopandas as gpd
    import neatnet
    import neatnet.geometry

    if budget is not None:
        neatnet.geometry.set_voronoi_point_budget(budget)

    gdf = gpd.read_parquet(shard)
    n_in = int((gdf["_core"]).sum())
    if len(gdf) < 2 or n_in == 0:
        gdf = gdf[gdf["_core"]].drop(columns=["_core"])
        gdf.to_parquet(out_path)
        return tile_id, out_path, {"in": n_in, "out": len(gdf), "skipped": True}

    projected = gdf.drop(columns=["_core"]).to_crs(crs_def)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out = neatnet.neatify(projected, artifact_threshold=threshold, **kwargs)
        except Exception as e:  # a failed tile must not take the run down
            gdf = gdf[gdf["_core"]].drop(columns=["_core"])
            gdf.to_parquet(out_path)
            return tile_id, out_path, {
                "in": n_in, "out": len(gdf), "failed": f"{type(e).__name__}: {e}"
            }

    out = out.to_crs(_WGS84)
    out = out[out.geometry.notna() & ~out.geometry.is_empty]
    out = _clip_to_core(out, core)
    out.to_parquet(out_path)
    return tile_id, out_path, {"in": n_in, "out": int(len(out))}


def _clip_to_core(out: gpd.GeoDataFrame, core) -> gpd.GeoDataFrame:
    """Cut a tile's result down to its core, dropping the halo.

    Clipping rather than selecting whole edges by, say, their midpoint is what
    makes reassembly exact. Tile cores tessellate, so every piece of linework
    inside a core is contributed by exactly one tile: no double counting where
    two tiles both simplified the same road, and no hole where the two tiles
    disagreed about which of them owned it. The price is a node wherever a road
    meets a seam, which is harmless -- it is an ordinary degree-2 node that any
    downstream chain contraction removes.
    """
    box = shapely.box(*core)
    clipped = shapely.intersection(out.geometry.values, box)
    keep = ~(shapely.is_empty(clipped) | shapely.is_missing(clipped))
    out = out[keep].copy()
    out.geometry = clipped[keep]
    # an edge leaving and re-entering the core comes back as a MultiLineString
    out = out.explode(ignore_index=True)
    return out[shapely.get_type_id(out.geometry.values) == 1]


def _estimate_threshold(shards, crs_defs, sample):
    """One face-artifact threshold for the whole run, from pooled face indices.

    Run per tile, ``FaceArtifacts`` derives its threshold from whatever face
    size distribution that tile happens to contain, so neighbouring tiles would
    simplify to different depths and the seams would show. An unpartitioned run
    reads one threshold off the distribution of *all* faces, so that is what is
    reproduced here: face artifact indices are gathered from a sample of tiles,
    pooled, and the valley located once in the combined distribution.

    Pooling the indices matters more than it sounds. Averaging per-tile
    thresholds weights a near-empty rural tile the same as the Ruhr, and each
    per-tile estimate is separately unreliable -- on small or uniform networks
    the distribution is not bimodal and no threshold is found at all. Tiles are
    sampled at a stride across the tile list rather than taken from the front,
    since tiles are generated depth-first and the first few are all neighbours.
    """
    from .artifacts import FaceArtifacts, threshold_from_index

    n = len(shards)
    picks = np.unique(np.linspace(0, n - 1, num=min(sample, n)).astype(int))

    pooled = []
    for i in picks:
        try:
            g = gpd.read_parquet(shards[i]).drop(columns=["_core"]).to_crs(crs_defs[i])
            if len(g) < 100:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fa = FaceArtifacts(g)
            if fa.polygons is not None and len(fa.polygons):
                pooled.append(fa.polygons["face_artifact_index"].to_numpy())
        except Exception:
            continue

    if not pooled:
        return None
    return threshold_from_index(np.concatenate(pooled))["threshold"]


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def neatify_chunked(
    streets: gpd.GeoDataFrame | str | os.PathLike,
    *,
    tile_target: int = 100_000,
    halo: float = 2_000,
    n_jobs: int | None = None,
    artifact_threshold: float | None = None,
    threshold_sample: int = 8,
    seam_weld: float | None = 1.0,
    node_touching: float | None = None,
    voronoi_point_budget: int | None = None,
    work_dir: str | os.PathLike | None = None,
    keep_work_dir: bool = False,
    verbose: bool = False,
    **neatify_kwargs,
) -> gpd.GeoDataFrame:
    """Simplify a large street network by tiles, in parallel, bounded in memory.

    The input must be in geographic coordinates (EPSG:4326); each tile is
    reprojected to its own local metric CRS, simplified with the unmodified
    :func:`neatnet.neatify`, and projected back.

    Parameters
    ----------
    streets : geopandas.GeoDataFrame | str | os.PathLike
        Street network in EPSG:4326, or a path to a GeoParquet file holding one.
        Attribute columns are carried through ``neatify``'s own aggregation
        (first non-null wins where edges merge). Prefer the path form for very
        large inputs: the driver then owns the only reference to the frame and
        releases it once the tiles have been written, instead of holding the
        whole network in the parent for the duration of the run.
    tile_target : int = 100_000
        Maximum number of edges in a tile core. Peak memory per worker scales
        with this, so it is the main lever for trading memory against
        parallelism: total footprint is roughly ``n_jobs`` times the per-tile
        peak.
    halo : float = 2000
        Metres of surrounding network included with each tile as context.
        Must comfortably exceed the size of the largest face artifact, or
        artifacts straddling a seam are simplified differently on each side.
    n_jobs : int | None = None
        Worker processes. Defaults to ``cpu_count() - 2``, at least 1.
    artifact_threshold : float | None = None
        Face-artifact index threshold. If ``None`` it is estimated once from
        ``threshold_sample`` tiles and reused for all of them.
    threshold_sample : int = 8
        Number of tiles sampled to estimate the shared threshold.
    seam_weld : float | None = 1.0
        Weld output endpoints that fall within this many metres of each other
        but did not end up identical, repairing small disagreements between
        adjacent tiles. ``None`` disables the repair.
    node_touching : float | None = None
        After welding, split an edge wherever another edge *ends* within this
        many metres of its interior. Welding only pairs endpoint with endpoint,
        so a road whose skeleton reaches a T-junction in the middle of another
        road still leaves the two topologically apart even though the geometry
        touches. Measured on the CPFlow global road output, 12,900 degree-1
        nodes lie within a metre of an edge of a *different* component, and
        noding them takes the component count from 39,124 to 31,329.
        ``None`` (the default) leaves the output as the tiles produced it.
    voronoi_point_budget : int | None = None
        Override :data:`neatnet.geometry.VORONOI_POINT_BUDGET` inside workers.
    work_dir : str | os.PathLike | None = None
        Directory for intermediate tile shards. A temporary directory is used
        and removed unless ``keep_work_dir`` is set.
    keep_work_dir : bool = False
        Keep the intermediate shards (useful for debugging a specific tile).
    verbose : bool = False
        Report progress per tile.
    **neatify_kwargs
        Passed through to :func:`neatnet.neatify`.

    Returns
    -------
    geopandas.GeoDataFrame
        The simplified network in EPSG:4326.
    """

    if isinstance(streets, str | os.PathLike):
        streets = gpd.read_parquet(streets)
    if streets.crs is None:
        raise ValueError("`streets` must have a CRS set (EPSG:4326 expected).")
    if not streets.crs.is_geographic:
        raise ValueError(
            "`neatify_chunked` expects geographic coordinates (EPSG:4326); "
            "each tile is projected to its own local CRS. For an already "
            "projected network that fits in memory, call `neatify` directly."
        )

    streets = streets[
        streets.geometry.notna() & ~streets.geometry.is_empty
    ].reset_index(drop=True)
    n_edges = len(streets)
    if n_edges == 0:
        return streets

    tmp = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="neatnet_tiles_"))
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "shards").mkdir(exist_ok=True)
    (tmp / "out").mkdir(exist_ok=True)

    try:
        reps = _representative_points(streets.geometry.values)
        labels, bounds = tile_network(reps, tile_target=tile_target)
        n_tiles = len(bounds)
        if verbose:
            print(f"[neatify_chunked] {n_edges:,} edges -> {n_tiles} tiles "
                  f"(target {tile_target:,}/tile)")

        # Halo in degrees. Longitude degrees shrink towards the poles, so the
        # conversion uses each tile's own latitude; without that, high-latitude
        # tiles would get a halo far narrower than requested.
        deg_lat = halo / 111_320.0
        shards, crs_defs, cores = [], [], []
        sindex = streets.sindex
        for t in range(n_tiles):
            minx, miny, maxx, maxy = bounds[t]
            lat_mid = 0.5 * (miny + maxy)
            deg_lon = halo / max(111_320.0 * np.cos(np.radians(lat_mid)), 1.0)
            box = shapely.box(minx - deg_lon, miny - deg_lat,
                              maxx + deg_lon, maxy + deg_lat)
            ctx = np.unique(sindex.query(box, predicate="intersects"))
            sub = streets.iloc[ctx].copy()
            sub["_core"] = labels[ctx] == t
            path = tmp / "shards" / f"tile_{t:05d}.parquet"
            sub.to_parquet(path)
            shards.append(path)
            crs_defs.append(_local_crs(minx, miny, maxx, maxy))
            cores.append((minx, miny, maxx, maxy))

        # Everything the workers need is now on disk. Drop the driver's hold on
        # the network and its spatial index before the pool starts, so the
        # parent's copy is not resident alongside every worker's peak.
        del sindex, reps
        streets_head = streets.iloc[:0].copy()
        streets = None

        if artifact_threshold is None:
            artifact_threshold = _estimate_threshold(
                shards, crs_defs, min(threshold_sample, n_tiles)
            )
            if verbose:
                print(f"[neatify_chunked] shared artifact threshold: "
                      f"{artifact_threshold}")

        tasks = [
            (t, str(shards[t]), str(tmp / "out" / f"tile_{t:05d}.parquet"),
             cores[t], crs_defs[t], artifact_threshold, neatify_kwargs,
             voronoi_point_budget)
            for t in range(n_tiles)
        ]

        if n_jobs is None:
            n_jobs = max(1, (os.cpu_count() or 2) - 2)
        n_jobs = max(1, min(n_jobs, n_tiles))

        results, failures = [], []
        if n_jobs == 1:
            for task in tasks:
                tid, path, stats = _run_tile(task)
                results.append(path)
                if "failed" in stats:
                    failures.append((tid, stats["failed"]))
                if verbose:
                    print(f"  tile {tid}: {stats}")
        else:
            with ProcessPoolExecutor(max_workers=n_jobs) as pool:
                futures = {pool.submit(_run_tile, task): task[0] for task in tasks}
                done = 0
                for fut in as_completed(futures):
                    tid, path, stats = fut.result()
                    results.append(path)
                    done += 1
                    if "failed" in stats:
                        failures.append((tid, stats["failed"]))
                    if verbose:
                        print(f"  [{done}/{n_tiles}] tile {tid}: {stats}")

        if failures:
            warnings.warn(
                f"{len(failures)} of {n_tiles} tiles failed to simplify and were "
                f"passed through unchanged. First: tile {failures[0][0]} -- "
                f"{failures[0][1]}",
                UserWarning,
                stacklevel=2,
            )

        frames = []
        for path in results:
            g = gpd.read_parquet(path)
            if len(g):
                frames.append(g)
        if not frames:
            return streets_head
        out = gpd.GeoDataFrame(
            pd.concat(frames, ignore_index=True), crs=_WGS84
        )

        if seam_weld:
            out = _weld_seams(out, bounds, seam_weld, verbose=verbose)

        if node_touching:
            out = _node_touching_edges(out, node_touching, verbose=verbose)

        return out.reset_index(drop=True)

    finally:
        if not keep_work_dir and work_dir is None:
            shutil.rmtree(tmp, ignore_errors=True)


def _node_touching_edges(
    gdf: gpd.GeoDataFrame, tolerance: float, verbose: bool = False
) -> gpd.GeoDataFrame:
    """Split edges where another edge's endpoint lands on their interior.

    ``_weld_seams`` pairs endpoint with endpoint, which cannot repair a
    T-junction: a skeleton that reaches the middle of another road leaves the
    two geometries touching but the graph disconnected, because there is no
    node on the road being met. Splitting the road at that point creates one.

    The tolerance is given in metres and converted with the equatorial degree,
    so away from the equator the effective longitudinal tolerance is somewhat
    larger than asked -- at 60 degrees, twice. At the sub-metre to few-metre
    scale this is intended for, that is immaterial.
    """
    from .nodes import _nodes_from_edges, split

    before = len(gdf)
    nodes = gpd.GeoSeries(_nodes_from_edges(gdf.geometry.values), crs=gdf.crs)
    eps = tolerance / 111_320.0 if gdf.crs and gdf.crs.is_geographic else tolerance
    out = split(nodes, gdf, gdf.crs, eps=eps)
    if verbose:
        print(f"[neatify_chunked] node touching: {len(out) - before:,} edges split")
    return out


def _weld_seams(
    gdf: gpd.GeoDataFrame,
    bounds: np.ndarray,
    tolerance: float,
    verbose: bool = False,
):
    """Snap output endpoints that nearly -- but not exactly -- coincide at a seam.

    Two tiles simplify their shared halo independently, so the same
    boundary-crossing street can reach the seam at slightly different points;
    after clipping, that leaves two endpoints a few centimetres or metres apart
    where there should be one node, and the network is disconnected there.

    Only endpoints lying on a tile boundary are considered. Welding every
    endpoint pair within the tolerance would also fuse genuinely distinct
    junctions in the network interior -- places where no tiling artefact can
    exist, since a tile's interior was simplified by a single process exactly as
    an unpartitioned run would have.
    """
    geoms = gdf.geometry.values
    starts = shapely.get_point(geoms, 0)
    ends = shapely.get_point(geoms, -1)
    coords = shapely.get_coordinates(np.concatenate([starts, ends]))

    # cluster endpoints in metres; degrees vary with latitude so scale x by cos(lat)
    lat = np.radians(coords[:, 1])
    xy = np.column_stack([coords[:, 0] * np.cos(lat) * 111_320.0,
                          coords[:, 1] * 111_320.0])

    # restrict to endpoints sitting on a seam line
    tol_lat = tolerance / 111_320.0
    tol_lon = tolerance / np.maximum(
        111_320.0 * np.cos(np.clip(lat, -1.55, 1.55)), 1.0
    )
    xs = np.unique(np.concatenate([bounds[:, 0], bounds[:, 2]]))
    ys = np.unique(np.concatenate([bounds[:, 1], bounds[:, 3]]))
    near_x = np.abs(xs[np.clip(np.searchsorted(xs, coords[:, 0]), 0, len(xs) - 1)]
                    - coords[:, 0]) <= tol_lon
    near_x |= np.abs(xs[np.clip(np.searchsorted(xs, coords[:, 0]) - 1, 0, len(xs) - 1)]
                     - coords[:, 0]) <= tol_lon
    near_y = np.abs(ys[np.clip(np.searchsorted(ys, coords[:, 1]), 0, len(ys) - 1)]
                    - coords[:, 1]) <= tol_lat
    near_y |= np.abs(ys[np.clip(np.searchsorted(ys, coords[:, 1]) - 1, 0, len(ys) - 1)]
                     - coords[:, 1]) <= tol_lat
    on_seam = np.flatnonzero(near_x | near_y)
    if len(on_seam) < 2:
        return gdf

    from scipy.spatial import cKDTree

    tree = cKDTree(xy[on_seam])
    local = tree.query_pairs(tolerance, output_type="ndarray")
    if len(local) == 0:
        return gdf
    pairs = on_seam[local]

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(coords)
    m = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
    )
    ncomp, comp = connected_components(m, directed=False)
    # representative coordinate per cluster: the first member, so the result is
    # deterministic and lands on a real endpoint rather than a synthetic mean
    order = np.argsort(comp, kind="stable")
    first = order[np.searchsorted(comp[order], np.arange(ncomp))]
    new_coords = coords[first][comp]

    moved = ~np.all(new_coords == coords, axis=1)
    if not moved.any():
        return gdf
    if verbose:
        print(f"[neatify_chunked] seam weld: moved {int(moved.sum()):,} endpoints")

    n_edges = len(geoms)
    out = np.empty(n_edges, dtype=object)
    for i in range(n_edges):
        s_moved, e_moved = moved[i], moved[i + n_edges]
        if not (s_moved or e_moved):
            out[i] = geoms[i]
            continue
        c = shapely.get_coordinates(geoms[i])
        if s_moved:
            c[0] = new_coords[i]
        if e_moved:
            c[-1] = new_coords[i + n_edges]
        out[i] = shapely.linestrings(c)

    return gdf.set_geometry(gpd.GeoSeries(out, crs=gdf.crs, index=gdf.index))
