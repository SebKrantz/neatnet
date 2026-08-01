# Fork: global-scale neatnet

Branch `global-scale`, forked from upstream `uscuni/neatnet` at `227fedb`
(post-0.1.6). The goal is to make `neatify` usable on a continental or global
street network — specifically the ~19M-edge Overture road extract and ~4.7M-edge
rail extract behind the CPFlow global freight model — without changing what the
algorithm does.

Everything here was measured on that data, on an M-series Mac (12 cores, 48 GB).
Benchmark and diagnostic scripts live in `bench/`.

## What was wrong

Stock `neatify` on Overture road extracts, all classes, projected to UTM 32N:

| slice | edges | wall time | peak RSS |
|---|---|---|---|
| Olpe (rural) | 2,234 | 6.5 s | 1.0 GB |
| Cologne (dense) | 26,568 | 96 s | 5.8 GB |
| North Rhine-Westphalia | 122,798 | *killed at 25 min* | *16 GB and climbing* |

That is roughly 60–130 kB of peak RSS **per input edge**, single-threaded.
Extrapolated to 19M edges it is terabytes and days — which is why an earlier
attempt at a global neatnet pass in this project died three separate times
(twice OOM-killed, once an internal `KeyError`) and was written off as
"neatnet does not scale globally".

Profiling (`bench/profile_stages.py`, `bench/micro_voronoi.py`) put the blame
on one place, and not the obvious one. On the Cologne slice, 224
`voronoi_skeleton` calls accounted for 36% of runtime — but the median call
handled 695 points in 0.01 s, while **a single call handled 3,335,932 points and
took 32 s**. `bench/diag_artifacts.py` explains why: of 3,055 detected face
artifacts, 2,363 belonged to *one* rook-contiguity cluster spanning 66 × 77 km.

Face artifacts that merely touch are chained into one cluster. On a full urban
street network that yields small clusters. On a network filtered to
motorway/trunk/primary — which is what a freight model uses — the sliver
polygons between dual carriageways touch end to end and chain across an entire
region. `neatify_clusters` then hands 2,437 km of linework to a routine that
densifies it to one point per metre.

Two secondary problems in the same function: ridge selection re-scanned the
whole ridge array once per line pair (`O(pairs × ridges)`, and that array had
7.9M rows), and the transient allocation churn from Qhull inflates the heap
high-water mark far beyond live data.

## What changed

### 1. Ridge selection is a group-by, not a scan — `geometry.py`

Self-ridges are already filtered out before the loop, so a ridge belongs to line
pair `{a, b}` exactly when its sorted id pair equals `{a, b}`. Replaced the
per-pair boolean mask with a single stable `argsort`, `O(R log R)` instead of
`O(pairs × R)`.

Ordering within each group is preserved, so the merged linework is unchanged.
**Verified: byte-identical geometry multiset** on the Cologne slice.

### 2. A densification budget — `geometry.VORONOI_POINT_BUDGET`

The size of the Voronoi input is `total_line_length / max_segment_length`,
unbounded in the size of the artifact. When the budget would be exceeded, the
spacing is coarsened *for that call only*. Ordinary artifacts are untouched and
densify at exactly `max_segment_length` as before; only the pathological
clusters get coarser — where precision is meaningless anyway, since the cluster
is kilometres across.

The default of 1,000,000 was chosen by sweeping it on the Cologne slice against
an unbounded run:

| budget | edges | nodes | components | km | wall | peak RSS |
|---|---|---|---|---|---|---|
| unbounded | 2,935 | 2,765 | 11 | 2,164.4 | 93 s | 5.8 GB |
| 3,000,000 | 2,935 | 2,765 | 11 | 2,164.4 | 91 s | 5.3 GB |
| **1,000,000** | **2,935** | **2,765** | **11** | **2,164.1** | **74 s** | **2.5 GB** |
| 700,000 | 2,931 | 2,765 | 13 | 2,162.6 | 72 s | 2.0 GB |
| 500,000 | 2,928 | 2,766 | 16 | 2,161.1 | 70 s | 1.7 GB |
| 300,000 | 2,920 | 2,818 | 50 | 2,150.3 | 67 s | 1.7 GB |

At 1,000,000 the result is topologically identical to an unbounded run at 2.4×
less memory. Below ~700,000 the skeleton begins to fragment — the component
count is the signal to watch, and it is why the default is not lower.

Setting `VORONOI_POINT_BUDGET = None` restores exact upstream behaviour, and
that path is used as the regression test: with the budget off, output is
byte-identical to stock neatnet.

### 3. `split()` splits each edge once — `nodes.py`

`split()` iterated the split points, and for every point that landed on a line
it rebuilt the entire frame with `pd.concat` — invalidating and rebuilding the
spatial index each time. Cost grew as (points × edges).

This is invisible on road data and decisive on rail. An Overture road extract is
well noded, so `induce_nodes` finds *zero* points to split on and the function
never runs its loop. An Overture rail extract is systematically mis-noded and
yields ~5,750 points per 40k edges — thousands of full-frame copies before
`neatify` does any actual work. It is why a Germany rail tile appeared to hang.

Now: one index query for all points, then one pass over the affected edges,
splitting each by *all* of its nearby points at once. That is equivalent to
splitting them one after another — the parts are subsets of the original edge,
so a point within `eps` of a part is within `eps` of the edge.

| edges | split points | original | vectorised | speedup |
|---|---|---|---|---|
| 20,000 | 4,147 | 39.1 s | 0.55 s | 72× |
| 60,000 | 6,412 | 126.8 s | 0.86 s | 148× |

The speedup grows with size, as a quadratic term disappearing should.

`_snap_n_split` now also drops parts shorter than the snapping tolerance.
Splitting by two points closer together than `eps` leaves a degenerate piece
between them; below `eps` those points are not distinguishable anyway, so the
piece is an artefact of the split and would otherwise enter the network as a
zero-length link. With that, old and new agree on row count exactly (24,139 on
the 20k rail case); 2 of 24,139 geometries differ, by 0.00008 m and 0.00003 m,
and total length differs by 0.0001 m in 5,934 km. On road, output is
byte-identical to stock neatnet.

### 4. Optional cluster-size guards — `neatify(max_cluster_span=…)`

`max_cluster_span` / `max_cluster_artifacts` skip clusters above a size. **Off
by default**, and deliberately so: the first version of this patch defaulted
`max_cluster_span` to 5 km on the theory that a 66 km "intersection" must be a
detection failure. Rendering the result disproved it — those giant clusters are
genuine dual-carriageway sliver chains, and skipping them forfeits the
simplification that makes neatnet worth running (Cologne: 6,571 edges kept
versus 2,935). The guards remain available for callers who want them; cost is
bounded by the point budget instead.

### 5. `neatify_chunked` — `chunked.py`

Partitioned, parallel execution. The algorithm is local — every edit is confined
to the neighbourhood of a small artifact — so the network can be split, and
running each tile in its own process both uses all cores and returns the heap to
the OS at tile exit, which is what actually caps memory.

- **Tiles** are built by recursively halving at the median of the longer axis
  until each holds at most `tile_target` edges. A fixed grid cannot work
  globally: road density spans orders of magnitude, so it would give either
  unusable tiles in the Ruhr or millions of empty ones over ocean.
- **Halo**: each tile is processed together with everything within `halo` metres
  of it, so boundary artifacts see full context. The halo is context only.
- **Clip to core**: each tile's result is clipped to its core rectangle. Cores
  tessellate, so every piece of linework is contributed by exactly one tile — no
  double counting, no holes. Assigning whole edges by midpoint instead was tried
  first and inflated total length by 3.25%, because a road straddling a seam was
  emitted by both sides.
- **One shared artifact threshold**, estimated once from a sample of tiles.
  Per-tile thresholds would make simplification depth vary across the map.
- **Seam weld**: endpoints that land within `seam_weld` metres of each other
  *on a tile boundary* are collapsed. Restricted to boundaries on purpose —
  welding everywhere would fuse genuinely distinct junctions in tile interiors,
  which are simplified exactly as an unpartitioned run would.
- **Local CRS per tile** (`+proj=aeqd` centred on the tile), so neatnet's
  metre-based parameters mean the same thing at every latitude. No single global
  projection offers that.

Validation on the Cologne slice, chunked (4 tiles, 4 workers) vs. single-process:

|  | single | chunked |
|---|---|---|
| edges | 2,935 | 2,953 |
| nodes | 2,765 | 2,799 |
| components | 11 | 13 |
| **largest component** | **2,919 edges** | **2,919 edges** |
| total length | 2,356.1 km | 2,373.7 km (+0.75%) |
| wall time | 73 s | 21 s |

The giant component is identical; the two extra components and the extra nodes
are fringe debris and seam nodes (an ordinary degree-2 node wherever a road
meets a boundary, removed by any downstream chain contraction). 99% of each
network's length lies within 10 m of the other.

## Using it

```python
import neatnet

# single network, already projected — unchanged upstream API, now bounded
neat = neatnet.neatify(streets)

# large network in EPSG:4326 — tiles, in parallel, bounded memory
neat = neatnet.neatify_chunked(
    "roads.parquet",     # path or GeoDataFrame; a path lets the driver free it
    tile_target=25_000,  # main memory lever: peak ≈ n_jobs × per-tile peak
    halo=2_000,
    n_jobs=6,
)

# restore exact upstream behaviour
neatnet.set_voronoi_point_budget(None)
```

`tile_target` is the knob to reach for. Peak footprint is roughly `n_jobs` times
the per-tile peak, so halving the tile size buys headroom for more workers.

## Upstreaming

Changes 1, 2 and 3 are self-contained and behaviour-preserving by default (1
and 3 exactly on road; 2 only alters clusters that would otherwise be unbounded)
and are the natural candidates for a PR. Change 5 is additive — a new module, no
existing call path touched.

## Not done

Micro-optimisations that profiling showed do not matter at this scale, listed so
nobody re-derives them: `nodes.get_components` and `isolate_bowtie_nodes` build
networkx graphs where scipy `csgraph` would do, and `remove_interstitial_nodes`
merges every group through a Python lambda including the singletons. Together
these were ~2% of runtime on the Cologne slice (1.1 s + 0.9 s + 0.6 s of 102 s).
They would matter for a *global* post-merge pass over the assembled output;
`neatify_chunked` avoids needing one, so they were left alone. (`split()` was on
this list too, on the same evidence, until rail showed road had simply never
exercised it — a reminder that "profiled as irrelevant" is only ever a statement
about the data profiled.) `momepy.COINS`
via `continuity()` is the largest remaining single cost (~40% of per-tile
runtime, called 5× per tile on the full tile network) and is upstream of this
fork; tiling bounds it rather than fixing it.
