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

### 6. Attribute preservation — `neatify(preserve_attrs=…)`, `attrs.py`

*(branch `feature/attr-preservation`)*

Upstream flags this itself, in `neatify`: `# NOTE: this drops attributes`. The
replacement geometries for an artifact are built as a bare
`GeoDataFrame(geometry=to_add)`, so every caller column comes back null on them.
On the global road base that was **39.6%** of output edges, and on rail 7.6% —
concentrated exactly where the infrastructure is, because artifacts cluster on
interchanges and dual carriageways.

For a routing model this is not cosmetic. Speeds key on `class`, so
unattributed motorway collapses to a mode default; and a downstream filter on
`class` deletes those edges outright (in CPFlow that shattered the rail base to
a 1.8% largest component).

There is a second, quieter loss. Merged degree-2 chains aggregate with
`"first"`, resolved **per column**. `"first"` skips nulls, which is what the
upstream comment intends, but nothing keeps the columns on one row together: an
edge can come out labelled `motorway` carrying the speed of a slip road that
sorted first in the other column. Nothing downstream can detect that.

`preserve_attrs=True` fixes both, at four sites where geometry is created
without attributes (`neatify_singletons`, `neatify_clusters`, the spider legs in
`consolidate_nodes`, and chains merged in `fix_topology`/`neatify_loop`):

- **Provenance.** `to_add` becomes a list subclass that tags each entry with the
  artifact that produced it. The artifact-resolution functions in `artifacts.py`
  only ever `append`/`extend` that list, so this needs no signature changes.
  A skeleton inherits from the dominant street the artifact consumed — weighted
  by length *inside* the cluster, since a road merely passing through
  contributes little of what is collapsed. Anything added outside an artifact
  context falls back to the nearest attributed street.
- **Whole-row aggregation.** A merged chain takes every column from one
  contributing edge, the longest that has attributes. Passing a column name
  (`preserve_attrs="class"`) additionally lets that row's gaps be filled from
  the longest row agreeing with it on that column — more coverage, never across
  a class boundary.

Measured on the Cologne slice against the nearest-attributed-edge backfill that
the CPFlow global build currently runs as a post-process:

| | edges | null `class` | motorway km | effective speed |
|---|---|---|---|---|
| input | 26,568 | 0.0% | 1,853 | 71.45 km/h |
| stock | 2,935 | 35.4% | 334 | 34.33 km/h |
| + nearest-edge backfill | 2,935 | 0.0% | 784 | 61.00 km/h |
| **`preserve_attrs=True`** | **2,935** | **0.0%** | **1,133** | **72.03 km/h** |
| `preserve_attrs="class"` | 2,935 | 0.0% | 1,133 | 71.77 km/h |

Effective speed is CPFlow's `edge_speed()` — per-edge speed where present, else
a class default — aggregated as total km / total hours, i.e. the length-weighted
harmonic mean, which is the average that preserves travel time. Backfilling
after the fact leaves a **14.6% speed deficit**; inheriting at the source
removes it. Motorway length is restored to 61% of input, which is the overall
simplification rate (total km falls 37%), so motorway is now represented in
proportion rather than being selectively destroyed.

The two modes are within noise of each other here. `True` is the default
recommendation: `"class"` fills ~1.5pp more speeds but slightly *lowers*
effective speed, and a null speed is recoverable downstream through the class
default table while a plausible wrong number is not.

**Verified**: with `preserve_attrs=False` the Cologne output is byte-identical
to stock — geometry and every column. With it on, geometry is still
byte-identical; only the attribute columns change.

### 7. Guards on artifact detection and cluster size

*(branch `feature/artifact-guards`)*

Three optional guards, all `None` by default, so the default path is unchanged
(verified: `neatify` on a Leipzig extract returns a byte-identical geometry
multiset, sha256 `1905d3ab…`, on this branch and on `feature/attr-preservation`).

**`neatify(max_artifact_width=…)`** — a face whose maximum inscribed circle has
a radius larger than this is never an artifact. The face artifact index is
`ln(compactness x area)`, which cannot tell a 30 m sliver running kilometres
between two carriageways — which *should* collapse — from a compact city block
of the same index. Width can. On an Overture motorway/trunk/primary extract this
is the difference the threshold is being asked to make and cannot:

| FAI band | Leipzig faces | inscribed radius median / max | Riyadh faces | inscribed radius median / max |
|---|---|---|---|---|
| < 8.27 (auto) | 1,912 | 7.7 / 54.5 m | 1,964 | 10.1 / 154.9 m |
| 8.27–10 | 253 | 60.6 / 105.5 m | 131 | 69.9 / 160.4 m |
| 10–11 | 8 | 102.1 / 116.7 m | 21 | 115.0 / 150.0 m |
| 11–12 | 5 | 179.0 / 207.8 m | 10 | 163.1 / 204.7 m |
| 12–13 | 3 | 303.8 / 313.5 m | 6 | 366.0 / 399.5 m |

Everything the threshold adds between 10 and 13 is a real city block 0.06–1.05
km² in area with an inscribed radius of 102–400 m; every sliver and interchange
face below it is under ~105 m. `max_artifact_area` exists too and is the weaker
guard: area confounds width with length, and the 8.27–10 band already reaches
113,079 m² in Leipzig and 223,617 m² in Riyadh.

The veto is applied both to the index test and inside the block/circle extension
loop, so the extensions cannot promote a vetoed face either.

**`neatify(cluster_split_span=…)`** — an oversized rook cluster is recursively
halved at the median of the longer axis of its artifact centroids until every
piece fits, and each piece is skeletonised separately. This is the alternative
to `max_cluster_span`, which skips such clusters entirely and thereby forfeits
the simplification (change 4 above, and measured again here: on a Leipzig bbox
`max_cluster_span=2000` leaves 5,273 edges instead of 2,509 with 1,068 faces
under 10⁴ m² instead of 54, and motorway length at 99.6 % of raw — i.e. nothing
was merged at all).

Why a guard is needed at all: rook contiguity chains face artifacts that merely
touch, so on a major-roads network one "intersection" spans a city. Measured on
the Leipzig city centre at threshold 13, 107 of 213 artifacts form one cluster
spanning 15.4 km whose polygon contains — and `nx_gx_cluster` therefore deletes
— 88.7 of 286 km of street. The awkward part is that the Magdeburg motorway
junction, which is exactly the collapse the algorithm is wanted for, is the same
shape: 102 artifacts, 10.4 km span, 78.3 of 186.5 km inside. No cluster-level
statistic separates the two, which is why the width veto on individual faces is
the more discriminating guard of the two.

### 8. `neatify_chunked(node_touching=…)` — node the T-junctions

*(branch `feature/artifact-guards`)*

`_weld_seams` pairs endpoint with endpoint. That cannot repair a T-junction: a
skeleton that reaches the middle of another road leaves the two geometries
touching and the graph disconnected, because there is no node on the road being
met. `node_touching` splits the road at that point after the weld.

Measured on the 1.22M-edge global road output: 12,900 degree-1 nodes lie within
a metre of an edge of a *different* component. Running the pass at 1 m splits
6,159 edges in 83 s and takes the component count from 40,592 to 37,421. At 5 m
it splits twice as many edges and merges nothing further (37,422). At 20 m it
does reach 32,991 — but at the price of 99,159 extra edges, and 20 m is wide
enough to weld a road to the one it passes *under*, which on a network with
grade separation is a fabricated junction. 1 m is the setting to use. Off by
default.

This does not close the whole gap — the same output has 39–41k components
against 4,765 for the raw base, and welding *every* node pair within 200 m only
reaches 8,728 — so most of the fragmentation is genuine separation, not
mis-noding. It is, however, the part that is free to fix.

### Known deviation: `split()` row order

The vectorized `split()` (change 3) emits the same geometries in a different
**row order** than the sequential upstream one, which rewrote the whole frame
per split point, so an edge migrated to the end each time any point touched it.
Reproducing that order means giving back the speedup. Verified set-identical on
the `fix_topology` fixture and on real extracts, and nothing in the pipeline
reads row order — `test_fix_topology` in this fork compares order-insensitively
and says so.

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

# keep the caller's columns instead of losing them on every new edge
neat = neatnet.neatify(streets, preserve_attrs=True)

# restore exact upstream behaviour
neatnet.set_voronoi_point_budget(None)
```

`tile_target` is the knob to reach for. Peak footprint is roughly `n_jobs` times
the per-tile peak, so halving the tile size buys headroom for more workers.

## Upstreaming

Changes 1, 2 and 3 are self-contained and behaviour-preserving by default (1
and 3 exactly on road; 2 only alters clusters that would otherwise be unbounded)
and are the natural candidates for a PR. Change 5 is additive — a new module, no
existing call path touched. Change 6 is also additive and off by default, and it
closes a `# NOTE: this drops attributes` that upstream already acknowledges;
the row-order deviation noted above is the one thing a PR would have to settle
first, since upstream's `test_fix_topology` asserts order.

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
