# `neatnet`: Street Geometry Processing Toolkit

> ### This is a fork — continental & global scale
>
> Fork of [`uscuni/neatnet`](https://github.com/uscuni/neatnet) (branched at
> `227fedb`, post-0.1.6) adding the ability to run `neatify` on networks far
> larger than a city, developed against the ~19M-edge Overture road extract
> behind a global freight model. **All upstream behaviour is preserved by
> default**; the additions are a bound on one unbounded code path and a new
> parallel driver.
>
> Upstream, `neatify` needs roughly 60–130 kB of peak RSS per input edge and
> runs single-threaded. Almost all of that traces to one place: face artifacts
> that merely *touch* are chained into a single cluster, so on a network whose
> faces are large — a major-roads-only extract, where the slivers between dual
> carriageways touch end to end — one "cluster" can span tens of kilometres, and
> its thousands of kilometres of linework are densified to one point per metre
> before Voronoi skeletonisation. A single such call was measured at 3.3M points
> and 32 s, against a median call of 695 points and 0.01 s.
>
> | change | effect |
> |---|---|
> | `voronoi_skeleton` ridge selection is a group-by, not a per-pair rescan | identical output, `O(R log R)` instead of `O(pairs × R)` |
> | `geometry.VORONOI_POINT_BUDGET` caps densification per call | topologically identical output at 2.4× less memory; `None` restores upstream exactly |
> | `nodes.split()` splits each edge by all its points in one pass | ~150× faster on mis-noded input (rail); road output byte-identical |
> | `artifacts.threshold_from_index` split out of `FaceArtifacts` | one threshold estimable from pooled samples; reproduces `FaceArtifacts.threshold` exactly |
> | `neatnet.neatify_chunked` | tiled, multiprocess, bounded memory, per-tile local CRS |
> | `neatify(preserve_attrs=True)` | keeps the caller's columns on edges neatnet creates and merges |
>
> On `preserve_attrs`: upstream notes `# NOTE: this drops attributes` in
> `neatify`, and on a major-roads extract that is ~40% of output edges — the
> Voronoi skeletons replacing each artifact are built without any. Merged chains
> are also aggregated per column, so an edge can end up with one road's `class`
> and another's speed. With `preserve_attrs=True` a new edge inherits from the
> street the artifact consumed and a merged chain takes every column from a
> single contributing edge. Geometry output is byte-identical either way.
>
> ```py
> import neatnet
>
> # large network in EPSG:4326: tiles in parallel, memory bounded by tile size
> neat = neatnet.neatify_chunked("roads.parquet", tile_target=25_000, n_jobs=6)
>
> neat = neatnet.neatify(streets, preserve_attrs=True)   # keep your columns
> neatnet.set_voronoi_point_budget(None)                 # exact upstream behaviour
> ```
>
> Measurements, the sweeps behind each default, and what was tried and rejected
> are in [`PATCH_NOTES.md`](PATCH_NOTES.md); the benchmark, profiling and
> comparison scripts that produced them are in [`bench/`](bench).
>
> Everything below is upstream's README, unchanged.

[![Continuous Integration](https://github.com/uscuni/neatnet/actions/workflows/testing.yml/badge.svg)](https://github.com/uscuni/neatnet/actions/workflows/testing.yml) [![codecov](https://codecov.io/gh/uscuni/neatnet/graph/badge.svg?token=GFISMU0WPS)](https://codecov.io/gh/uscuni/neatnet)

## Introduction

`neatnet` offers a set of tools pre-processing of street network geometry aimed at its simplification. This typically means removal of dual carrieageways, roundabouts and similar transportation-focused geometries and their replacement with a new geometry representing the street space via its centerline. The resulting geometry shall be closer to a morphological representation of space than the original source, that is typically drawn with transportation in mind (e.g. OpenStreetMap).

## Examples

A fully-reproducible example can be found in the [*User Guide*](https://uscuni.org/neatnet/intro.html).

```py
import neatnet

simplified = neatnet.neatify(gdf)
```

## Installing

You can install neatnet from PyPI or from conda-forge using the tool of your choice:

```sh
pip install neatnet
```

Or (recommended):

```sh
conda install neatnet -c conda-forge
```

## Contribution

While we consider the API stable, the project is young and may be evolving fast. All contributions are very welcome, see our guidelines in [`CONTRIBUTING.md`](https://github.com/uscuni/neatnet/blob/main/CONTRIBUTING.md).

## Recommended Citations

The package is a result of a scientific collaboration between [The Research Team on Urban Structure](https://uscuni.org) of Charles University (USCUNI), [NEtwoRks, Data, and Society](https://nerds.itu.dk) research group of IT University Copenhagen (NERDS) and [Oak Ridge National Laboratory](https://www.ornl.gov/gshsd).

If you use `neatnet` for a research purpose, please consider citing the original paper introducing it.

### Canonical Citation (primary)

Fleischmann, M., Vybornova, A., Gaboardi, J.D., Brázdová, A., Dančejová, D., 2026. Adaptive continuity-preserving simplification of street networks. Computers, Environment and Urban Systems 123, 102354. https://doi.org/10.1016/j.compenvurbsys.2025.102354

BibTeX:

```bib
@article{fleischmann2026Adaptive,
  title = {Adaptive Continuity-Preserving Simplification of Street Networks},
  author = {Fleischmann, Martin and Vybornova, Anastassia and Gaboardi, James D. and Br{\'a}zdov{\'a}, Anna and Dan{\v c}ejov{\'a}, Daniela},
  year = 2026,
  month = jan,
  journal = {Computers, Environment and Urban Systems},
  volume = {123},
  pages = {102354},
  issn = {01989715},
  doi = {10.1016/j.compenvurbsys.2025.102354},
  urldate = {2025-10-31},
  langid = {english}
}
```

### Repository Citation (secondary)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14765801.svg)](https://doi.org/10.5281/zenodo.14765801)

* **Fleischmann, M., Vybornova, A., & Gaboardi, J.D.** (2025). `uscuni/neatnet`. Zenodo. <https://doi.org/10.5281/zenodo.14765801>

## Funding

The development has been supported by the Charles University’s Primus program through the project "Influence of Socioeconomic and Cultural Factors on Urban Structure in Central Europe", project reference `PRIMUS/24/SCI/023`.

---------------------------------------

This package developed & and maintained by:

* [Martin Fleischmann](https://github.com/martinfleis)
* [Anastassia Vybornova](https://github.com/anastassiavybornova)
* [James D. Gaboardi](https://github.com/jGaboardi)


Copyright (c) 2024-, neatnet Developers
