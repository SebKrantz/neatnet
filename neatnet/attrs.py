"""Carry edge attributes through simplification.

``neatify`` replaces the edges bounding a face artifact with a freshly
generated Voronoi skeleton. Upstream those replacement geometries are created
as a bare ``GeoDataFrame(geometry=to_add)`` -- see the ``# NOTE: this drops
attributes`` comment in :func:`neatnet.simplify.neatify` -- so every column the
caller supplied comes back null on them. On a continental road extract that is
not a corner case: ~40% of the output edges, and they are concentrated exactly
where the interesting infrastructure is, because artifacts cluster on
interchanges and dual carriageways.

There is a second, quieter loss. Merging a degree-2 chain aggregates the
non-spatial columns with ``"first"``, applied *per column*. ``"first"`` skips
nulls, which is what the upstream comment intends, but it is resolved
independently for each column: an edge can come out labelled ``motorway`` with
the ``speed_max_kmh`` of the residential stub that happened to sort first in
the other column. Nothing downstream can detect that.

This module addresses both:

``_Provenance``
    A ``to_add`` list that records which artifact produced each entry, so a
    skeleton can inherit from the streets it replaced rather than from
    whatever happens to lie nearest afterwards. The artifact-resolution
    functions in :mod:`neatnet.artifacts` only ever ``append``/``extend``
    their ``to_add`` argument, so recording provenance needs no change to
    their signatures.

``representative_values``
    Whole-row aggregation for merged chains: every column is taken from the
    same contributing edge, the longest one that has attributes at all. Rows
    stay internally consistent, and the dominant road wins instead of the
    arbitrarily-first one.

Both are inert unless ``preserve_attrs=True`` reaches :func:`neatnet.neatify`.
"""

import numpy as np
import pandas as pd
import shapely

__all__ = ["representative_values"]

#: Columns neatnet manages itself; never inherited or length-aggregated.
RESERVED = ("_status", "coins_group", "coins_end", "coins_count", "comp")


def dominant_key(preserve_attrs):
    """The key column named by ``preserve_attrs``, if it names one."""
    return preserve_attrs if isinstance(preserve_attrs, str) else None


def attr_columns(columns, geometry_name="geometry"):
    """The caller-supplied columns, i.e. everything neatnet does not own."""
    return [c for c in columns if c != geometry_name and c not in RESERVED]


class _Provenance(list):
    """A ``to_add`` list that tags each entry with a donor attribute row.

    The caller sets :attr:`context` to the positional indices of the streets
    an artifact is about to consume; every geometry appended until the next
    ``select`` inherits from the longest of those streets that carries
    attributes. Entries added with no context in force (there are a few paths
    that add geometry outside the artifact loop) are tagged ``-1`` and left
    for the nearest-donor fallback in :func:`inherit`.
    """

    def __init__(self, donors, lengths):
        super().__init__()
        self._donors = donors  # DataFrame, positional, attribute columns only
        self._lengths = lengths  # np.ndarray aligned to _donors
        self._valid = donors.notna().any(axis=1).values if len(donors) else None
        self.context = -1
        self.tags: list[int] = []

    def select(self, pos, weights=None):
        """Point ``context`` at the dominant street among positions ``pos``."""
        self.context = -1
        if len(pos) == 0 or self._valid is None:
            return
        ok = self._valid[pos]
        if not ok.any():
            # nothing here has anything to give; leave it to the fallback
            return
        w = self._lengths[pos] if weights is None else np.asarray(weights)
        self.context = int(pos[np.argmax(np.where(ok, w, -np.inf))])

    # -- list hooks ------------------------------------------------------
    def append(self, item):
        super().append(item)
        self.tags.append(self.context)

    def extend(self, items):
        items = list(items)
        super().extend(items)
        self.tags.extend([self.context] * len(items))

    # -- result ----------------------------------------------------------
    def frame(self, index=None):
        """Attribute rows for every entry, aligned positionally to ``self``."""
        tags = np.asarray(self.tags, dtype=np.int64)
        out = self._donors.iloc[np.where(tags < 0, 0, tags)].reset_index(drop=True)
        if (tags < 0).any():
            out.loc[tags < 0, :] = np.nan
        if index is not None:
            out = out.iloc[index].reset_index(drop=True)
        return out


def inherit(new, provenance, streets, columns):
    """Attach inherited attributes to freshly created geometries.

    ``new`` carries the positional index into ``provenance`` in its own index
    (``explode`` preserves it), so the tags survive the line-merge/explode/
    dedup that happens between ``to_add`` and here. Anything still without a
    donor -- geometry added outside an artifact context -- falls back to the
    spatially nearest attributed street, which is the same rule the standalone
    backfill used, just applied to the pre-simplification streets where the
    parent carriageway is still present.
    """
    if not columns or len(new) == 0:
        return new

    attrs = provenance.frame(index=new.index.values)
    attrs.index = new.index

    missing = attrs.isna().all(axis=1).values
    if missing.any():
        have = streets[columns].notna().any(axis=1).values
        if have.any():
            src = np.flatnonzero(have)
            tree = shapely.STRtree(streets.geometry.values[have])
            nearest = tree.nearest(new.geometry.values[missing])
            donor = streets[columns].iloc[src[nearest]]
            donor.index = attrs.index[missing]
            attrs.loc[missing, columns] = donor

    for c in columns:
        new[c] = attrs[c].values
    return new


def clipped_lengths(streets, pos, geom):
    """Length of each street at ``pos`` that falls inside ``geom``.

    Cluster artifacts collect every street that *intersects* the cluster, so
    a trunk road passing through would win on total length while contributing
    only a few metres to what is actually collapsed.
    """
    sub = streets.geometry.values[pos]
    return shapely.length(shapely.intersection(sub, geom))


def _group_argmax(labels, weights):
    """Positional row of the maximum weight within each group.

    Returns ``(groups, rows)`` with ``groups`` sorted ascending.
    """
    order = np.lexsort((-np.asarray(weights, dtype=float), labels))
    lab = labels[order]
    first = np.empty(len(lab), dtype=bool)
    first[0] = True
    np.not_equal(lab[1:], lab[:-1], out=first[1:])
    return lab[first], order[first]


def representative_values(data, labels, lengths, columns, key=None):
    """Per group, take the attributes of the dominant contributing row.

    The representative is the longest row that carries any attributes at all
    (falling back to the longest row outright), and every column is read off
    it. Taking each column from its *own* longest row would maximise coverage
    but is how a ``motorway`` ends up with a slip road's speed -- the exact
    corruption this exists to prevent.

    ``key`` relaxes that just far enough to be useful: where the representative
    is null, the value may be filled from the longest row in the group that
    agrees with it on ``key`` (in practice ``"class"``). Same-class siblings
    are interchangeable for this purpose, so coverage improves without ever
    crossing a class boundary. Columns no eligible row supplies stay null, and
    a null is recoverable downstream -- a plausible wrong number is not.

    Returns a frame indexed by group label.
    """
    labels = np.asarray(labels)
    lengths = np.asarray(lengths, dtype=float)
    sub = data[columns]

    valid = sub.notna().any(axis=1).values
    groups, rep = _group_argmax(labels, np.where(valid, lengths, -1.0))

    out = sub.iloc[rep].copy()
    out.index = pd.Index(groups, name=None)
    if key is None or key not in sub.columns:
        return out

    # fill the representative's gaps from same-``key`` rows
    gaps = [c for c in columns if c != key and out[c].isna().any()]
    if not gaps:
        return out

    key_of_group = pd.Series(out[key].values, index=groups)
    row_key = key_of_group.reindex(labels).values
    agrees = (sub[key].values == row_key) & pd.notna(row_key)

    for col in gaps:
        eligible = agrees & sub[col].notna().values
        if not eligible.any():
            continue
        g, rows = _group_argmax(
            labels[eligible], lengths[eligible]
        )
        donor = pd.Series(sub[col].values[np.flatnonzero(eligible)[rows]], index=g)
        missing = out[col].isna()
        fill = donor.reindex(out.index[missing])
        out.loc[missing, col] = fill.values
    return out
