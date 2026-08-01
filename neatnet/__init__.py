import contextlib
from importlib.metadata import PackageNotFoundError, version

from . import geometry, simplify
from .artifacts import FaceArtifacts, get_artifacts
from .chunked import neatify_chunked, tile_network
from .gaps import close_gaps, extend_lines
from .geometry import set_voronoi_point_budget
from .nodes import (
    consolidate_nodes,
    fix_topology,
    induce_nodes,
    inject_points,
    remove_interstitial_nodes,
    split,
)
from .simplify import (
    neatify,
    neatify_clusters,
    neatify_loop,
    neatify_pairs,
    neatify_singletons,
)

with contextlib.suppress(PackageNotFoundError):
    __version__ = version("neatnet")
