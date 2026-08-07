"""Tests for attribute preservation (``neatify(preserve_attrs=...)``)."""

import pathlib

import geopandas
import numpy
import pandas
import pytest
import shapely

import neatnet
from neatnet.attrs import attr_columns, representative_values

test_data = pathlib.Path("neatnet", "tests", "data")


class TestRepresentativeValues:
    """The dominant row supplies the whole row, not each column separately."""

    def setup_method(self):
        # one group (0): a long 'motorway' with no speed, a short 'residential'
        # with one. Per-column aggregation would label the merged edge
        # 'motorway' and give it the residential speed.
        self.data = pandas.DataFrame(
            {
                "cls": ["motorway", "residential", "motorway"],
                "speed": [numpy.nan, 30.0, 100.0],
                "surface": ["paved", None, None],
            }
        )
        self.labels = numpy.array([0, 0, 0])
        self.lengths = numpy.array([1000.0, 10.0, 50.0])
        self.cols = ["cls", "speed", "surface"]

    def test_takes_whole_row_from_longest(self):
        out = representative_values(self.data, self.labels, self.lengths, self.cols)
        assert out.shape == (1, 3)
        assert out["cls"].iloc[0] == "motorway"
        assert out["surface"].iloc[0] == "paved"
        # the longest row has no speed and no same-class fallback is allowed
        assert pandas.isna(out["speed"].iloc[0])

    def test_key_fills_from_same_class_only(self):
        out = representative_values(
            self.data, self.labels, self.lengths, self.cols, key="cls"
        )
        assert out["cls"].iloc[0] == "motorway"
        # 100 from the other motorway, never 30 from the residential
        assert out["speed"].iloc[0] == 100.0

    def test_longest_wins_not_first(self):
        # reorder so the short residential sorts first; 'first' would take it
        data = self.data.iloc[[1, 0, 2]].reset_index(drop=True)
        lengths = self.lengths[[1, 0, 2]]
        out = representative_values(data, self.labels, lengths, self.cols)
        assert out["cls"].iloc[0] == "motorway"

    def test_groups_are_independent(self):
        labels = numpy.array([0, 1, 1])
        out = representative_values(self.data, labels, self.lengths, self.cols)
        assert list(out.index) == [0, 1]
        assert out["cls"].tolist() == ["motorway", "motorway"]
        assert out["speed"].tolist() == [pytest.approx(numpy.nan, nan_ok=True), 100.0]

    def test_all_null_column_stays_null(self):
        data = self.data.assign(other=[None, None, None])
        out = representative_values(
            data, self.labels, self.lengths, [*self.cols, "other"]
        )
        assert pandas.isna(out["other"].iloc[0])


def test_attr_columns_skips_neatnet_internals():
    cols = ["geometry", "_status", "coins_group", "coins_end", "class", "speed"]
    assert attr_columns(cols) == ["class", "speed"]


class TestNeatifyPreservesAttrs:
    def setup_method(self):
        streets = geopandas.read_parquet(test_data / "apalachicola_original.parquet")
        # a second column so cross-column consistency is observable
        speeds = {"primary": 80.0, "secondary": 60.0, "residential": 30.0}
        streets["speed"] = streets["highway"].map(speeds)
        self.streets = streets

    def test_stock_drops_attributes(self):
        """The behaviour being fixed -- guards against a silent upstream change."""
        out = neatnet.neatify(self.streets)
        assert out["highway"].isna().any()

    def test_no_nulls_introduced(self):
        out = neatnet.neatify(self.streets, preserve_attrs=True)
        assert not out["highway"].isna().any()

    def test_geometry_is_untouched(self):
        stock = neatnet.neatify(self.streets)
        kept = neatnet.neatify(self.streets, preserve_attrs=True)
        assert len(stock) == len(kept)
        assert shapely.equals_exact(
            stock.geometry.values, kept.geometry.values, tolerance=0
        ).all()

    def test_speed_matches_its_own_class(self):
        """No edge may carry a speed belonging to a different `highway` value."""
        out = neatnet.neatify(self.streets, preserve_attrs=True)
        speeds = {"primary": 80.0, "secondary": 60.0, "residential": 30.0}
        paired = out.dropna(subset=["highway", "speed"])
        expected = paired["highway"].map(speeds)
        mismatched = paired[paired["speed"].values != expected.values]
        assert mismatched.empty, mismatched[["highway", "speed"]]

    def test_values_stay_within_the_input_domain(self):
        out = neatnet.neatify(self.streets, preserve_attrs=True)
        assert set(out["highway"].dropna()) <= set(self.streets["highway"].dropna())
