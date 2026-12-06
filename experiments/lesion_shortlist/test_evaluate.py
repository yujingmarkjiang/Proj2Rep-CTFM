"""Regression cases for shortlist matching, rank ties and unmatched marks."""

import numpy as np
import pandas as pd
from evaluate import matches, shortlist


def test_repeated_axial_marks_are_suppressed_only_in_the_same_cell():
    z = np.array([0.0, 12.0, 24.0, 36.0])
    score = np.zeros((4, 64))
    score[:, 0] = [1.0, 0.99, 0.98, 0.5]
    score[0, 1] = 0.7
    selected = shortlist(score, z, 3)
    assert list(zip(selected.z_mm, selected.cell, strict=True)) == [
        (0.0, 0),
        (0.0, 1),
        (36.0, 0),
    ]


def test_ties_resolve_to_physical_z_then_row_major_cell():
    scores = np.ones((2, 64))
    chosen = shortlist(scores, [12.0, 0.0], 2)
    assert list(zip(chosen.z_mm, chosen.cell, strict=True)) == [(0.0, 0), (0.0, 1)]


def test_coverage_counts_distinct_centres_and_one_to_one_matches():
    marks = pd.DataFrame({"z_mm": [0.0, 0.0], "cell": [2, 3]})
    ref = pd.DataFrame({"z_mm": [-12.0, 12.0, 12.01, np.nan], "cell": [3, 3, 2, 2]})
    assert matches(marks, ref) == (2, 1)
    assert matches(marks, ref.iloc[0:0]) == (0, 0)
