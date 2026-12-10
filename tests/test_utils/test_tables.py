import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_ind

from mobgap.utils.tables import StatsFunctions


def test_pairwise_tests_returns_p_value_for_reference_comparison():
    data = pd.DataFrame({"group": ["reference"] * 5 + ["other"] * 5, "value": [1, 2, 3, 4, 5, 2, 3, 4, 5, 6]})

    comparisons = StatsFunctions.pairwise_tests(data, "value", "group", "reference")

    assert list(comparisons.index) == ["reference", "other"]
    assert comparisons.index.name == "version"
    assert np.isnan(comparisons["reference"]["T"])
    assert np.isnan(comparisons["reference"]["p"])
    expected_t, expected_p = ttest_ind([1, 2, 3, 4, 5], [2, 3, 4, 5, 6], equal_var=True)
    assert comparisons["other"]["T"] == pytest.approx(expected_t)
    assert comparisons["other"]["p"] == pytest.approx(expected_p)


def test_pairwise_tests_uses_welch_for_unequal_sizes_and_omits_nans():
    ref = [1.0, 2.0, np.nan, 4.0, 5.0]
    other = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    data = pd.DataFrame({"group": ["reference"] * len(ref) + ["other"] * len(other), "value": ref + other})

    comparisons = StatsFunctions.pairwise_tests(data, "value", "group", "reference")

    expected_t, expected_p = ttest_ind([1.0, 2.0, 4.0, 5.0], other, equal_var=False)
    assert comparisons["other"]["T"] == pytest.approx(expected_t)
    assert comparisons["other"]["p"] == pytest.approx(expected_p)


def test_pairwise_tests_missing_reference_and_single_group():
    data = pd.DataFrame({"group": ["a", "a", "b", "b"], "value": [1.0, 2.0, 3.0, 4.0]})
    missing = StatsFunctions.pairwise_tests(data, "value", "group", "reference")
    assert missing.isna().all()

    single = pd.DataFrame({"group": ["reference"] * 3, "value": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="at least two unique values"):
        StatsFunctions.pairwise_tests(single, "value", "group", "reference")
