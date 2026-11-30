"""The holdout's verdict logic (scripts/p7_holdout.py): Holm families, the better/worse rule
of Q2 and Q3, and the desk-usable flag of Q1. The rest of the script is checked end to end
by its rehearsal on development data, which must reproduce the freeze's scores."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import p7_holdout as ho  # noqa: E402


def test_calibration_verdict_applies_holm_and_names_the_failure():
    cal = {"long_rate_var99": 0.02, "long_p_var99": 0.001, "long_p_var975": 0.5, "long_p_es975": 0.6,
           "short_p_var99": 0.7, "short_p_var975": 0.8, "short_p_es975": 0.9}
    v = ho.calibration_verdict(cal)
    assert v["calibration_verdict"] == "not calibrated: long var99"
    assert v["long_p_var99_holm"] == 0.006
    cal["long_p_var99"] = 0.03                     # significant alone, not after Holm over six
    assert ho.calibration_verdict(cal)["calibration_verdict"] == "calibrated"


def dm(p_less, mean_diff):
    from scipy import stats
    t = stats.norm.ppf(p_less)
    return {"mean_diff": mean_diff, "t": t, "p_less": p_less, "p": 2 * stats.norm.sf(abs(t))}


def test_ranking_uses_one_sided_holm_for_better_and_two_sided_for_worse():
    """One-sided p 0.01 is "better" after Holm over three (0.03); its two-sided p (0.02)
    would not be (0.06). A baseline the engine clearly loses to is "worse"; a near tie is
    "not detectably better"."""
    v = ho.ranking_verdicts({"B1": dm(0.01, -0.02), "B2": dm(0.6, 0.001), "B3": dm(0.9999, 0.05)})
    assert v["verdict_vs_B1"] == "better"
    assert v["verdict_vs_B2"] == "not detectably better"
    assert v["verdict_vs_B3"] == "worse"
    assert v["gain_vs_B1"] == 0.02


def test_desk_usable_needs_every_condition():
    t = pd.DataFrame({"kupiec_p_var99_holm": [0.5, 0.01, 0.5, 0.5, 0.5],
                      "christoffersen_cc_p_var99_holm": [0.5, 0.5, 0.01, 0.5, 0.5],
                      "as_p_975_holm": [0.5, 0.5, 0.5, np.nan, 0.5],
                      "tl_red": [0.0, 0.0, 0.0, 0.0, 0.004]})
    assert ho.desk_usable(t).tolist() == [True, False, False, True, False]


def test_holm_skips_tests_that_could_not_be_computed():
    out = ho.holm_nan([0.01, np.nan, 0.04])
    assert np.isnan(out[1]) and out[0] == 0.02 and out[2] == 0.04
