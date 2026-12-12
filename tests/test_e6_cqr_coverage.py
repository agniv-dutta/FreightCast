import pandas as pd

from freight_rate import config


def test_cqr_overall_coverage_is_within_three_points_on_final_holdout():
    coverage_path = config.PATHS.reports_dir / "e6_cqr_coverage.csv"
    coverage = pd.read_csv(coverage_path)
    overall = coverage.loc[coverage["group"] == "overall"].iloc[0]

    assert str(overall["holdout_fold"]).startswith("F4")
    assert float(overall["target"]) == 0.80
    assert abs(float(overall["coverage_after"]) - 0.80) <= 0.03
