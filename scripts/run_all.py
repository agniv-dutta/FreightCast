from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print(">", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)


def main() -> None:
    py = sys.executable
    log_lines: list[str] = []
    log_lines.append(f"# run_all evidence\n\n- UTC: {datetime.now(timezone.utc).isoformat()}\n")

    steps = [
        ([py, "-m", "pytest", "-q"], "pytest"),
        ([py, "-m", "freight_rate.cv_train"], "cv_train"),
        ([py, "-m", "freight_rate.december"], "december"),
        ([py, "score.py", "--predictions", "outputs/validation_predictions.csv", "--december-predictions", "outputs/december_chart_inputs_completed.csv", "--output-dir", "outputs/scorer_results"], "score"),
        ([py, "-m", "freight_rate.plot_error_analysis"], "plot_error_analysis"),
        ([py, "-m", "freight_rate.error_analysis"], "error_analysis"),
        ([py, "-m", "freight_rate.prompt10_artifacts"], "prompt10_artifacts"),
        ([py, "-m", "freight_rate.conformal_intervals"], "conformal_intervals"),
        ([py, "-m", "freight_rate.perturbation_tests"], "perturbation_tests"),
        ([py, "-m", "freight_rate.shap_analysis"], "shap_analysis"),
        ([py, "-m", "freight_rate.e2_city_effect_surface"], "e2_city_effect_surface"),
        ([py, "-m", "freight_rate.e3_market_regime"], "e3_market_regime"),
        ([py, "-m", "freight_rate.e4_recency_weighting"], "e4_recency_weighting"),
        ([py, "-m", "freight_rate.e5_stacker"], "e5_stacker"),
        ([py, "-m", "freight_rate.e6_objectives_grid"], "e6_objectives_grid"),
        ([py, "-m", "freight_rate.e7_explainability_pack"], "e7_explainability_pack"),
        ([py, "-m", "freight_rate.mlflow_tracking"], "mlflow_tracking"),
        ([py, "-m", "service.drift_check"], "drift_check"),
        ([py, "-m", "freight_rate.make_report_docx"], "make_report_docx"),
        ([py, "-m", "freight_rate.make_report_pdf"], "make_report_pdf"),
    ]

    failures: list[str] = []
    for cmd, name in steps:
        try:
            run(cmd)
            log_lines.append(f"- PASS: `{name}`")
        except subprocess.CalledProcessError as e:
            log_lines.append(f"- FAIL: `{name}` (exit {e.returncode})")
            failures.append(name)

    (ROOT / "reports" / "run_all_evidence.md").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit(f"run_all had failures: {failures}")
    print("Done. Wrote reports/run_all_evidence.md")


if __name__ == "__main__":
    main()
