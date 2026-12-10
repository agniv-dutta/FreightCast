from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print(">", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)


def main() -> None:
    py = sys.executable
    run([py, "-m", "pytest", "-q"])
    run([py, "-m", "freight_rate.cv_train"])
    run([py, "-m", "freight_rate.december"])
    run([py, "score.py", "--predictions", "outputs/validation_predictions.csv", "--december-predictions", "outputs/december_chart_inputs_completed.csv", "--output-dir", "outputs/scorer_results"])
    run([py, "-m", "freight_rate.plot_error_analysis"])
    run([py, "-m", "freight_rate.error_analysis"])
    run([py, "-m", "freight_rate.perturbation_tests"])
    run([py, "-m", "freight_rate.make_report_docx"])
    run([py, "-m", "freight_rate.make_report_pdf"])
    print("Done.")


if __name__ == "__main__":
    main()
