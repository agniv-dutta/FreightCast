from __future__ import annotations

from datetime import datetime
from pathlib import Path

from docx import Document
from docx.shared import Inches

from . import config


def _read_text(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return f"(missing: {path.name})"


def build_docx(out_path: Path | None = None) -> Path:
    out_path = out_path or (config.PATHS.reports_dir / "final_report.docx")
    doc = Document()
    doc.add_heading("Freight Rate Prediction - Final Report", level=0)
    doc.add_paragraph(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    doc.add_paragraph(f"Repo root: {config.PATHS.root}")

    doc.add_heading("1. Problem and data overview", level=1)
    doc.add_paragraph(
        "Train: data/raw/train_test.csv (48,000 rows, 2025-01-01..2025-10-31, has posted_rate). "
        "Validation: data/raw/validation.csv (12,000 rows, 2025-11-01..2025-12-31). "
        "December chart: data/raw/december_chart_inputs.csv (31 fixed rows)."
    )

    doc.add_heading("2. Validation and split approach", level=1)
    doc.add_paragraph(_read_text(config.PATHS.reports_dir / "split_design.md"))

    doc.add_heading("3. Data-quality issues and fixes", level=1)
    doc.add_paragraph(_read_text(config.PATHS.reports_dir / "eda_findings.md"))

    doc.add_heading("4. Baselines (temporal CV)", level=1)
    doc.add_paragraph(_read_text(config.PATHS.reports_dir / "baseline_results.md"))

    doc.add_heading("5. Model comparison (temporal CV)", level=1)
    doc.add_paragraph(_read_text(config.PATHS.reports_dir / "model_comparison.md"))

    doc.add_heading("6. Error analysis (plots)", level=1)
    doc.add_paragraph(_read_text(config.PATHS.reports_dir / "error_analysis.md"))
    figs_dir = config.PATHS.reports_dir / "figures"
    for name in ["oof_residuals_vs_pred.png", "oof_abs_error_by_equipment.png", "oof_abs_error_by_fold.png"]:
        p = figs_dir / name
        if p.exists():
            doc.add_heading(name, level=2)
            doc.add_picture(str(p), width=Inches(6.0))

    doc.add_heading("7. December chart", level=1)
    doc.add_paragraph(
        "The following chart was produced by score.py using outputs/december_chart_inputs_completed.csv:"
    )
    chart = config.PATHS.root / "outputs" / "scorer_results" / "candidate_december.png"
    if chart.exists():
        doc.add_picture(str(chart), width=Inches(6.5))
    else:
        doc.add_paragraph(f"(missing chart: {chart})")

    doc.add_heading("8. Limitations and next steps", level=1)
    doc.add_paragraph(_read_text(config.PATHS.reports_dir / "final_report.md"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


if __name__ == "__main__":
    p = build_docx()
    print(f"Wrote {p}")
