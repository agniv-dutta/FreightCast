from __future__ import annotations

from datetime import datetime
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch

from . import config


def _write_wrapped(c: canvas.Canvas, text: str, x: float, y: float, max_width: float, leading: float = 11) -> float:
    # very simple wrap
    words = text.split()
    line = ""
    for w in words:
        test = (line + " " + w).strip()
        if c.stringWidth(test, "Helvetica", 9) > max_width and line:
            c.drawString(x, y, line)
            y -= leading
            line = w
        else:
            line = test
    if line:
        c.drawString(x, y, line)
        y -= leading
    return y


def build_pdf(out_path: Path | None = None) -> Path:
    out_path = out_path or (config.PATHS.reports_dir / "final_report.pdf")
    c = canvas.Canvas(str(out_path), pagesize=letter)
    width, height = letter
    y = height - 0.5 * inch

    c.setFont("Helvetica-Bold", 14)
    c.drawString(0.5 * inch, y, "Freight Rate Prediction - Final Report")
    y -= 14
    c.setFont("Helvetica", 8)
    c.drawString(0.5 * inch, y, f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    y -= 12
    c.drawString(0.5 * inch, y, f"Repo: {config.PATHS.root}")
    y -= 18

    sections = [
        ("1. Problem and data overview", "Train 48k (2025-01-01..2025-10-31), Validation 12k (2025-11-01..2025-12-31), December chart 31 rows (Lexington->Fort Wayne)."),
        ("2. Split approach", "Forward-chaining temporal CV (F1-F4) as in reports/split_design.md; no random split. Cold-start risk from 8 unseen cities in validation."),
        ("3. Data fixes", "Negative weights abs+flag, equip-median impute for missing weights, market_index same-date median impute+flag, distance anomaly flags; log1p(target)."),
        ("4. Models", "Baselines + LogRidge + LogHGB (sklearn) on log(rate). See reports/baseline_results.md and reports/model_comparison.md."),
        ("5. Outputs", "outputs/validation_predictions.csv (template order), outputs/december_chart_inputs_completed.csv, scored via score.py."),
    ]

    c.setFont("Helvetica", 9)
    for title, body in sections:
        if y < 1.5 * inch:
            c.showPage()
            y = height - 0.5 * inch
            c.setFont("Helvetica", 9)
        c.setFont("Helvetica-Bold", 11)
        c.drawString(0.5 * inch, y, title)
        y -= 12
        c.setFont("Helvetica", 9)
        y = _write_wrapped(c, body, 0.6 * inch, y, width - 1.2 * inch)
        y -= 6

    # chart
    chart = config.PATHS.root / "outputs" / "scorer_results" / "candidate_december.png"
    if chart.exists():
        if y < 3.5 * inch:
            c.showPage()
            y = height - 0.5 * inch
        c.setFont("Helvetica-Bold", 11)
        c.drawString(0.5 * inch, y, "6. December chart (from score.py)")
        y -= 12
        try:
            c.drawImage(str(chart), 0.5 * inch, y - 2.8 * inch, width=6.5 * inch, height=2.6 * inch, preserveAspectRatio=True)
            y -= 2.9 * inch
        except Exception as e:
            c.setFont("Helvetica", 8)
            c.drawString(0.5 * inch, y, f"Could not embed chart: {e}")
            y -= 12
    else:
        c.setFont("Helvetica", 8)
        c.drawString(0.5 * inch, y, f"Missing chart: {chart}")
        y -= 12

    y -= 6
    c.setFont("Helvetica-Bold", 11)
    c.drawString(0.5 * inch, y, "7. Limitations")
    y -= 12
    c.setFont("Helvetica", 9)
    y = _write_wrapped(c, "Short history (10 months), no December in train, unseen cities in validation, distance anomalies, and model is a baseline ensemble path (sklearn HGB) pending full LightGBM/CatBoost+Optuna+blending. See reports/final_report.md for details.", 0.6 * inch, y, width - 1.2 * inch)

    c.save()
    return out_path


if __name__ == "__main__":
    p = build_pdf()
    print(f"Wrote {p}")
