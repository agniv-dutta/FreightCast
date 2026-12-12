#!/usr/bin/env python3
"""Verify the requested deliverables and report every failed check."""
from __future__ import annotations

import ast
import csv
import json
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Callable


ROOT = Path(__file__).resolve().parents[1]


class CheckError(Exception):
    """A deliverable did not meet its required content assertion."""


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise CheckError(f"missing file: {path.relative_to(ROOT)}")
    return path


def read_text(path: Path) -> str:
    require_file(path)
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise CheckError(f"cannot read {path.relative_to(ROOT)}: {exc}") from exc


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    require_file(path)
    try:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise CheckError("CSV has no header")
            headers = [header.strip() for header in reader.fieldnames]
            rows = [
                {
                    (key or "").strip(): (value or "").strip()
                    for key, value in row.items()
                }
                for row in reader
            ]
    except (OSError, UnicodeError, csv.Error) as exc:
        raise CheckError(f"cannot read {path.relative_to(ROOT)}: {exc}") from exc
    return headers, rows


def normalized_headers(headers: list[str]) -> dict[str, str]:
    return {header.strip().lower(): header for header in headers}


def read_train_lanes() -> tuple[list[str], Counter[str]]:
    candidates = [
        ROOT / "data" / "raw" / "train_test.csv",
        ROOT / "data" / "raw" / "train-test.csv",
        ROOT / "train-test.csv",
    ]
    train_path = next((path for path in candidates if path.is_file()), None)
    if train_path is None:
        raise CheckError(
            "missing full training CSV (expected data/raw/train_test.csv, "
            "data/raw/train-test.csv, or train-test.csv)"
        )
    headers, rows = read_csv(train_path)
    columns = normalized_headers(headers)
    if not {"pickup", "delivery"}.issubset(columns):
        raise CheckError(
            f"{train_path.relative_to(ROOT)} must contain pickup and delivery columns"
        )
    lanes = Counter(
        canonical_lane(row[columns["pickup"]], row[columns["delivery"]])
        for row in rows
        if row.get(columns["pickup"], "").strip()
        and row.get(columns["delivery"], "").strip()
    )
    if not lanes:
        raise CheckError(f"{train_path.relative_to(ROOT)} has no usable train lanes")
    return headers, lanes


def canonical_city(value: str) -> str:
    return " ".join(value.strip().lower().split())


def canonical_lane(pickup: str, delivery: str) -> str:
    return f"{canonical_city(pickup)} -> {canonical_city(delivery)}"


def parse_lane(value: str) -> str | None:
    normalized = value.strip().lower()
    for separator in ("->", "→", " to ", "|"):
        if separator in normalized:
            pickup, delivery = normalized.split(separator, 1)
            if pickup.strip() and delivery.strip():
                return canonical_lane(pickup, delivery)
    return None


def numeric(value: str, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise CheckError(f"{label} is not numeric: {value!r}") from exc
    if not math.isfinite(result):
        raise CheckError(f"{label} is not finite: {value!r}")
    return result


def report(name: str, error: Exception | None = None, reason: str = "") -> bool:
    if error is not None:
        print(f"FAIL: {name} - {error}")
        return False
    print(f"PASS: {name} - {reason}")
    return True


def check_q1() -> str:
    path = ROOT / "reports" / "e6_catboost_quantile_results.csv"
    headers, rows = read_csv(path)
    columns = normalized_headers(headers)
    required = {"alpha", "pinball_loss", "coverage"}
    missing = required - set(columns)
    if missing:
        raise CheckError(f"missing required columns: {', '.join(sorted(missing))}")
    alphas = {
        round(numeric(row[columns["alpha"]], "alpha"), 1)
        for row in rows
        if row.get(columns["alpha"], "").strip()
    }
    missing_alphas = {0.1, 0.5, 0.9} - alphas
    if missing_alphas:
        raise CheckError(f"missing alpha rows: {sorted(missing_alphas)}")
    if not rows:
        raise CheckError("CSV has a header but no data rows")
    return f"{len(rows)} rows; alpha 0.1/0.5/0.9 and pinball_loss/coverage present"


def check_q2() -> str:
    path = ROOT / "reports" / "e6_cqr_coverage.csv"
    headers, rows = read_csv(path)
    columns = normalized_headers(headers)
    required = {"group", "coverage_before", "coverage_after", "target"}
    missing = required - set(columns)
    if missing:
        raise CheckError(f"missing required columns: {', '.join(sorted(missing))}")
    if not rows:
        raise CheckError("CSV has a header but no data rows")

    group_col = columns["group"]
    groups = {row.get(group_col, "").strip().lower() for row in rows}
    overall_rows = [
        row for row in rows
        if row.get(group_col, "").strip().lower() in {"overall", "all", "total"}
    ]
    if not overall_rows:
        raise CheckError("no group=overall (or all/total) row")

    train_path = next(
        path for path in [
            ROOT / "data" / "raw" / "train_test.csv",
            ROOT / "data" / "raw" / "train-test.csv",
            ROOT / "train-test.csv",
        ] if path.is_file()
    )
    train_headers, train_rows = read_csv(train_path)
    train_columns = normalized_headers(train_headers)
    equipment_values = {
        row[train_columns["equipment"]].strip().lower()
        for row in train_rows
        if row.get(train_columns.get("equipment", ""), "").strip()
    } if "equipment" in train_columns else set()
    if not equipment_values:
        raise CheckError("full train CSV has no equipment values to verify")

    equipment_groups = {
        value for value in groups
        if "equipment" in value or value.startswith(("equip:", "eq:"))
    }
    equipment_groups.update(
        group for group in groups if group in equipment_values
    )
    missing_equipment = {
        value for value in equipment_values
        if not any(
            group == value
            or (
                re.search(r"(?:equipment|equip|eq)\s*[:=_-]\s*(.+)", group)
                and re.search(
                    r"(?:equipment|equip|eq)\s*[:=_-]\s*(.+)", group
                ).group(1).strip() == value
            )
            for group in equipment_groups
        )
    }
    if missing_equipment:
        raise CheckError(
            f"missing equipment coverage groups: {sorted(missing_equipment)}"
        )

    distance_groups = {
        group for group in groups
        if ("dist" in group or re.search(r"\d\s*(?:-|–|to|,)\s*\d", group))
        and group not in {"overall", "all", "total"}
    }
    expected_distance_buckets = {"0-250", "250-500", "500-1000", "1000-2000", "2000+"}
    missing_distance_buckets = {
        bucket for bucket in expected_distance_buckets
        if not any(bucket in group for group in distance_groups)
    }
    if missing_distance_buckets:
        raise CheckError(
            f"missing distance bucket coverage rows: {sorted(missing_distance_buckets)}"
        )

    overall = overall_rows[0]
    after = numeric(overall[columns["coverage_after"]], "overall coverage_after")
    target = numeric(overall[columns["target"]], "overall target")
    if after > 1 or target > 1:
        after /= 100
        target /= 100
    if abs(after - target) > 0.03:
        raise CheckError(
            f"overall coverage_after={after:.4f} is more than 3 percentage points "
            f"from target={target:.4f}"
        )
    return (
        f"{len(rows)} groups; overall within 3 points of target; "
        f"{len(equipment_values)} equipment and {len(distance_groups)} distance groups"
    )


def check_q3() -> str:
    path = ROOT / "reports" / "e6_q50_blend_decision.md"
    text = read_text(path)
    table_rows = [
        line.strip().lower()
        for line in text.splitlines()
        if line.strip().startswith("|") and line.count("|") >= 3
    ]
    if len(table_rows) < 3:
        raise CheckError("no metric table with header and data rows")
    table_text = "\n".join(table_rows)
    if not any(metric in table_rows[0] for metric in ("metric", "mae", "rmse", "pinball")):
        raise CheckError("metric table header has no metric/MAE/RMSE/pinball column")
    compact = re.sub(r"\s+", " ", table_text)
    if not re.search(r"without\s+q50", compact) or not re.search(r"with\s+q50", compact):
        raise CheckError("metric table must include both 'with q50' and 'without q50'")
    if not re.search(r"\b(?:ADOPT|REJECT)\b", text, re.IGNORECASE):
        raise CheckError("decision must contain the word ADOPT or REJECT")
    return "metric table compares with/without q50 and states ADOPT or REJECT"


def check_x1() -> str:
    explanation_path = ROOT / "reports" / "explainability.md"
    text = read_text(explanation_path)
    narratives = re.findall(r"^\s*\*\*Example\s+\d+\b", text, re.MULTILINE | re.IGNORECASE)
    if len(narratives) < 10:
        raise CheckError(f"found {len(narratives)} narratives; need at least 10")

    selection_path = ROOT / "reports" / "e7_lane_selection.csv"
    headers, rows = read_csv(selection_path)
    columns = normalized_headers(headers)
    if not rows:
        raise CheckError("lane selection CSV has no data rows")
    _, volumes = read_train_lanes()
    expected = [lane for lane, _ in volumes.most_common(10)]
    special_lane = canonical_lane("Lexington", "Fort Wayne")
    if special_lane not in expected:
        expected.append(special_lane)

    lane_column = next(
        (columns[key] for key in ("lane", "route") if key in columns), None
    )
    pickup_column = columns.get("pickup")
    delivery_column = columns.get("delivery")
    if lane_column is None and not (pickup_column and delivery_column):
        raise CheckError("lane selection needs a lane/route or pickup and delivery columns")
    volume_column = next(
        (
            columns[key]
            for key in (
                "volume", "count", "loads", "row_count", "n",
                "load_count", "frequency", "volume_count", "num_loads",
            )
            if key in columns
        ),
        None,
    )
    if volume_column is None:
        raise CheckError("lane selection has no volume/count column")

    selected: list[str] = []
    for row in rows:
        lane = (
            canonical_lane(row[pickup_column], row[delivery_column])
            if pickup_column and delivery_column
            else parse_lane(row.get(lane_column or "", ""))
        )
        if lane is None:
            raise CheckError(f"cannot parse lane selection row: {row}")
        selected.append(lane)
        recorded_volume = numeric(row.get(volume_column, ""), f"{lane} volume")
        expected_volume = volumes.get(lane, 0)
        if recorded_volume != expected_volume:
            raise CheckError(
                f"{lane} volume is {recorded_volume:g}, full train count is "
                f"{expected_volume}"
            )
    if len(selected) != len(set(selected)):
        raise CheckError("lane selection contains duplicate lanes")
    if selected != expected:
        raise CheckError(
            "lane selection does not match the full-train top 10 plus Lexington -> "
            f"Fort Wayne; expected {expected}, found {selected}"
        )

    figures_dir = ROOT / "reports" / "figures"
    required_figure_names: list[str] = []
    missing_figures: list[str] = []
    for lane in expected:
        slug = lane.replace(" ", "_").replace("->", "to").replace("/", "_")[:60]
        for prefix in ("e7_lane_timeseries_", "e7_lane_resid_"):
            filename = f"{prefix}{slug}.png"
            required_figure_names.append(filename)
            if not (figures_dir / filename).is_file():
                missing_figures.append(filename)
        shap_candidates = [
            path for path in figures_dir.glob("*.png")
            if "shap" in path.name.lower()
            and slug.lower() in path.name.lower()
            and re.search(r"\d{4}-\d{2}-\d{2}", path.name)
        ]
        shap_dates = {
            re.search(r"\d{4}-\d{2}-\d{2}", path.name).group(0)
            for path in shap_candidates
            if re.search(r"\d{4}-\d{2}-\d{2}", path.name)
        }
        if len(shap_dates) < 3:
            missing_figures.append(
                f"3 date-specific SHAP PNGs for {slug} "
                "(expected e7_lane_*shap*<lane>*YYYY-MM-DD*.png)"
            )
    if missing_figures:
        raise CheckError("missing lane figures: " + "; ".join(missing_figures))
    return (
        f"{len(narratives)} narratives; exact full-train top lanes verified; "
        f"{len(required_figure_names)} actual/pred and residual PNGs plus 3-date SHAP "
        "figures per lane"
    )


def check_x2() -> str:
    figures = ROOT / "reports" / "figures"
    names = [
        "e7_pdp_band_log_distance.png",
        "e7_pdp_band_weight.png",
        "e7_pdp_band_market_index.png",
        "e7_pdp_band_quote_signal.png",
        "e7_interaction_equipment_distance.png",
        "e7_interaction_mi_distance.png",
    ]
    missing = [name for name in names if not (figures / name).is_file()]
    if missing:
        raise CheckError(f"missing required PDP/ICE or interaction PNGs: {missing}")
    return f"all {len(names)} required PNG files exist"


def check_s1() -> str:
    loadtest_dir = ROOT / "loadtest"
    locust = loadtest_dir / "locustfile.py"
    hey_scripts = [
        *loadtest_dir.glob("hey*"),
        *loadtest_dir.glob("run_hey*"),
    ]
    if not locust.is_file() and not any(path.is_file() for path in hey_scripts):
        raise CheckError("missing loadtest/locustfile.py or a hey script")
    if locust.is_file() and not locust.read_text(encoding="utf-8").strip():
        raise CheckError("loadtest/locustfile.py is empty")
    if not locust.is_file() and not any(
        path.is_file() and path.read_text(encoding="utf-8").strip()
        for path in hey_scripts
    ):
        raise CheckError("hey script is empty")

    stats_path = loadtest_dir / "results" / "stats.csv"
    stats_headers, stats_rows = read_csv(stats_path)
    stats_columns = normalized_headers(stats_headers)
    if not stats_rows:
        raise CheckError("stats.csv has a header but no result rows")
    if not any(
        key in stats_columns
        for key in ("name", "request", "endpoint", "method")
    ):
        raise CheckError("stats.csv lacks a request/endpoint/name column")
    if not any(
        key in stats_columns
        for key in ("request count", "requests", "total requests")
    ):
        raise CheckError("stats.csv lacks a request-count column")
    request_count_column = next(
        stats_columns[key]
        for key in ("request count", "requests", "total requests")
        if key in stats_columns
    )
    if not any(
        numeric(row.get(request_count_column, ""), "stats.csv request count") >= 0
        for row in stats_rows
    ):
        raise CheckError("stats.csv has no numeric request-count result")

    summary_path = loadtest_dir / "results" / "summary.md"
    summary = read_text(summary_path)
    lowered = summary.lower()
    for token in ("p50", "p95", "p99", "rps", "error rate"):
        if token not in lowered:
            raise CheckError(f"summary.md missing required metric: {token}")
    if not re.search(r"\bduration\s*=\s*60s\b", lowered):
        raise CheckError("summary.md does not contain duration=60s")
    if not re.search(r"\busers\s*=\s*50\b", lowered):
        raise CheckError("summary.md does not contain users=50")
    commands = re.findall(
        r"(?im)^\s*(?:\$\s*)?(?:command\s*:\s*)?`?((?:locust|hey)\b[^`\r\n]*)",
        summary,
    )
    if not commands or not any(
        ("locust" in command.lower() or "hey" in command.lower())
        and ("60" in command or "-u 50" in command or "--users 50" in command)
        for command in commands
    ):
        raise CheckError("summary.md must include the exact 60s/users=50 load-test command")
    return f"load-test script, populated stats.csv, metrics, parameters, and command verified"


def find_psi_values(value: object) -> list[tuple[str, float]]:
    found: list[tuple[str, float]] = []

    def add_feature_map(feature_map: object) -> None:
        if isinstance(feature_map, dict):
            for feature, item in feature_map.items():
                if isinstance(item, (int, float)) and not isinstance(item, bool):
                    found.append((str(feature), float(item)))
                else:
                    walk(item)
        elif isinstance(feature_map, list):
            for item in feature_map:
                walk(item)

    def walk(node: object) -> None:
        if isinstance(node, dict):
            feature_name = next(
                (
                    str(node[key]).strip()
                    for key in ("feature", "feature_name", "name")
                    if isinstance(node.get(key), str) and node[key].strip()
                ),
                None,
            )
            for key, item in node.items():
                key_lower = str(key).lower()
                if key_lower in {"psi_by_feature", "psi_per_feature", "psi_by_features"}:
                    add_feature_map(item)
                elif key_lower in {"psi", "psi_value"}:
                    if isinstance(item, (int, float)) and not isinstance(item, bool):
                        found.append((feature_name or "feature", float(item)))
                    else:
                        add_feature_map(item)
                else:
                    walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(value)
    return found


def check_s2() -> str:
    script = ROOT / "scripts" / "drift_check.py"
    require_file(script)
    report_path = ROOT / "reports" / "drift_run.json"
    require_file(report_path)
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CheckError(f"invalid drift_run.json: {exc}") from exc
    if not isinstance(data, dict):
        raise CheckError("drift_run.json root must be a JSON object")
    provenance = " ".join(
        str(data.get(key, ""))
        for key in ("script", "source_script", "command", "run_command")
    ).lower()
    if "drift_check.py" not in provenance:
        raise CheckError(
            "drift_run.json has no script/command provenance naming drift_check.py"
        )
    timestamp = next(
        (
            data[key]
            for key in ("generated_at", "run_at", "timestamp", "started_at", "completed_at")
            if key in data
        ),
        None,
    )
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise CheckError("drift_run.json has no run timestamp")
    psi_values = find_psi_values(data)
    feature_names = {name.strip().lower() for name, _ in psi_values if name.strip()}
    if len(feature_names) < 2:
        raise CheckError(
            f"expected PSI values for multiple features, found {len(feature_names)}"
        )
    if any(not math.isfinite(value) or value < 0 for _, value in psi_values):
        raise CheckError("PSI values must be finite and non-negative")
    return f"run provenance and timestamp present; PSI recorded for {len(feature_names)} features"


def _literal_rate_limit(tree: ast.AST) -> int | None:
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value = node.value
        if any(
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Attribute)
            and target.value.attr == "environ"
            and isinstance(target.slice, ast.Constant)
            and target.slice.value == "RATE_LIMIT_PER_MIN"
            for target in targets
        ):
            try:
                return int(ast.literal_eval(value))
            except (TypeError, ValueError):
                return None
    return None


def check_s3() -> str:
    path = ROOT / "tests" / "test_ratelimit.py"
    text = read_text(path)
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        raise CheckError(f"test file has syntax error: {exc}") from exc
    limit = _literal_rate_limit(tree)
    for function in (
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    ):
        calls = [
            node for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"post", "get", "put", "request"}
        ]
        response_names: list[str] = []
        for node in ast.walk(function):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
                continue
            call = node.value
            if isinstance(call.func, ast.Attribute) and call.func.attr in {
                "post", "get", "put", "request"
            }:
                response_names.extend(
                    target.id for target in node.targets if isinstance(target, ast.Name)
                )
        if limit is None or len(calls) != limit + 1 or len(response_names) != limit + 1:
            continue
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "sleep"
            for node in ast.walk(function)
        ):
            continue
        last_response = response_names[-1]
        asserts_429 = any(
            isinstance(node, ast.Assert)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Attribute)
            and node.test.left.attr == "status_code"
            and isinstance(node.test.left.value, ast.Name)
            and node.test.left.value.id == last_response
            and any(
                isinstance(comparator, ast.Constant) and comparator.value == 429
                for comparator in node.test.comparators
            )
            for node in ast.walk(function)
        )
        if asserts_429:
            return (
                f"{function.name} sends {limit + 1} requests with configured limit "
                "and asserts the final response is 429"
            )
    raise CheckError(
        "no test statically demonstrates limit+1 requests in one window and "
        "asserts that the last response is 429"
    )


def check_m1() -> str:
    compose_path = ROOT / "docker-compose.mlflow.yml"
    require_file(compose_path)
    compose = read_text(compose_path)
    if not re.search(r"(?m)^\s*services\s*:", compose):
        raise CheckError("docker-compose.mlflow.yml has no services definition")
    makefile = read_text(ROOT / "Makefile")
    for target in ("mlflow-up", "mlflow-ui"):
        if not re.search(rf"(?m)^{re.escape(target)}\s*:", makefile):
            raise CheckError(f"Makefile has no {target}: target")
    return "compose file contains services and both Makefile targets exist"


def check_m2() -> str:
    path = ROOT / "reports" / "mlflow_runs_export.csv"
    headers, rows = read_csv(path)
    if not rows:
        raise CheckError("MLflow export has no run rows")
    columns = normalized_headers(headers)
    parent_col = next(
        (
            columns[key]
            for key in (
                "tags.mlflow.parentrunid",
                "tags.mlflow.parent_run_id",
                "parent_run_id",
                "parentrunid",
            )
            if key in columns
        ),
        None,
    )
    name_col = next(
        (columns[key] for key in ("run_name", "tags.mlflow.runname", "name") if key in columns),
        None,
    )
    if parent_col is None or name_col is None:
        raise CheckError("export needs run_name and MLflow parent-run-id columns")
    parents = [row for row in rows if not row.get(parent_col, "").strip()]
    children = [row for row in rows if row.get(parent_col, "").strip()]
    fold_runs = [
        row for row in children
        if re.search(r"\bfold\b", row.get(name_col, ""), re.IGNORECASE)
        or re.search(r"\bfold[_ -]?\d+", " ".join(row.values()), re.IGNORECASE)
    ]
    optuna_runs = [
        row for row in children
        if "optuna" in " ".join(row.values()).lower()
    ]
    if not parents:
        raise CheckError("no parent/root run found")
    if len(fold_runs) < 4:
        raise CheckError(f"found {len(fold_runs)} child fold runs; need at least 4")
    if not optuna_runs:
        raise CheckError("no Optuna child run found")
    return (
        f"{len(parents)} parent run(s), {len(fold_runs)} child fold runs, "
        f"{len(optuna_runs)} Optuna child run(s)"
    )


def check_m3() -> str:
    text = read_text(ROOT / "docs" / "mlflow_registry.txt")
    if not re.search(r"\bfreight-rate\b", text):
        raise CheckError('registry text does not show model "freight-rate"')
    if not re.search(r"\balias\s*[:=]\s*[""']?champion\b", text, re.IGNORECASE):
        if not re.search(r"freight-rate.{0,160}champion|champion.{0,160}freight-rate", text, re.I | re.S):
            raise CheckError('registry text does not associate alias "champion" with "freight-rate"')
    return 'registry identifies model "freight-rate" and alias "champion"'


def run_command(name: str, command: list[str], timeout: int) -> str:
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CheckError(f"could not run {name}: {exc}") from exc
    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode:
        tail = "\n".join(output.splitlines()[-20:])
        raise CheckError(f"exit {result.returncode}; output tail:\n{tail or '(no output)'}")
    return output


def check_m4() -> str:
    test_path = ROOT / "tests" / "test_mlflow_logging.py"
    require_file(test_path)
    output = run_command(
        "tests/test_mlflow_logging.py",
        [sys.executable, "-m", "pytest", "tests/test_mlflow_logging.py", "-q"],
        300,
    )
    if not re.search(r"\b[1-9]\d*\s+passed\b", output, re.IGNORECASE):
        raise CheckError("pytest returned 0 but reported no passing tests")
    summary = next(
        (line.strip() for line in reversed(output.splitlines()) if " passed" in line),
        "test passed",
    )
    return f"tests/test_mlflow_logging.py passed ({summary})"


def check_r1() -> str:
    require_file(ROOT / "docs" / "clean_clone_make_all.log")
    text = read_text(ROOT / "docs" / "reproducibility.md")
    hashes = re.findall(r"(?i)\b[0-9a-f]{64}\b", text)
    if len(hashes) < 2:
        raise CheckError(f"found {len(hashes)} SHA-256 hashes; need at least 2")
    if hashes[0].lower() == hashes[1].lower():
        return "clean-clone log exists and first two SHA-256 hashes are equal"
    if re.search(r"(?im)^\s*#{1,6}\s*.*max[- ]abs[- ]diff|"
                 r"(?im)^\s*max[- ]abs[- ]diff\b", text):
        return "clean-clone log exists; differing hashes have an explicit max-abs-diff section"
    raise CheckError(
        f"first two hashes differ ({hashes[0][:12]} vs {hashes[1][:12]}) "
        "and no explicit max-abs-diff section exists"
    )


def split_markdown_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def check_a1() -> str:
    text = read_text(ROOT / "reports" / "audit.md")
    lines = text.splitlines()
    header_index = None
    header_cells: list[str] = []
    for index, line in enumerate(lines):
        if "|" not in line:
            continue
        cells = split_markdown_row(line)
        normalized = [cell.strip().lower() for cell in cells]
        if "status" in normalized:
            header_index = index
            header_cells = normalized
            break
    if header_index is None:
        raise CheckError("no Markdown audit table with a Status column")
    status_index = header_cells.index("status")
    test_index = next(
        (
            index for index, cell in enumerate(header_cells)
            if cell == "test"
            or ("test" in cell and ("path" in cell or "ref" in cell or "evidence" in cell))
        ),
        None,
    )
    justification_index = next(
        (
            index for index, cell in enumerate(header_cells)
            if any(word in cell for word in ("justification", "rationale", "reason", "notes"))
        ),
        None,
    )
    data_rows = 0
    for line in lines[header_index + 1:]:
        if "|" not in line:
            if data_rows:
                break
            continue
        cells = split_markdown_row(line)
        if cells and all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells):
            continue
        if len(cells) <= status_index:
            continue
        status = cells[status_index].strip().lower()
        if not status:
            continue
        data_rows += 1
        if status == "fixed":
            if test_index is None or test_index >= len(cells):
                raise CheckError(f"Fixed row has no test-path column: {line.strip()}")
            test_path = cells[test_index].strip()
            if not test_path or test_path in {"-", "n/a", "none"}:
                raise CheckError(f"Fixed row has no test path: {line.strip()}")
        elif status == "accepted":
            if justification_index is None or justification_index >= len(cells):
                raise CheckError("Accepted row has no justification/rationale column")
            justification = cells[justification_index].strip()
            if not justification or justification.lower() in {"-", "n/a", "none"}:
                raise CheckError(f"Accepted row has no justification: {line.strip()}")
        else:
            raise CheckError(f"unexpected audit status {status!r}: {line.strip()}")
    if not data_rows:
        raise CheckError("audit table has no data rows")
    return f"all {data_rows} audit rows are Fixed with test paths or Accepted with justification"


def check_g1() -> str:
    output = run_command(
        "score.py",
        [
            sys.executable,
            "score.py",
            "--predictions",
            "outputs/validation_predictions.csv",
            "--december-predictions",
            "outputs/december_chart_inputs_completed.csv",
            "--output-dir",
            "outputs/scorer_results",
        ],
        180,
    )
    tail = "\n".join(output.splitlines()[-3:])
    return f"score.py exited 0 on current outputs{': ' + tail if tail else ''}"


def check_g2() -> str:
    output = run_command("pytest -q", [sys.executable, "-m", "pytest", "-q"], 900)
    summary = next(
        (line.strip() for line in reversed(output.splitlines()) if " passed" in line),
        "",
    )
    if not summary:
        raise CheckError("pytest returned 0 but no passed-test summary was reported")
    return f"full test suite passed ({summary})"


CHECKS: list[tuple[str, Callable[[], str]]] = [
    ("Q1", check_q1),
    ("Q2", check_q2),
    ("Q3", check_q3),
    ("X1", check_x1),
    ("X2", check_x2),
    ("S1", check_s1),
    ("S2", check_s2),
    ("S3", check_s3),
    ("M1", check_m1),
    ("M2", check_m2),
    ("M3", check_m3),
    ("M4", check_m4),
    ("R1", check_r1),
    ("A1", check_a1),
    ("G1", check_g1),
    ("G2", check_g2),
]


def main() -> int:
    results: list[bool] = []
    for name, check in CHECKS:
        try:
            results.append(report(name, reason=check()))
        except Exception as exc:
            results.append(report(name, error=exc))
    passed = sum(results)
    failed = len(results) - passed
    print(f"\nVerification complete: {passed} passed, {failed} failed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
