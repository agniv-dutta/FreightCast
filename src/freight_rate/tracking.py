from __future__ import annotations

import importlib.metadata
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


MODEL_NAME = "freight-rate"
MODEL_ALIAS = "champion"


def _tracking_uri() -> str:
    uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if not uri:
        raise RuntimeError(
            "MLFLOW_TRACKING_URI is required; set it to the MLflow server URL "
            "or a local file:// tracking directory."
        )
    return uri


def configure_tracking(experiment_name: str = "freightcast") -> Any:
    """Configure MLflow and fail clearly if the configured tracking service is down."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    uri = _tracking_uri()
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise RuntimeError(
            "MLflow tracking is required; install the project requirements."
        ) from exc

    mlflow.set_tracking_uri(uri)
    parsed = urlparse(uri)
    if parsed.scheme in {"http", "https"}:
        health_url = uri.rstrip("/") + "/health"
        try:
            with urllib.request.urlopen(health_url, timeout=3) as response:
                body = response.read().decode("utf-8", errors="replace").strip()
                if response.status != 200 or body.upper() != "OK":
                    raise RuntimeError(
                        f"MLflow server health check failed at {health_url}: "
                        f"HTTP {response.status}, body={body!r}"
                    )
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(
                f"MLflow tracking server is unreachable at {uri!r}; "
                f"health check {health_url} failed: {exc}"
            ) from exc
    elif parsed.scheme not in {"file", "sqlite"}:
        raise RuntimeError(
            f"Unsupported MLFLOW_TRACKING_URI scheme {parsed.scheme!r}; "
            "use an http(s), sqlite://, or file:// URI."
        )

    try:
        mlflow.set_experiment(experiment_name)
        MlflowClient(tracking_uri=uri).search_experiments(max_results=1)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot access MLflow tracking store at {uri!r}: {exc}"
        ) from exc
    return mlflow


def log_run_environment(mlflow: Any) -> None:
    """Log repository revision and installed package versions to the active run."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Unable to determine git commit for MLflow run: {exc}") from exc

    mlflow.set_tag("git.commit", commit)
    for package in (
        "catboost",
        "lightgbm",
        "mlflow",
        "numpy",
        "optuna",
        "pandas",
        "scikit-learn",
        "scipy",
    ):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
        mlflow.log_param(f"package.{package.replace('-', '_')}", version)


def log_training_artifacts(mlflow: Any, root: Path) -> None:
    """Log generated OOF data, model artifact, and figures for the active recipe."""
    candidates = (
        root / "outputs" / "oof_predictions.parquet",
        root / "artifacts" / "model_artifacts.joblib",
    )
    for path in candidates:
        if path.is_file():
            mlflow.log_artifact(str(path), artifact_path="training")
    figures = root / "reports" / "figures"
    if figures.is_dir():
        figure_paths = [path for path in figures.rglob("*") if path.is_file()]
        if figure_paths:
            mlflow.log_artifacts(str(figures), artifact_path="figures")


def register_final_model(mlflow: Any, root: Path) -> tuple[int, str]:
    """Log/register the final pipeline and set the champion model alias."""
    from mlflow.tracking import MlflowClient

    artifact_path = root / "artifacts" / "model_artifacts.joblib"
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Final model artifact not found: {artifact_path}")

    from .mlflow_model import FreightRateModel

    model_info = mlflow.pyfunc.log_model(
        artifact_path="model",
        python_model=FreightRateModel(),
        artifacts={"model_artifacts": str(artifact_path)},
        code_paths=[str(root / "src")],
        registered_model_name=MODEL_NAME,
        pip_requirements=[
            f"mlflow=={importlib.metadata.version('mlflow')}",
            f"numpy=={importlib.metadata.version('numpy')}",
            f"pandas=={importlib.metadata.version('pandas')}",
            f"scikit-learn=={importlib.metadata.version('scikit-learn')}",
            f"joblib=={importlib.metadata.version('joblib')}",
            f"catboost=={importlib.metadata.version('catboost')}",
            f"lightgbm=={importlib.metadata.version('lightgbm')}",
        ],
    )
    client = MlflowClient(tracking_uri=_tracking_uri())
    version = str(model_info.registered_model_version)
    if not version or version == "None":
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        if not versions:
            raise RuntimeError(f"MLflow did not create a version for {MODEL_NAME!r}")
        version = str(max(versions, key=lambda item: int(item.version)).version)
    client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, version)
    return int(version), model_info.run_id


def log_optuna_trial_callback(mlflow: Any, fold_name: str, model_name: str):
    """Build an Optuna callback that records each trial as a child of its fold run."""
    def callback(study: Any, trial: Any) -> None:
        with mlflow.start_run(
            run_name=f"optuna-{model_name}-{fold_name}-trial-{trial.number}",
            nested=True,
        ):
            mlflow.set_tags(
                {
                    "run.type": "optuna_trial",
                    "fold": fold_name,
                    "model": model_name,
                    "trial.number": str(trial.number),
                    "trial.state": trial.state.name,
                }
            )
            mlflow.log_params(
                {key: value for key, value in trial.params.items()}
            )
            if trial.value is not None:
                mlflow.log_metric("objective", float(trial.value))

    return callback


def start_fold_run(mlflow: Any, fold: Any) -> Any:
    """Start an active fold child run; Optuna trial runs become its children."""
    run = mlflow.start_run(run_name=f"fold-{fold.name}", nested=True)
    mlflow.set_tags({"run.type": "fold", "fold": fold.name})
    mlflow.log_params(
        {
            "train_rows": int(len(fold.train_idx)),
            "validation_rows": int(len(fold.valid_idx)),
        }
    )
    return run


def finish_fold_run(mlflow: Any, fold: Any, metrics: list[dict[str, Any]]) -> None:
    """Log fold metrics and close its active child run."""
    for result in metrics:
        if result.get("fold") != fold.name:
            continue
        model_name = re.sub(
            r"[^A-Za-z0-9_./ -]", "_", str(result.get("model", "model"))
        )
        for key in ("mae", "mape", "rmse", "r2"):
            value = result.get(key)
            if value is not None:
                mlflow.log_metric(f"{model_name}.{key}", float(value))
    mlflow.end_run()
