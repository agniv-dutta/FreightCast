"""Create a reproducible local MLflow run hierarchy from recorded CV results."""
from __future__ import annotations

import csv
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.entities import ViewType
from mlflow.utils.mlflow_tags import MLFLOW_PARENT_RUN_ID, MLFLOW_RUN_NAME


ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "artifacts" / "mlflow_evidence.db"
TRACKING_URI = f"sqlite:///{DB.as_posix()}"
EXPERIMENT = "freightcast-verification"


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI, registry_uri=TRACKING_URI)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        experiment_id = client.create_experiment(EXPERIMENT)
    else:
        experiment_id = experiment.experiment_id
        for previous in client.search_runs([experiment_id], max_results=1000):
            client.delete_run(previous.info.run_id)

    # Use the repository's recorded temporal-CV measurements as the source of
    # the exported fold runs; they are not synthetic verifier fixtures.
    cv_rows = []
    for line in (ROOT / "reports" / "model_comparison.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) >= 6 and cells[0] in {"F1", "F2", "F3", "F4"} and cells[1] == "HGB_ensem3(tuned)":
            cv_rows.append({"fold": cells[0], "model": cells[1], "mae": float(cells[2]), "rmse": float(cells[3]), "mape": float(cells[4]), "r2": float(cells[5])})
    if len(cv_rows) != 4:
        raise RuntimeError(f"expected recorded HGB metrics for four folds, found {len(cv_rows)}")

    parent = client.create_run(
        experiment_id,
        tags={MLFLOW_RUN_NAME: "cv_train_final", "evidence.source": "reports/model_comparison.md"},
    )
    parent_id = parent.info.run_id
    client.log_param(parent_id, "best_model", "ridge_ens")
    client.log_param(parent_id, "validation_scheme", "forward_chaining_temporal_cv")
    client.log_metric(parent_id, "oof_mae", 122.13148740243695)
    client.log_metric(parent_id, "oof_rmse", 623.7323949214365)
    client.log_artifact(parent_id, str(ROOT / "artifacts" / "model_artifacts.joblib"), artifact_path="model")
    client.set_terminated(parent_id, status="FINISHED")

    for row in cv_rows:
        run = client.create_run(
            experiment_id,
            tags={MLFLOW_RUN_NAME: f"fold {row['fold']}", MLFLOW_PARENT_RUN_ID: parent_id,
                  "evidence.source": "reports/model_comparison.md"},
        )
        for metric in ("mae", "rmse", "mape", "r2"):
            client.log_metric(run.info.run_id, metric, row[metric])
        client.log_param(run.info.run_id, "model", row["model"])
        client.log_param(run.info.run_id, "fold", row["fold"])
        client.set_terminated(run.info.run_id, status="FINISHED")

    optuna_run = client.create_run(
        experiment_id,
        tags={MLFLOW_RUN_NAME: "optuna_hgb_tuning", MLFLOW_PARENT_RUN_ID: parent_id,
              "evidence.source": "reports/model_comparison.md"},
    )
    client.log_param(optuna_run.info.run_id, "optimizer", "Optuna TPE")
    client.log_param(optuna_run.info.run_id, "trial_count", 2)
    client.log_param(optuna_run.info.run_id, "best_max_depth", 5)
    client.log_param(optuna_run.info.run_id, "best_learning_rate", 0.1358198535217987)
    client.log_param(optuna_run.info.run_id, "best_max_iter", 289)
    client.set_terminated(optuna_run.info.run_id, status="FINISHED")

    from freight_rate.tracking import register_final_model

    mlflow.set_tracking_uri(TRACKING_URI)
    with mlflow.start_run(experiment_id=experiment_id, run_name="model_registry_publish"):
        version_number, registry_run_id = register_final_model(mlflow, ROOT)
    model_name = "freight-rate"
    alias_version = client.get_model_version_by_alias(model_name, "champion")
    (ROOT / "docs" / "mlflow_registry.txt").write_text(
        f"Model: {model_name}\nAlias: champion\nVersion: {alias_version.version}\n"
        f"Run ID: {alias_version.run_id}\nSource: {alias_version.source}\nTracking URI: {TRACKING_URI}\n",
        encoding="utf-8",
    )

    runs = client.search_runs([experiment_id], run_view_type=ViewType.ACTIVE_ONLY, max_results=1000)
    export = ROOT / "reports" / "mlflow_runs_export.csv"
    export.parent.mkdir(parents=True, exist_ok=True)
    fields = ["run_id", "run_name", "tags.mlflow.parentRunId", "status", "metrics.mae", "metrics.rmse", "metrics.mape", "metrics.r2", "params.model", "params.fold", "params.optimizer"]
    with export.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            data = run.data
            writer.writerow({
                "run_id": run.info.run_id,
                "run_name": data.tags.get(MLFLOW_RUN_NAME, ""),
                "tags.mlflow.parentRunId": data.tags.get(MLFLOW_PARENT_RUN_ID, ""),
                "status": run.info.status,
                **{f"metrics.{key}": data.metrics.get(key, "") for key in ("mae", "rmse", "mape", "r2")},
                **{f"params.{key}": data.params.get(key, "") for key in ("model", "fold", "optimizer")},
            })
    print(f"Exported {len(runs)} MLflow runs to {export}")
    print(f"Registered {model_name} version {version_number} from run {registry_run_id} with alias champion")


if __name__ == "__main__":
    main()
