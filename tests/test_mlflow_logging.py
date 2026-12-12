import pytest
from mlflow.tracking import MlflowClient

from freight_rate.tracking import configure_tracking


def test_parent_and_child_runs_record_metrics(tmp_path, monkeypatch):
    tracking_uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    tracking = configure_tracking("test-parent-child")

    with tracking.start_run(run_name="recipe-test") as parent:
        tracking.set_tag("run.type", "recipe")
        tracking.log_metric("recipe_mae", 12.5)
        with tracking.start_run(run_name="fold-F1", nested=True) as child:
            tracking.set_tag("run.type", "fold")
            tracking.log_metric("fold_mae", 10.25)

    client = MlflowClient(tracking_uri=tracking_uri)
    runs = client.search_runs([parent.info.experiment_id], max_results=10)
    by_id = {run.info.run_id: run for run in runs}
    assert parent.info.run_id in by_id
    assert child.info.run_id in by_id
    assert by_id[parent.info.run_id].data.metrics["recipe_mae"] == 12.5
    assert by_id[child.info.run_id].data.metrics["fold_mae"] == 10.25
    assert by_id[child.info.run_id].data.tags["mlflow.parentRunId"] == parent.info.run_id


def test_unreachable_tracking_server_raises_clear_error(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:1")

    with pytest.raises(RuntimeError, match="tracking server is unreachable"):
        configure_tracking("unreachable-test")


def test_tracking_uri_is_required(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    with pytest.raises(RuntimeError, match="MLFLOW_TRACKING_URI is required"):
        configure_tracking("missing-uri-test")
