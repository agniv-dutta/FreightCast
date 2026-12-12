from __future__ import annotations

from typing import Any

import joblib
from mlflow.pyfunc import PythonModel
import numpy as np
import pandas as pd


class FreightRateModel(PythonModel):
    """MLflow pyfunc adapter for the final serialized freight-rate pipeline."""

    def load_context(self, context: Any) -> None:
        self.artifacts = joblib.load(context.artifacts["model_artifacts"])

    def predict(self, context: Any, model_input: pd.DataFrame) -> np.ndarray:
        from freight_rate import config

        artifacts = self.artifacts
        cleaner = artifacts["cleaner"]
        feature_builder = artifacts["feature_builder"]
        feature_columns = artifacts.get("feat_cols", [])
        cleaned = cleaner.transform(model_input)
        features = feature_builder.transform(cleaned)
        for column in feature_columns:
            if column not in features.columns:
                features[column] = 0.0
        matrix = features[feature_columns].fillna(0.0).to_numpy(dtype=float)

        best_name = artifacts.get("best_name", "ridge_ens")
        if best_name == "nnls_q50":
            q50_model = artifacts.get("model_q50")
            weights = artifacts.get("q50_blend_weights")
            columns = artifacts.get("q50_blend_columns")
            if q50_model is None or weights is None or not columns:
                raise RuntimeError("Registered pipeline is missing its configured q50 blend")
            ridge = artifacts.get("model_ridge")
            ensemble = artifacts.get("model_hgb_ensemble", [])
            ensemble_prediction = (
                np.mean([model.predict(matrix) for model in ensemble], axis=0)
                if ensemble
                else np.zeros(len(matrix))
            )
            lightgbm = artifacts.get("model_lgb")
            predictions = {
                "ridge": ridge.predict(matrix) if ridge is not None else ensemble_prediction,
                "hgb_ensem3": ensemble_prediction,
                "lgb": lightgbm.predict(matrix) if lightgbm is not None else ensemble_prediction,
                "q50": np.asarray(q50_model.predict(matrix), dtype=float),
            }
            output = sum(
                float(weights[index]) * predictions[name]
                for index, name in enumerate(columns)
            )
        else:
            ridge = artifacts.get("model_ridge")
            ensemble = artifacts.get("model_hgb_ensemble", [])
            lightgbm = artifacts.get("model_lgb")
            pred_ridge = ridge.predict(matrix) if ridge is not None else np.zeros(len(matrix))
            pred_ensemble = (
                np.mean([model.predict(matrix) for model in ensemble], axis=0)
                if ensemble
                else pred_ridge
            )
            weight = float(artifacts.get("best_w", 0.3))
            if best_name == "ridge_lgb" and lightgbm is not None:
                output = weight * pred_ridge + (1.0 - weight) * lightgbm.predict(matrix)
            elif best_name == "lgb_ens" and lightgbm is not None:
                output = weight * lightgbm.predict(matrix) + (1.0 - weight) * pred_ensemble
            else:
                output = weight * pred_ridge + (1.0 - weight) * pred_ensemble

        output = np.clip(
            output + float(artifacts.get("bias_correction", 0.0)), 0.01, None
        )
        residual_model = artifacts.get("residual_model")
        if artifacts.get("use_residual") and residual_model is not None:
            residual_features = pd.DataFrame(
                {
                    "base": output,
                    "dist": cleaned["distance"].fillna(0.0).astype(float).to_numpy(),
                }
            )
            for equipment in ("Dry Van", "Reefer", "Flatbed"):
                residual_features[f"eq_{equipment}"] = (
                    cleaned["equipment"].astype(str) == equipment
                ).astype(float).to_numpy()
            output = np.clip(output + residual_model.predict(residual_features), 0.01, None)

        return output
