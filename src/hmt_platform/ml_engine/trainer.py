"""Scikit-Learn Machine Learning Engine for Enterprise Analytics."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class MLEngine:
    """Trains, evaluates, persists, and serves Scikit-Learn models."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.active_pipeline: Pipeline | None = None
        self.active_metadata: dict[str, Any] = {}

    @staticmethod
    def _select_feature_columns(df: pd.DataFrame, target_col: str) -> tuple[list[str], list[str]]:
        """Separate usable numeric and categorical features while excluding ID/date columns."""
        excluded_keywords = ("id", "uuid", "date", "timestamp")
        num_cols: list[str] = []
        cat_cols: list[str] = []

        for col in df.columns:
            if col == target_col:
                continue
            low = col.lower()
            if low.endswith("_id") or low in {"record_id", "id", "date", "timestamp"}:
                continue
            if any(k == low for k in excluded_keywords):
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                num_cols.append(col)
            else:
                if df[col].nunique(dropna=True) <= 40:
                    cat_cols.append(col)
        return num_cols, cat_cols

    def train_supervised(
        self,
        df: pd.DataFrame,
        target_col: str,
        task_type: str = "auto",
        n_estimators: int = 120,
        test_size: float = 0.2,
    ) -> dict[str, Any]:
        """Train a classification or regression pipeline and compute evaluation metrics."""
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset.")

        work_df = df.dropna(subset=[target_col]).copy()
        if len(work_df) < 20:
            raise ValueError("At least 20 non-null target rows are required for ML training.")

        y = work_df[target_col]
        if task_type == "auto":
            unique_vals = y.nunique(dropna=True)
            is_num = pd.api.types.is_numeric_dtype(y)
            inferred_task = "classification" if (not is_num or unique_vals <= 10) else "regression"
        else:
            inferred_task = task_type.lower()

        num_cols, cat_cols = self._select_feature_columns(work_df, target_col)
        if not num_cols and not cat_cols:
            raise ValueError("No valid feature columns available after filtering.")

        X = work_df[num_cols + cat_cols]

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]),
                    num_cols,
                ),
                (
                    "cat",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]),
                    cat_cols,
                ),
            ]
        )

        if inferred_task == "classification":
            stratify = y if y.nunique() >= 2 and y.value_counts().min() >= 2 else None
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=stratify
            )
            estimator = RandomForestClassifier(
                n_estimators=n_estimators, random_state=42, class_weight="balanced"
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            estimator = RandomForestRegressor(n_estimators=n_estimators, random_state=42)

        pipeline = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        metrics: dict[str, Any] = {}
        confusion: list[list[int]] = []
        class_labels: list[str] = []

        if inferred_task == "classification":
            avg_mode = "binary" if y.nunique() == 2 else "weighted"
            acc = float(accuracy_score(y_test, preds))
            prec = float(precision_score(y_test, preds, average=avg_mode, zero_division=0))
            rec = float(recall_score(y_test, preds, average=avg_mode, zero_division=0))
            f1 = float(f1_score(y_test, preds, average=avg_mode, zero_division=0))

            roc_auc = None
            if y.nunique() == 2 and hasattr(pipeline, "predict_proba"):
                try:
                    probs = pipeline.predict_proba(X_test)[:, 1]
                    roc_auc = round(float(roc_auc_score(y_test, probs)), 4)
                except Exception:
                    roc_auc = None

            labels = sorted(y.unique().tolist())
            class_labels = [str(lbl) for lbl in labels]
            confusion = confusion_matrix(y_test, preds, labels=labels).tolist()
            metrics = {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": roc_auc,
            }
        else:
            mae = float(mean_absolute_error(y_test, preds))
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            r2 = float(r2_score(y_test, preds))
            metrics = {
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "r2_score": round(r2, 4),
            }

        # Feature importances mapped back to transformed feature names
        feature_names = list(num_cols)
        if cat_cols:
            ohe = pipeline.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"]
            feature_names.extend(ohe.get_feature_names_out(cat_cols).tolist())

        importances = pipeline.named_steps["model"].feature_importances_
        feat_imp = sorted(
            [
                {"feature": str(name), "importance": round(float(imp), 4)}
                for name, imp in zip(feature_names, importances)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )[:12]

        # Sample predictions vs actuals for charts
        sample_comparisons = []
        for idx in range(min(20, len(y_test))):
            actual_v = y_test.iloc[idx]
            pred_v = preds[idx]
            sample_comparisons.append({
                "index": idx + 1,
                "actual": float(actual_v) if isinstance(actual_v, (int, float, np.number)) else str(actual_v),
                "predicted": float(pred_v) if isinstance(pred_v, (int, float, np.number)) else str(pred_v),
            })

        model_path = self.models_dir / f"ml_{inferred_task}_{target_col}.joblib"
        joblib.dump(pipeline, model_path)

        # Default input template (median/mode of each feature)
        sample_input: dict[str, Any] = {}
        for c in num_cols:
            sample_input[c] = round(float(work_df[c].median()), 2)
        for c in cat_cols:
            mode_val = work_df[c].mode()
            sample_input[c] = str(mode_val.iloc[0]) if len(mode_val) else ""

        self.active_pipeline = pipeline
        self.active_metadata = {
            "model_name": f"RandomForest ({inferred_task.title()})",
            "task_type": inferred_task,
            "target_column": target_col,
            "numeric_features": num_cols,
            "categorical_features": cat_cols,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "metrics": metrics,
            "confusion_matrix": confusion,
            "class_labels": class_labels,
            "feature_importance": feat_imp,
            "sample_comparisons": sample_comparisons,
            "sample_input": sample_input,
            "model_path": str(model_path),
        }
        return self.active_metadata

    def predict(self, features: dict[str, Any]) -> dict[str, Any]:
        """Run inference using the currently trained ML pipeline."""
        if self.active_pipeline is None:
            raise ValueError("No ML model trained yet. Train a model first.")

        expected_cols = (
            self.active_metadata["numeric_features"]
            + self.active_metadata["categorical_features"]
        )
        row = {}
        defaults = self.active_metadata.get("sample_input", {})
        for col in expected_cols:
            val = features.get(col, defaults.get(col))
            if col in self.active_metadata["numeric_features"]:
                try:
                    row[col] = float(val) if val is not None and val != "" else float(defaults.get(col, 0.0))
                except (TypeError, ValueError):
                    row[col] = float(defaults.get(col, 0.0))
            else:
                row[col] = str(val) if val is not None else str(defaults.get(col, ""))

        input_df = pd.DataFrame([row])
        pred = self.active_pipeline.predict(input_df)[0]
        result: dict[str, Any] = {
            "target_column": self.active_metadata["target_column"],
            "task_type": self.active_metadata["task_type"],
            "prediction": float(pred) if isinstance(pred, (int, float, np.number)) else str(pred),
        }
        if self.active_metadata["task_type"] == "classification" and hasattr(self.active_pipeline, "predict_proba"):
            probs = self.active_pipeline.predict_proba(input_df)[0]
            classes = self.active_pipeline.classes_
            result["probabilities"] = {
                str(c): round(float(p), 4) for c, p in zip(classes, probs)
            }
            result["confidence"] = round(float(np.max(probs)), 4)
        return result

    def forecast_series(
        self,
        df: pd.DataFrame,
        value_col: str = "Revenue",
        date_col: str | None = "Date",
        horizon: int = 6,
    ) -> dict[str, Any]:
        """Forecast future periods using trend + seasonal harmonic Ridge regression."""
        if value_col not in df.columns:
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if not num_cols:
                raise ValueError("No numeric column available for forecasting.")
            value_col = num_cols[0]

        work = df.copy()
        if date_col and date_col in work.columns:
            work["_dt"] = pd.to_datetime(work[date_col], errors="coerce")
            work = work.dropna(subset=["_dt"]).sort_values("_dt")
            work["_period"] = work["_dt"].dt.to_period("M").astype(str)
            series_df = work.groupby("_period", sort=True)[value_col].sum().reset_index()
            labels = series_df["_period"].tolist()
            values = series_df[value_col].to_numpy(dtype=float)
        else:
            values = work[value_col].dropna().to_numpy(dtype=float)[:24]
            labels = [f"T+{i+1}" for i in range(len(values))]

        if len(values) < 4:
            raise ValueError("At least 4 time points are required for forecasting.")

        n = len(values)
        t = np.arange(n, dtype=float)

        def _design(idx: np.ndarray) -> np.ndarray:
            return np.column_stack([
                idx,
                idx ** 2 / max(1.0, n),
                np.sin(2 * np.pi * idx / 6.0),
                np.cos(2 * np.pi * idx / 6.0),
            ])

        X_hist = _design(t)
        model = Ridge(alpha=1.0)
        model.fit(X_hist, values)
        fitted = model.predict(X_hist)
        residual_std = float(np.std(values - fitted)) if n > 2 else float(np.std(values) * 0.1)

        t_future = np.arange(n, n + horizon, dtype=float)
        future_preds = model.predict(_design(t_future))

        history_points = [
            {
                "period": labels[i],
                "actual": round(float(values[i]), 2),
                "fitted": round(float(fitted[i]), 2),
            }
            for i in range(n)
        ]

        forecast_points = []
        for step in range(horizon):
            pred_val = max(0.0, float(future_preds[step]))
            margin = 1.64 * residual_std * (1.0 + 0.08 * step)
            forecast_points.append({
                "period": f"Forecast +{step + 1}",
                "predicted": round(pred_val, 2),
                "lower_bound": round(max(0.0, pred_val - margin), 2),
                "upper_bound": round(pred_val + margin, 2),
            })

        return {
            "target_metric": value_col,
            "horizon": horizon,
            "r2_fit": round(float(r2_score(values, fitted)), 4),
            "history": history_points,
            "forecast": forecast_points,
        }

    def segment_customers(self, df: pd.DataFrame, n_clusters: int = 4) -> dict[str, Any]:
        """Run K-Means clustering and PCA projection for Customer Segmentation."""
        candidate_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c.lower() not in {"churned", "churn"}
        ]
        if len(candidate_cols) < 2:
            raise ValueError("At least 2 numeric columns are required for segmentation.")

        use_cols = candidate_cols[:6]
        work = df[use_cols].copy()
        imputer = SimpleImputer(strategy="median")
        X_imp = imputer.fit_transform(work)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imp)

        k = max(2, min(n_clusters, len(work) - 1, 6))
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels)) if len(work) > k else 0.0

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_scaled)

        work_res = df.copy()
        work_res["_cluster"] = labels

        rev_col = next((c for c in df.columns if c.lower() == "revenue"), use_cols[0])
        cluster_means = work_res.groupby("_cluster")[rev_col].mean().sort_values(ascending=False)
        persona_names = [
            "Strategic Champions",
            "High-Growth Accounts",
            "Core Steady Accounts",
            "At-Risk / Emerging",
            "Incubator Tier",
            "Long-Tail Segment",
        ]
        cluster_label_map = {
            int(cid): persona_names[idx] for idx, cid in enumerate(cluster_means.index)
        }

        clusters_summary = []
        for cid in sorted(cluster_label_map.keys()):
            sub = work_res[work_res["_cluster"] == cid]
            clusters_summary.append({
                "cluster_id": cid,
                "persona": cluster_label_map[cid],
                "count": int(len(sub)),
                "share_pct": round(100.0 * len(sub) / len(work_res), 2),
                "avg_primary_metric": round(float(sub[rev_col].mean()), 2),
                "primary_metric": rev_col,
            })

        points = [
            {
                "x": round(float(coords[i, 0]), 3),
                "y": round(float(coords[i, 1]), 3),
                "cluster": int(labels[i]),
                "persona": cluster_label_map[int(labels[i])],
            }
            for i in range(min(180, len(coords)))
        ]

        return {
            "n_clusters": k,
            "silhouette_score": round(sil, 4),
            "features_used": use_cols,
            "clusters": clusters_summary,
            "scatter_points": points,
        }
