"""PyTorch Deep Learning Engine for Tabular Enterprise Classification & Regression."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None


if TORCH_AVAILABLE:
    class EnterpriseTabularMLP(nn.Module):
        """Multi-Layer Perceptron with LayerNorm, GELU, and Dropout for tabular intelligence."""

        def __init__(self, in_features: int, hidden_dim: int = 64, out_dim: int = 1) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(hidden_dim // 2, out_dim),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.net(x)


class DeepLearningEngine:
    """Trains, evaluates, persists, and serves Neural Networks on tabular datasets."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.last_report: dict[str, Any] = {}
        self._active_bundle: dict[str, Any] | None = None

    @staticmethod
    def _prepare_features(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
        work = df.dropna(subset=[target_col]).copy()
        num_cols, cat_cols = [], []
        for col in work.columns:
            if col == target_col or col.lower() in {"record_id", "id", "date", "timestamp"}:
                continue
            if pd.api.types.is_numeric_dtype(work[col]):
                num_cols.append(col)
            elif work[col].nunique(dropna=True) <= 30:
                cat_cols.append(col)
        return work[num_cols + cat_cols], work[target_col], num_cols, cat_cols

    def train(
        self,
        df: pd.DataFrame,
        target_col: str,
        epochs: int = 35,
        hidden_dim: int = 64,
        learning_rate: float = 0.005,
    ) -> dict[str, Any]:
        """Train a Neural Network (PyTorch primary, NumPy MLP fallback) and track epoch curves."""
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found.")

        X_raw, y_raw, num_cols, cat_cols = self._prepare_features(df, target_col)
        if len(X_raw) < 20 or (not num_cols and not cat_cols):
            raise ValueError("Insufficient rows or features for Deep Learning training.")

        is_classification = (not pd.api.types.is_numeric_dtype(y_raw)) or (y_raw.nunique() <= 10)
        task_type = "classification" if is_classification else "regression"

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                    num_cols,
                ),
                (
                    "cat",
                    Pipeline([
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]),
                    cat_cols,
                ),
            ]
        )

        if is_classification:
            classes = sorted(y_raw.unique().tolist())
            class_to_idx = {c: i for i, c in enumerate(classes)}
            y_encoded = np.array([class_to_idx[v] for v in y_raw], dtype=np.int64)
            stratify = y_encoded if len(classes) >= 2 and np.min(np.bincount(y_encoded)) >= 2 else None
            X_tr_df, X_val_df, y_tr, y_val = train_test_split(
                X_raw, y_encoded, test_size=0.2, random_state=42, stratify=stratify
            )
            num_classes = len(classes)
        else:
            classes = []
            y_vals = y_raw.to_numpy(dtype=np.float32)
            X_tr_df, X_val_df, y_tr, y_val = train_test_split(
                X_raw, y_vals, test_size=0.2, random_state=42
            )
            num_classes = 1

        X_tr = preprocessor.fit_transform(X_tr_df).astype(np.float32)
        X_val = preprocessor.transform(X_val_df).astype(np.float32)
        in_features = X_tr.shape[1]

        y_mean, y_std = 0.0, 1.0
        if not is_classification:
            y_mean = float(np.mean(y_tr))
            y_std = float(np.std(y_tr)) or 1.0
            y_tr_norm = ((y_tr - y_mean) / y_std).astype(np.float32)
            y_val_norm = ((y_val - y_mean) / y_std).astype(np.float32)
        else:
            y_tr_norm = y_tr
            y_val_norm = y_val

        history: list[dict[str, Any]] = []
        engine_used = "PyTorch" if TORCH_AVAILABLE else "NumPy Neural Engine"

        if TORCH_AVAILABLE:
            torch.manual_seed(42)
            out_dim = 1 if (not is_classification or num_classes == 2) else num_classes
            model = EnterpriseTabularMLP(in_features=in_features, hidden_dim=hidden_dim, out_dim=out_dim)
            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

            if is_classification and num_classes == 2:
                criterion = nn.BCEWithLogitsLoss()
                y_tr_t = torch.tensor(y_tr_norm, dtype=torch.float32).unsqueeze(1)
                y_val_t = torch.tensor(y_val_norm, dtype=torch.float32).unsqueeze(1)
            elif is_classification:
                criterion = nn.CrossEntropyLoss()
                y_tr_t = torch.tensor(y_tr_norm, dtype=torch.long)
                y_val_t = torch.tensor(y_val_norm, dtype=torch.long)
            else:
                criterion = nn.MSELoss()
                y_tr_t = torch.tensor(y_tr_norm, dtype=torch.float32).unsqueeze(1)
                y_val_t = torch.tensor(y_val_norm, dtype=torch.float32).unsqueeze(1)

            X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
            X_val_t = torch.tensor(X_val, dtype=torch.float32)
            loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=32, shuffle=True)

            for epoch in range(1, epochs + 1):
                model.train()
                batch_losses = []
                for bx, by in loader:
                    optimizer.zero_grad()
                    out = model(bx)
                    loss = criterion(out, by)
                    loss.backward()
                    optimizer.step()
                    batch_losses.append(float(loss.item()))

                model.eval()
                with torch.no_grad():
                    val_out = model(X_val_t)
                    val_loss = float(criterion(val_out, y_val_t).item())
                    if is_classification:
                        if num_classes == 2:
                            preds_ep = (torch.sigmoid(val_out).squeeze(1) >= 0.5).numpy().astype(int)
                        else:
                            preds_ep = torch.argmax(val_out, dim=1).numpy()
                        val_score = float(accuracy_score(y_val, preds_ep))
                    else:
                        preds_denorm = val_out.squeeze(1).numpy() * y_std + y_mean
                        val_score = float(r2_score(y_val, preds_denorm))

                history.append({
                    "epoch": epoch,
                    "train_loss": round(float(np.mean(batch_losses)), 4),
                    "val_loss": round(val_loss, 4),
                    "val_score": round(val_score, 4),
                })

            model.eval()
            with torch.no_grad():
                final_out = model(X_val_t)
                if is_classification:
                    if num_classes == 2:
                        val_preds = (torch.sigmoid(final_out).squeeze(1) >= 0.5).numpy().astype(int)
                    else:
                        val_preds = torch.argmax(final_out, dim=1).numpy()
                else:
                    val_preds = final_out.squeeze(1).numpy() * y_std + y_mean

            ckpt_path = self.models_dir / f"dl_pytorch_{target_col}.pt"
            torch.save(model.state_dict(), ckpt_path)
            param_count = sum(p.numel() for p in model.parameters())
            self._active_bundle = {
                "engine": "pytorch",
                "model": model,
                "preprocessor": preprocessor,
                "is_classification": is_classification,
                "num_classes": num_classes,
                "classes": classes,
                "y_mean": y_mean,
                "y_std": y_std,
                "num_cols": num_cols,
                "cat_cols": cat_cols,
            }
        else:
            # Clean NumPy 2-layer MLP fallback
            rng = np.random.default_rng(42)
            out_dim = 1 if (not is_classification or num_classes == 2) else num_classes
            h1 = hidden_dim
            W1 = rng.normal(0, np.sqrt(2.0 / in_features), (in_features, h1)).astype(np.float32)
            b1 = np.zeros((1, h1), dtype=np.float32)
            W2 = rng.normal(0, np.sqrt(2.0 / h1), (h1, out_dim)).astype(np.float32)
            b2 = np.zeros((1, out_dim), dtype=np.float32)

            def _relu(z: np.ndarray) -> np.ndarray:
                return np.maximum(0.0, z)

            def _sigmoid(z: np.ndarray) -> np.ndarray:
                return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

            lr = learning_rate
            for epoch in range(1, epochs + 1):
                z1 = X_tr @ W1 + b1
                a1 = _relu(z1)
                z2 = a1 @ W2 + b2

                if is_classification and num_classes == 2:
                    p = _sigmoid(z2)
                    yt = y_tr_norm.reshape(-1, 1)
                    train_loss = float(-np.mean(yt * np.log(p + 1e-7) + (1 - yt) * np.log(1 - p + 1e-7)))
                    dz2 = (p - yt) / len(X_tr)
                elif is_classification:
                    exp_z = np.exp(z2 - np.max(z2, axis=1, keepdims=True))
                    p = exp_z / np.sum(exp_z, axis=1, keepdims=True)
                    yt_oh = np.eye(num_classes)[y_tr_norm]
                    train_loss = float(-np.mean(np.sum(yt_oh * np.log(p + 1e-7), axis=1)))
                    dz2 = (p - yt_oh) / len(X_tr)
                else:
                    yt = y_tr_norm.reshape(-1, 1)
                    train_loss = float(np.mean((z2 - yt) ** 2))
                    dz2 = 2.0 * (z2 - yt) / len(X_tr)

                dW2 = a1.T @ dz2
                db2 = np.sum(dz2, axis=0, keepdims=True)
                da1 = dz2 @ W2.T
                dz1 = da1 * (z1 > 0)
                dW1 = X_tr.T @ dz1
                db1 = np.sum(dz1, axis=0, keepdims=True)

                W1 -= lr * dW1
                b1 -= lr * db1
                W2 -= lr * dW2
                b2 -= lr * db2

                vz1 = X_val @ W1 + b1
                va1 = _relu(vz1)
                vz2 = va1 @ W2 + b2
                if is_classification and num_classes == 2:
                    vp = _sigmoid(vz2)
                    vy = y_val_norm.reshape(-1, 1)
                    val_loss = float(-np.mean(vy * np.log(vp + 1e-7) + (1 - vy) * np.log(1 - vp + 1e-7)))
                    val_preds = (vp.squeeze(1) >= 0.5).astype(int)
                    val_score = float(accuracy_score(y_val, val_preds))
                elif is_classification:
                    exp_vz = np.exp(vz2 - np.max(vz2, axis=1, keepdims=True))
                    vp = exp_vz / np.sum(exp_vz, axis=1, keepdims=True)
                    vy_oh = np.eye(num_classes)[y_val_norm]
                    val_loss = float(-np.mean(np.sum(vy_oh * np.log(vp + 1e-7), axis=1)))
                    val_preds = np.argmax(vp, axis=1)
                    val_score = float(accuracy_score(y_val, val_preds))
                else:
                    vy = y_val_norm.reshape(-1, 1)
                    val_loss = float(np.mean((vz2 - vy) ** 2))
                    val_preds = vz2.squeeze(1) * y_std + y_mean
                    val_score = float(r2_score(y_val, val_preds))

                history.append({
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "val_score": round(val_score, 4),
                })

            ckpt_path = self.models_dir / f"dl_numpy_{target_col}.npz"
            np.savez(ckpt_path, W1=W1, b1=b1, W2=W2, b2=b2)
            param_count = int(W1.size + b1.size + W2.size + b2.size)
            self._active_bundle = {
                "engine": "numpy",
                "weights": (W1, b1, W2, b2),
                "preprocessor": preprocessor,
                "is_classification": is_classification,
                "num_classes": num_classes,
                "classes": classes,
                "y_mean": y_mean,
                "y_std": y_std,
                "num_cols": num_cols,
                "cat_cols": cat_cols,
            }

        if is_classification:
            metrics = {
                "accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
                "f1_score": round(float(f1_score(y_val, val_preds, average="weighted", zero_division=0)), 4),
                "final_val_loss": history[-1]["val_loss"],
            }
        else:
            metrics = {
                "mae": round(float(mean_absolute_error(y_val, val_preds)), 2),
                "r2_score": round(float(r2_score(y_val, val_preds)), 4),
                "final_val_loss": history[-1]["val_loss"],
            }

        architecture = [
            {"layer": "Input Layer", "units": int(in_features), "activation": "Linear"},
            {"layer": "Hidden Block 1", "units": int(hidden_dim), "activation": "LayerNorm + GELU"},
            {"layer": "Hidden Block 2", "units": int(hidden_dim // 2), "activation": "LayerNorm + GELU"},
            {"layer": "Output Head", "units": int(1 if not is_classification or num_classes == 2 else num_classes), "activation": "Sigmoid/Softmax" if is_classification else "Linear"},
        ]

        self.last_report = {
            "engine": engine_used,
            "task_type": task_type,
            "target_column": target_col,
            "epochs": epochs,
            "parameter_count": param_count,
            "architecture": architecture,
            "metrics": metrics,
            "history": history,
            "checkpoint_path": str(ckpt_path),
        }
        return self.last_report

    def predict(self, df_row: dict[str, Any]) -> dict[str, Any]:
        """Run Deep Learning inference on a single feature dictionary."""
        if not self._active_bundle:
            raise ValueError("Deep Learning model has not been trained yet.")
        b = self._active_bundle
        row = {c: df_row.get(c, 0.0 if c in b["num_cols"] else "") for c in b["num_cols"] + b["cat_cols"]}
        X = b["preprocessor"].transform(pd.DataFrame([row])).astype(np.float32)

        if b["engine"] == "pytorch":
            model = b["model"]
            model.eval()
            with torch.no_grad():
                out = model(torch.tensor(X, dtype=torch.float32))
                if b["is_classification"]:
                    if b["num_classes"] == 2:
                        prob = float(torch.sigmoid(out).item())
                        idx = 1 if prob >= 0.5 else 0
                        return {"prediction": str(b["classes"][idx]), "confidence": round(max(prob, 1 - prob), 4)}
                    probs = torch.softmax(out, dim=1).squeeze(0).numpy()
                    idx = int(np.argmax(probs))
                    return {"prediction": str(b["classes"][idx]), "confidence": round(float(probs[idx]), 4)}
                val = float(out.item()) * b["y_std"] + b["y_mean"]
                return {"prediction": round(val, 2)}

        W1, b1, W2, b2 = b["weights"]
        a1 = np.maximum(0.0, X @ W1 + b1)
        z2 = a1 @ W2 + b2
        if b["is_classification"]:
            if b["num_classes"] == 2:
                prob = float(1.0 / (1.0 + np.exp(-np.clip(z2[0, 0], -30, 30))))
                idx = 1 if prob >= 0.5 else 0
                return {"prediction": str(b["classes"][idx]), "confidence": round(max(prob, 1 - prob), 4)}
            exp_z = np.exp(z2 - np.max(z2, axis=1, keepdims=True))
            probs = (exp_z / np.sum(exp_z, axis=1, keepdims=True))[0]
            idx = int(np.argmax(probs))
            return {"prediction": str(b["classes"][idx]), "confidence": round(float(probs[idx]), 4)}
        val = float(z2[0, 0]) * b["y_std"] + b["y_mean"]
        return {"prediction": round(val, 2)}
