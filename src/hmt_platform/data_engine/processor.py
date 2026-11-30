"""Enterprise Data Processing, Profiling, Cleaning, and Financial Analytics Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


class DataEngine:
    """Handles dataset ingestion, quality checks, cleaning, EDA, and financial analytics."""

    @staticmethod
    def load_tabular_file(file_path: Path) -> pd.DataFrame:
        """Load a CSV or Excel file into a Pandas DataFrame."""
        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(file_path)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(file_path)
        raise ValueError(f"Unsupported tabular format: {suffix}. Expected .csv, .xlsx, or .xls")

    @staticmethod
    def _safe_float(val: Any) -> float | None:
        if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
            return None
        try:
            f = float(val)
            return None if (np.isnan(f) or np.isinf(f)) else round(f, 4)
        except (TypeError, ValueError):
            return None

    def profile_dataset(self, df: pd.DataFrame, name: str = "dataset") -> dict[str, Any]:
        """Generate comprehensive automatic profiling, data quality checks, and EDA."""
        total_rows, total_cols = df.shape
        total_cells = max(1, total_rows * total_cols)

        missing_series = df.isna().sum()
        total_missing = int(missing_series.sum())
        duplicate_rows = int(df.duplicated().sum())

        completeness_pct = round(100.0 * (1.0 - total_missing / total_cells), 2)
        uniqueness_pct = round(100.0 * (1.0 - duplicate_rows / max(1, total_rows)), 2)
        quality_score = round(max(0.0, min(100.0, 0.65 * completeness_pct + 0.35 * uniqueness_pct)), 2)

        columns_profile: list[dict[str, Any]] = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = [c for c in df.columns if c not in numeric_cols]

        for col in df.columns:
            series = df[col]
            miss_cnt = int(series.isna().sum())
            col_info: dict[str, Any] = {
                "name": str(col),
                "dtype": str(series.dtype),
                "is_numeric": col in numeric_cols,
                "missing_count": miss_cnt,
                "missing_pct": round(100.0 * miss_cnt / max(1, total_rows), 2),
                "unique_count": int(series.nunique(dropna=True)),
            }
            if col in numeric_cols:
                clean_s = series.dropna()
                col_info.update({
                    "mean": self._safe_float(clean_s.mean()) if len(clean_s) else None,
                    "median": self._safe_float(clean_s.median()) if len(clean_s) else None,
                    "std": self._safe_float(clean_s.std()) if len(clean_s) > 1 else 0.0,
                    "min": self._safe_float(clean_s.min()) if len(clean_s) else None,
                    "max": self._safe_float(clean_s.max()) if len(clean_s) else None,
                    "skew": self._safe_float(clean_s.skew()) if len(clean_s) > 2 else 0.0,
                })
            else:
                top_vals = series.dropna().astype(str).value_counts().head(5)
                col_info["top_values"] = [
                    {"value": k, "count": int(v)} for k, v in top_vals.items()
                ]
            columns_profile.append(col_info)

        # Correlation matrix for numeric columns (capped at 10 cols for readability)
        corr_cols = numeric_cols[:10]
        correlations: dict[str, Any] = {"columns": corr_cols, "matrix": [], "top_pairs": []}
        if len(corr_cols) >= 2:
            corr_df = df[corr_cols].corr().fillna(0.0)
            correlations["matrix"] = [
                [round(float(corr_df.iloc[i, j]), 3) for j in range(len(corr_cols))]
                for i in range(len(corr_cols))
            ]
            pairs = []
            for i in range(len(corr_cols)):
                for j in range(i + 1, len(corr_cols)):
                    val = float(corr_df.iloc[i, j])
                    pairs.append({
                        "feature_a": corr_cols[i],
                        "feature_b": corr_cols[j],
                        "correlation": round(val, 3),
                    })
            pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
            correlations["top_pairs"] = pairs[:6]

        # Numeric distributions for up to 4 key columns
        distributions: list[dict[str, Any]] = []
        for col in numeric_cols[:4]:
            vals = df[col].dropna().to_numpy(dtype=float)
            if len(vals) >= 5:
                counts, edges = np.histogram(vals, bins=10)
                distributions.append({
                    "column": str(col),
                    "bins": [
                        {
                            "range": f"{edges[k]:.0f}-{edges[k+1]:.0f}",
                            "count": int(counts[k]),
                        }
                        for k in range(len(counts))
                    ],
                })

        alerts: list[str] = []
        if total_missing > 0:
            alerts.append(f"Detected {total_missing} missing cell(s) across {(missing_series > 0).sum()} column(s).")
        if duplicate_rows > 0:
            alerts.append(f"Detected {duplicate_rows} exact duplicate row(s).")
        if not alerts:
            alerts.append("Dataset passes completeness and uniqueness checks cleanly.")

        preview_df = df.head(20).replace({np.nan: None})

        return {
            "dataset_name": name,
            "shape": {"rows": total_rows, "columns": total_cols},
            "numeric_columns": [str(c) for c in numeric_cols],
            "categorical_columns": [str(c) for c in categorical_cols],
            "quality": {
                "overall_score": quality_score,
                "completeness_pct": completeness_pct,
                "uniqueness_pct": uniqueness_pct,
                "total_missing": total_missing,
                "duplicate_rows": duplicate_rows,
                "memory_kb": round(float(df.memory_usage(deep=True).sum()) / 1024.0, 2),
                "alerts": alerts,
            },
            "columns": columns_profile,
            "correlations": correlations,
            "distributions": distributions,
            "preview": preview_df.to_dict(orient="records"),
        }

    def clean_dataset(
        self,
        df: pd.DataFrame,
        drop_duplicates: bool = True,
        numeric_strategy: str = "median",
        categorical_strategy: str = "mode",
        trim_strings: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Clean missing values, duplicates, and string whitespace; return cleaned DF and summary."""
        cleaned = df.copy()
        rows_before = len(cleaned)
        missing_before = int(cleaned.isna().sum().sum())
        dups_before = int(cleaned.duplicated().sum())

        if trim_strings:
            obj_cols = cleaned.select_dtypes(include=["object", "string"]).columns
            for col in obj_cols:
                cleaned[col] = cleaned[col].apply(
                    lambda x: x.strip() if isinstance(x, str) else x
                )

        dups_removed = 0
        if drop_duplicates and dups_before > 0:
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            dups_removed = rows_before - len(cleaned)

        imputed_columns: list[dict[str, Any]] = []
        for col in cleaned.columns:
            miss_cnt = int(cleaned[col].isna().sum())
            if miss_cnt == 0:
                continue
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                if numeric_strategy == "mean":
                    fill_val = float(cleaned[col].mean()) if cleaned[col].notna().any() else 0.0
                elif numeric_strategy == "zero":
                    fill_val = 0.0
                else:
                    fill_val = float(cleaned[col].median()) if cleaned[col].notna().any() else 0.0
                cleaned[col] = cleaned[col].fillna(fill_val)
                imputed_columns.append({
                    "column": str(col),
                    "imputed_count": miss_cnt,
                    "strategy": numeric_strategy,
                    "fill_value": round(fill_val, 4),
                })
            else:
                mode_series = cleaned[col].dropna().mode()
                fill_val = str(mode_series.iloc[0]) if len(mode_series) and categorical_strategy == "mode" else "Unknown"
                cleaned[col] = cleaned[col].fillna(fill_val)
                imputed_columns.append({
                    "column": str(col),
                    "imputed_count": miss_cnt,
                    "strategy": categorical_strategy,
                    "fill_value": fill_val,
                })

        missing_after = int(cleaned.isna().sum().sum())
        report = {
            "rows_before": rows_before,
            "rows_after": len(cleaned),
            "duplicates_removed": dups_removed,
            "missing_before": missing_before,
            "missing_after": missing_after,
            "imputed_columns": imputed_columns,
        }
        return cleaned, report

    def analyze_financials(self, df: pd.DataFrame) -> dict[str, Any]:
        """Compute revenue, cost, profit, trends, and dimensional breakdowns."""
        cols_lower = {c.lower(): c for c in df.columns}
        rev_col = next((cols_lower[k] for k in ["revenue", "sales", "amount", "income"] if k in cols_lower), None)
        cost_col = next((cols_lower[k] for k in ["operating_cost", "cost", "expense", "expenses"] if k in cols_lower), None)
        profit_col = next((cols_lower[k] for k in ["profit", "net_income", "margin"] if k in cols_lower), None)
        date_col = next((cols_lower[k] for k in ["date", "timestamp", "order_date", "period"] if k in cols_lower), None)
        quarter_col = next((cols_lower[k] for k in ["quarter", "month", "year"] if k in cols_lower), None)
        region_col = next((cols_lower[k] for k in ["region", "country", "market", "territory"] if k in cols_lower), None)
        seg_col = next((cols_lower[k] for k in ["customer_segment", "segment", "tier"] if k in cols_lower), None)
        cat_col = next((cols_lower[k] for k in ["product_category", "category", "product"] if k in cols_lower), None)
        churn_col = next((cols_lower[k] for k in ["churned", "churn", "is_churned"] if k in cols_lower), None)

        total_revenue = float(df[rev_col].fillna(0).sum()) if rev_col else 0.0
        total_cost = float(df[cost_col].fillna(0).sum()) if cost_col else 0.0
        if profit_col:
            total_profit = float(df[profit_col].fillna(0).sum())
        elif rev_col and cost_col:
            total_profit = total_revenue - total_cost
        else:
            total_profit = 0.0

        profit_margin = round((total_profit / total_revenue) * 100.0, 2) if total_revenue > 0 else 0.0
        churn_rate = round(float(df[churn_col].dropna().mean()) * 100.0, 2) if churn_col and pd.api.types.is_numeric_dtype(df[churn_col]) else None

        def _group_metric(group_col: str | None) -> list[dict[str, Any]]:
            if not group_col or not rev_col:
                return []
            agg_dict: dict[str, tuple[str, str]] = {"revenue": (rev_col, "sum")}
            if profit_col:
                agg_dict["profit"] = (profit_col, "sum")
            if cost_col:
                agg_dict["cost"] = (cost_col, "sum")
            grouped = df.groupby(group_col, dropna=False).agg(**agg_dict).reset_index()
            grouped = grouped.sort_values("revenue", ascending=False).head(10)
            results = []
            for _, row in grouped.iterrows():
                rev = float(row["revenue"])
                prof = float(row["profit"]) if "profit" in grouped.columns else (rev - float(row["cost"]) if "cost" in grouped.columns else 0.0)
                results.append({
                    "label": str(row[group_col]),
                    "revenue": round(rev, 2),
                    "profit": round(prof, 2),
                    "margin_pct": round((prof / rev) * 100.0, 2) if rev > 0 else 0.0,
                })
            return results

        # Trend analysis over quarter or parsed date month
        trends: list[dict[str, Any]] = []
        if rev_col and date_col:
            temp = df.copy()
            temp["_dt"] = pd.to_datetime(temp[date_col], errors="coerce")
            temp = temp.dropna(subset=["_dt"]).sort_values("_dt")
            if len(temp) > 0:
                temp["_period"] = temp["_dt"].dt.to_period("M").astype(str)
                agg_cols = {rev_col: "sum"}
                if profit_col:
                    agg_cols[profit_col] = "sum"
                if cost_col:
                    agg_cols[cost_col] = "sum"
                monthly = temp.groupby("_period", sort=True).agg(agg_cols).reset_index()
                prev_rev = None
                for _, r in monthly.iterrows():
                    rev = float(r[rev_col])
                    prof = float(r[profit_col]) if profit_col else (rev - float(r[cost_col]) if cost_col else 0.0)
                    cost_v = float(r[cost_col]) if cost_col else max(0.0, rev - prof)
                    growth = round(((rev - prev_rev) / prev_rev) * 100.0, 2) if prev_rev and prev_rev > 0 else 0.0
                    prev_rev = rev
                    trends.append({
                        "period": str(r["_period"]),
                        "revenue": round(rev, 2),
                        "cost": round(cost_v, 2),
                        "profit": round(prof, 2),
                        "growth_pct": growth,
                    })
        elif rev_col and quarter_col:
            for item in _group_metric(quarter_col):
                trends.append({
                    "period": item["label"],
                    "revenue": item["revenue"],
                    "cost": round(item["revenue"] - item["profit"], 2),
                    "profit": item["profit"],
                    "growth_pct": 0.0,
                })

        trend_direction = "Stable"
        if len(trends) >= 2:
            first_half = np.mean([t["revenue"] for t in trends[: len(trends) // 2]])
            second_half = np.mean([t["revenue"] for t in trends[len(trends) // 2 :]])
            if second_half > first_half * 1.05:
                trend_direction = "Upward Growth"
            elif second_half < first_half * 0.95:
                trend_direction = "Downward Contraction"

        return {
            "kpis": {
                "total_revenue": round(total_revenue, 2),
                "total_cost": round(total_cost, 2),
                "total_profit": round(total_profit, 2),
                "profit_margin_pct": profit_margin,
                "record_count": int(len(df)),
                "churn_rate_pct": churn_rate,
                "trend_direction": trend_direction,
            },
            "by_region": _group_metric(region_col),
            "by_segment": _group_metric(seg_col),
            "by_category": _group_metric(cat_col),
            "monthly_trends": trends,
        }
