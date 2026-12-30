"""
baseline.py - compare the 24h model with a simple rule on the current feature table.

The rule ranks each hour and town by its number of hours with an order in the last 24 hours.
Build the table first: python src/v2/build_features.py. It starts after the training and test
data of the model (Jan 2024 to Mar 2026) as long as its first day is later than 30 Mar 2026.

Usage:
    python src/v2/baseline.py
"""
from __future__ import annotations

import json

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def compare(rows: pd.DataFrame, model: pd.Series) -> pd.DataFrame:
    """PR-AUC and ROC-AUC of the model and the rule, on the rows with 24 hours of history."""
    rows = rows.assign(model=model).sort_values(['town', 'ts'])
    rows['rule'] = (rows.groupby('town', observed=True)['is_active']
                        .transform(lambda s: s.rolling(24, min_periods=24).sum()))
    rows = rows.dropna(subset=['rule'])
    print(f'{rows["ts"].min()} to {rows["ts"].max()}, {len(rows):,} rows, base rate {rows["y_24h"].mean():.3f}')
    return pd.DataFrame({name: {'PR-AUC': average_precision_score(rows['y_24h'], rows[name]),
                                'ROC-AUC': roc_auc_score(rows['y_24h'], rows[name])} for name in ('model', 'rule')}).T


def main() -> None:
    import lightgbm as lgb      # not in requirements.txt, so the test can run without it
    from predict import FEAT, MODELS_DIR

    rows = pd.read_parquet(FEAT)
    towns = pd.get_dummies(rows['town'], prefix='town', dtype='int8')
    cols = json.loads((MODELS_DIR / 'feature_cols.json').read_text())
    X = pd.concat([rows.drop(columns='town'), towns], axis=1).reindex(columns=cols, fill_value=0)
    p = lgb.Booster(model_file=str(MODELS_DIR / 'model_y_24h.txt')).predict(X.values)
    print(compare(rows, pd.Series(p, index=rows.index)).round(2))


if __name__ == '__main__':
    main()
