"""The simple rule in src/v2/baseline.py counts only the last 24 hours of the same town."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'v2'))
import baseline


def test_rule_ranks_a_busy_town_above_a_calm_town():
    ts = pd.date_range('2026-07-01', periods=30, freq='h')
    rows = pd.concat([pd.DataFrame({'town': t, 'ts': ts, 'is_active': a, 'y_24h': a}) for t, a in (('A', 0), ('B', 1))],
                     ignore_index=True)
    out = baseline.compare(rows, 1.0 - rows['y_24h'])
    assert out.loc['rule'].tolist() == [1, 1]
    assert out.loc['model', 'ROC-AUC'] == 0
