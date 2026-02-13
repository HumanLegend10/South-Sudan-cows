from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.common import load_config


def forecast(config_path: str = 'configs/default.yaml') -> pd.DataFrame:
    cfg = load_config(config_path)
    model = joblib.load(cfg['paths']['forecast_model'])
    pred_df = pd.read_parquet(Path(cfg['paths']['artifacts']) / 'predictions_test.parquet')

    records = []
    for tile_id, g in pred_df.groupby('tile_id'):
        g = g.sort_values('week')
        if len(g) < 2:
            continue
        week = int(g.week.iloc[-1])
        presence = float(g.presence_mean.iloc[-1])
        # proxy state vector centered in tile
        x = np.array([[128 * presence, 128 * (1 - presence), week]], dtype=np.float32)
        proba = model.predict_proba(x)[0]
        topk = np.argsort(proba)[::-1][: cfg['forecast']['top_k']]
        for rank, cls in enumerate(topk, start=1):
            tx = 192 if cls in [2, 3] else 64
            ty = 192 if cls in [1, 3] else 64
            records.append({
                'tile_id': int(tile_id),
                'from_week': week,
                'horizon_week': min(week + rank, cfg['data']['num_weeks'] - 1),
                'to_x': tx,
                'to_y': ty,
                'movement_likelihood': float(proba[cls]),
                'uncertainty': float(1.0 - proba[cls]),
            })
    out = pd.DataFrame(records)
    out.to_parquet(Path(cfg['paths']['artifacts']) / 'forecast.parquet', index=False)
    return out

