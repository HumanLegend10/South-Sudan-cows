from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
import torch
from src.common import load_config
from src.models.presence_unet import TinyUNet


def predict(config_path: str = 'configs/default.yaml', split: str = 'test') -> pd.DataFrame:
    cfg = load_config(config_path)
    model = TinyUNet(in_channels=len(cfg['data']['bands']))
    model.load_state_dict(torch.load(cfg['paths']['model_fp32'], map_location='cpu'))
    model.eval()

    meta = pd.read_parquet(cfg['paths']['metadata'])
    rows = []
    outdir = Path(cfg['paths']['artifacts']) / 'preds'
    outdir.mkdir(parents=True, exist_ok=True)

    for _, row in meta[meta['split'] == split].iterrows():
        with rasterio.open(row.image_path) as src:
            x = src.read().astype('float32')
            profile = src.profile
        xt = torch.tensor(x[None, ...])
        with torch.no_grad():
            p = torch.sigmoid(model(xt)).squeeze().numpy().astype('float32')
        unc = float(np.var(p))
        out = outdir / f'pred_tile{int(row.tile_id):03d}_w{int(row.week):02d}.tif'
        profile.update(count=1, dtype='float32')
        with rasterio.open(out, 'w', **profile) as dst:
            dst.write(p, 1)
        rows.append({'tile_id': int(row.tile_id), 'week': int(row.week), 'pred_path': str(out), 'uncertainty': unc, 'presence_mean': float(p.mean())})

    pred_df = pd.DataFrame(rows)
    pred_df.to_parquet(Path(cfg['paths']['artifacts']) / f'predictions_{split}.parquet', index=False)
    return pred_df

