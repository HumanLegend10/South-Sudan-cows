from __future__ import annotations
from pathlib import Path
import io
import numpy as np
import pandas as pd
import rasterio
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
from src.common import load_config

app = FastAPI(title='South Sudan Cattle Proxy API')
cfg = load_config()


@app.get('/health')
def health():
    return {'status': 'ok', 'mode': cfg['project']['mode']}


@app.get('/presence/{tile_id}/{week}')
def presence(tile_id: int, week: int):
    path = Path(cfg['paths']['artifacts']) / 'preds' / f'pred_tile{tile_id:03d}_w{week:02d}.tif'
    if not path.exists():
        return JSONResponse({'error': 'prediction not found'}, status_code=404)
    with rasterio.open(path) as src:
        arr = src.read(1)
    rgba = np.uint8(np.clip(arr, 0, 1) * 255)
    img = Image.fromarray(rgba)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    return StreamingResponse(buf, media_type='image/png')


@app.get('/forecast')
def forecast_geojson():
    fp = Path(cfg['paths']['artifacts']) / 'forecast.parquet'
    if not fp.exists():
        return JSONResponse({'error': 'forecast not available'}, status_code=404)
    df = pd.read_parquet(fp)
    feats = []
    for _, r in df.iterrows():
        feats.append({
            'type': 'Feature',
            'properties': {
                'tile_id': int(r.tile_id),
                'from_week': int(r.from_week),
                'horizon_week': int(r.horizon_week),
                'movement_likelihood': float(r.movement_likelihood),
                'uncertainty': float(r.uncertainty),
            },
            'geometry': {'type': 'Point', 'coordinates': [float(r.to_x), float(r.to_y)]},
        })
    return {'type': 'FeatureCollection', 'features': feats}
