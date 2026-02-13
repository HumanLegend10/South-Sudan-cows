from __future__ import annotations
from pathlib import Path
import pandas as pd
import folium
from src.common import load_config


def build_map(config_path: str = 'configs/default.yaml') -> str:
    cfg = load_config(config_path)
    meta = pd.read_parquet(cfg['paths']['metadata'])
    preds = pd.read_parquet(Path(cfg['paths']['artifacts']) / 'predictions_test.parquet')
    forecast = pd.read_parquet(Path(cfg['paths']['artifacts']) / 'forecast.parquet')

    m = folium.Map(location=[7.5, 30.0], zoom_start=5, tiles='CartoDB positron')
    merged = preds.merge(meta[['tile_id', 'week', 'x0', 'y0']], on=['tile_id', 'week'], how='left')
    for _, r in merged.iterrows():
        folium.CircleMarker(
            location=[r.y0, r.x0], radius=4,
            popup=f"tile={int(r.tile_id)} week={int(r.week)} presence={r.presence_mean:.2f} unc={r.uncertainty:.3f}",
            color='red', fill=True, fill_opacity=min(1, r.presence_mean + 0.1)
        ).add_to(m)
    for _, r in forecast.iterrows():
        folium.Marker(location=[7 + (r.to_y/256), 28 + (r.to_x/256)],
                      popup=f"tile={int(r.tile_id)} P(move)={r.movement_likelihood:.2f}").add_to(m)

    out = cfg['paths']['map_path']
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    m.save(out)
    return out


if __name__ == '__main__':
    print(build_map())
