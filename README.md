# South Sudan Cattle Presence/Movement Proxy Prototype

> **Sentinel-2 cannot detect cattle breed or individual animals.** This project predicts **herd presence proxies** and **movement probability** at coarse grid scale for humanitarian early-warning support.

## What this does
- Builds a full architecture: **ingestion → features → training → quantization → inference → forecasting → map + API**.
- Supports real-data wiring, but defaults to **MOCK SIMULATION** (synthetic Sentinel-2-like rasters + weak labels) so it runs offline.
- Outputs:
  1. Presence probability rasters/grids
  2. 1–4 week movement likelihood (flow proxy between cells)
  3. Uncertainty score

## Repository layout
```
src/
  data/prepare.py
  features/dataset.py
  models/presence_unet.py
  models/train.py
  models/infer.py
  models/forecast.py
  quant/quantize.py
  api/server.py
  viz/map.py
  cli.py
configs/default.yaml
docs/ARCHITECTURE.md
requirements.txt
```

## Quickstart (Synthetic, CPU, <10 min small run)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.cli prepare_data --config configs/default.yaml
python -m src.cli train --config configs/default.yaml
python -m src.cli quantize --config configs/default.yaml
python -m src.cli predict --config configs/default.yaml
python -m src.cli forecast --config configs/default.yaml
python -m src.cli viz --config configs/default.yaml

uvicorn src.api.server:app --host 0.0.0.0 --port 8000
```

Open generated map:
- `artifacts/forecast_map.html`

Test API:
```bash
curl http://localhost:8000/health
curl http://localhost:8000/forecast
# PNG heatmap example
curl -o tile.png http://localhost:8000/presence/005/10
```

## Data pipeline details
- AOI configurable in `configs/default.yaml` (South Sudan bbox default).
- Inputs/features:
  - Sentinel-2 SR-like bands: `B2,B3,B4,B8`
  - Indices: `NDVI, NDWI, NBR`
  - Topography/geography: `ELEV,SLOPE,ASPECT,DIST_WATER,DIST_SETTLEMENT`
- Unified tiling: `256x256`, weekly snapshots.
- Storage:
  - GeoTIFF for features + labels + predictions
  - metadata parquet at `data/metadata.parquet`

## Labels/supervision
- Real labels path can be integrated (bomas/camps/grazing polygons/aid reports).
- Default weak synthetic labels are generated from rules:
  - higher presence near water
  - greener vegetation (NDVI proxy)
  - low slope and seasonality
  - migration corridor noise field

## Modeling
- Presence model: **Tiny U-Net** segmentation with BCE loss.
- Forecast model: lightweight transition classifier (tile-level next-cell class proxy).
- Baseline heuristic: logistic model using NDVI + water proximity + slope.

### Evaluation outputs
- Presence: AUROC, AP(PR), F1, IoU
- Forecast proxy: top-k next-cell probabilities (from classifier distribution)
- Uncertainty: output variance / probability complement in flow predictions
- Additional stats: parameter count + CPU latency per tile

## Quantization and deployment
- Saves FP32 model and attempts INT8 quantized model state.
- Exports ONNX (`artifacts/model.onnx`) for ONNX Runtime deployment.

## Switch to real data
1. Set `data.synthetic: false` and implement external ingestion in `src/data/prepare.py`:
   - Sentinel-2 SR (B2/B3/B4/B8)
   - SRTM/DEM derivatives
   - optional WorldCover/roads/rivers/settlements
2. Keep file schema identical (GeoTIFF + metadata parquet).
3. Load real weak/strong labels and replace synthetic label block.
4. Re-run same CLI pipeline unchanged.

## Ethics & safety
- Do **not** infer individual people/households.
- Do **not** claim breed-level detection from Sentinel-2.
- Use aggregate outputs only for humanitarian planning and early-warning triage.
- Publish uncertainty and avoid deterministic interpretation in sensitive contexts.
