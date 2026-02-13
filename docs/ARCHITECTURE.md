# Architecture & Reasoning

## Why Sentinel-2 cannot do individual/breed detection
Sentinel-2 10 m pixels are too coarse to resolve individual cattle morphology, and breed-specific markers (e.g., horn geometry/body shape) are far below pixel resolution. This prototype therefore does **not** claim individual or Ankole-only detection. It predicts **cattle presence/pressure proxies** and movement likelihood at aggregate grid scale.

## Proxy targets
1. **Presence probability raster**: per-pixel/per-grid estimate of likely herd pressure based on vegetation/water/topography proxies.
2. **Movement likelihood**: 1–4 week next-cell transition likelihood (tile-level flow proxy).
3. **Uncertainty**: variance/entropy-style uncertainty estimate attached to each prediction.

## Pipeline
1. Data ingestion (real or synthetic fallback with same schema).
2. Feature engineering: Sentinel-like bands + NDVI/NDWI/NBR + DEM/slope/aspect + distances.
3. Segmentation model (Tiny UNet) for presence proxy.
4. Lightweight temporal/transition model for movement forecasting.
5. INT8 export path for edge runtime.
6. Product layer: CLI + FastAPI + Folium map.

## MOCK SIMULATION mode
When real labels/data are unavailable, default mode generates realistic synthetic weekly tiles and weak labels from water/vegetation/seasonality/corridor rules while preserving real production interfaces.
