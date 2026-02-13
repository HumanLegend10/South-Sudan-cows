from __future__ import annotations
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader
import torch.nn.functional as F

from src.common import load_config, set_seed, ensure_dirs, save_json
from src.features.dataset import RasterPresenceDataset
from src.models.presence_unet import TinyUNet, count_parameters


def _metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        'auroc': float(roc_auc_score(y_true, y_prob)),
        'ap': float(average_precision_score(y_true, y_prob)),
        'f1': float(f1_score(y_true, y_pred)),
        'iou': float((np.logical_and(y_true == 1, y_pred == 1).sum()) / (np.logical_or(y_true == 1, y_pred == 1).sum() + 1e-6)),
    }


def _baseline(meta: pd.DataFrame) -> dict:
    feats = []
    labels = []
    for _, row in meta.iterrows():
        import rasterio
        with rasterio.open(row.image_path) as src:
            x = src.read()
        with rasterio.open(row.label_path) as src:
            y = src.read(1)
        ndvi = x[4].mean(); dist_water = x[10].mean(); slope = x[8].mean()
        feats.append([ndvi, 1 - dist_water, 1 - slope])
        labels.append(int(y.mean() > 0.2))
    X = np.array(feats)
    y = np.array(labels)
    clf = LogisticRegression(max_iter=200).fit(X, y)
    prob = clf.predict_proba(X)[:, 1]
    pred = (prob > 0.5).astype(int)
    return {'baseline_presence_f1': float(f1_score(y, pred)), 'baseline_presence_auroc': float(roc_auc_score(y, prob))}


def train(config_path: str = 'configs/default.yaml') -> dict:
    cfg = load_config(config_path)
    ensure_dirs(cfg)
    set_seed(cfg['project']['seed'])
    device = 'cpu'

    meta = pd.read_parquet(cfg['paths']['metadata'])
    train_ds = RasterPresenceDataset(meta, 'train')
    val_ds = RasterPresenceDataset(meta, 'val')

    train_dl = DataLoader(train_ds, batch_size=cfg['training']['batch_size'], shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=cfg['training']['batch_size'])

    model = TinyUNet(in_channels=len(cfg['data']['bands'])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['training']['lr'])

    for _ in range(cfg['training']['epochs']):
        model.train()
        for x, y, _, _ in train_dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    probs, truths = [], []
    st = time.time()
    with torch.no_grad():
        for x, y, _, _ in val_dl:
            logits = model(x.to(device))
            p = torch.sigmoid(logits).cpu().numpy().ravel()
            t = y.numpy().ravel()
            probs.append(p); truths.append(t)
    latency_ms = (time.time() - st) * 1000 / max(1, len(val_ds))
    probs = np.concatenate(probs)
    truths = np.concatenate(truths).astype(int)
    preds = (probs > 0.5).astype(int)
    metrics = _metrics(truths, probs, preds)
    metrics['params'] = count_parameters(model)
    metrics['cpu_latency_ms_per_tile'] = float(latency_ms)

    torch.save(model.state_dict(), cfg['paths']['model_fp32'])

    # movement forecasting model (cell transition proxy)
    flow_rows = []
    for tile_id, g in meta.groupby('tile_id'):
        g = g.sort_values('week')
        centroids = []
        for _, row in g.iterrows():
            import rasterio
            with rasterio.open(row.label_path) as src:
                y = src.read(1)
            ys, xs = np.where(y > 0.5)
            if len(xs) == 0:
                centroids.append((128, 128))
            else:
                centroids.append((float(xs.mean()), float(ys.mean())))
        for i in range(len(centroids) - 1):
            x1, y1 = centroids[i]
            x2, y2 = centroids[i + 1]
            flow_rows.append([x1, y1, i, x2, y2])
    flow = np.array(flow_rows, dtype=np.float32)
    Xf, yf = flow[:, :3], flow[:, 3:]
    fr = LogisticRegression(max_iter=200)
    yclass = ((yf[:, 0] > 128).astype(int) * 2 + (yf[:, 1] > 128).astype(int))
    fr.fit(Xf, yclass)
    joblib.dump(fr, cfg['paths']['forecast_model'])

    baseline = _baseline(meta[meta['split'] == 'val'])
    metrics.update(baseline)
    save_json(str(Path(cfg['paths']['artifacts']) / 'metrics.json'), metrics)
    return metrics


if __name__ == '__main__':
    print(train())
