from __future__ import annotations
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset


class RasterPresenceDataset(Dataset):
    def __init__(self, meta: pd.DataFrame, split: str = 'train'):
        self.meta = meta[meta['split'] == split].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int):
        row = self.meta.iloc[idx]
        with rasterio.open(row.image_path) as src:
            x = src.read().astype('float32')
        with rasterio.open(row.label_path) as src:
            y = src.read(1).astype('float32')
        return torch.tensor(x), torch.tensor(y[None, ...]), torch.tensor(row.week, dtype=torch.long), torch.tensor(row.tile_id, dtype=torch.long)
