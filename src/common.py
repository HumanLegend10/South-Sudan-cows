from __future__ import annotations
import json
import random
from pathlib import Path
import numpy as np
import torch
import yaml


def load_config(path: str = 'configs/default.yaml') -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def ensure_dirs(cfg: dict) -> None:
    for p in [cfg['data']['output_dir'], cfg['paths']['artifacts']]:
        Path(p).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(path: str, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
