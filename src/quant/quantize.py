from __future__ import annotations
import torch
from src.common import load_config
from src.models.presence_unet import TinyUNet


def quantize_model(config_path: str = 'configs/default.yaml') -> str:
    cfg = load_config(config_path)
    model = TinyUNet(in_channels=len(cfg['data']['bands']))
    model.load_state_dict(torch.load(cfg['paths']['model_fp32'], map_location='cpu'))
    model.eval()

    qmodel = torch.quantization.quantize_dynamic(model, {torch.nn.Conv2d, torch.nn.Linear}, dtype=torch.qint8)
    torch.save(qmodel.state_dict(), cfg['paths']['model_int8'])

    dummy = torch.randn(1, len(cfg['data']['bands']), cfg['data']['tile_size'], cfg['data']['tile_size'])
    torch.onnx.export(model, dummy, cfg['paths']['onnx_path'], input_names=['input'], output_names=['logits'], opset_version=12)
    return cfg['paths']['model_int8']


if __name__ == '__main__':
    print(quantize_model())
