from __future__ import annotations
import argparse
from src.data.prepare import prepare_data
from src.models.train import train
from src.quant.quantize import quantize_model
from src.models.infer import predict
from src.models.forecast import forecast
from src.viz.map import build_map


def main():
    p = argparse.ArgumentParser(description='South Sudan cattle proxy pipeline')
    p.add_argument('command', choices=['prepare_data', 'train', 'quantize', 'predict', 'forecast', 'viz'])
    p.add_argument('--config', default='configs/default.yaml')
    args = p.parse_args()

    if args.command == 'prepare_data':
        df = prepare_data(args.config)
        print(f'prepared {len(df)} samples')
    elif args.command == 'train':
        print(train(args.config))
    elif args.command == 'quantize':
        print(quantize_model(args.config))
    elif args.command == 'predict':
        print(predict(args.config).head())
    elif args.command == 'forecast':
        print(forecast(args.config).head())
    elif args.command == 'viz':
        print(build_map(args.config))


if __name__ == '__main__':
    main()
