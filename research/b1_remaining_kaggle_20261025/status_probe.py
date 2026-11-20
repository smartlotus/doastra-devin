"""Venv-side minimal kernel status probe (no numpy/torch dependencies)."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ref', required=True)
    args = parser.parse_args()
    from research.kaggle_adapter_20261024.account import authenticated_api
    try:
        value = authenticated_api().kernels_status(args.ref).to_dict()
        print(json.dumps(value))
    except Exception as error:
        print(json.dumps({'error_type': type(error).__name__}))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
