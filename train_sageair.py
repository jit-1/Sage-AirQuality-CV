from __future__ import annotations

import argparse

from sageair_intelligence.training import train_from_config
from sageair_intelligence.utils import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a SageAir Intelligence Healthy/Unhealthy multimodal air-quality classifier."
    )
    parser.add_argument("--config", required=True, help="Path to YAML configuration.")
    args = parser.parse_args()
    metrics = train_from_config(load_yaml(args.config))
    print("\nFinal test metrics:")
    for name, value in metrics["test"].items():
        print(f"  {name}: {value}")


if __name__ == "__main__":
    main()
