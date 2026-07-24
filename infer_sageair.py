from __future__ import annotations

import argparse

from sageair_intelligence.inference import predict_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SageAir Intelligence Healthy/Unhealthy predictions on a manifest."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to model.pt")
    parser.add_argument("--manifest", required=True, help="Input CSV manifest")
    parser.add_argument("--output", required=True, help="Output predictions CSV")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--disable-quality-gate",
        action="store_true",
        help="Do not flag dark, overexposed, low-contrast, or blurred images.",
    )
    args = parser.parse_args()
    result = predict_manifest(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        output_path=args.output,
        batch_size=args.batch_size,
        quality_gate=not args.disable_quality_gate,
    )
    print(result.head().to_string(index=False))
    print(f"\nSaved {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
