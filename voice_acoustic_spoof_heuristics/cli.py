"""CLI for Voice Acoustic Spoof Heuristics."""
import argparse
import json
import sys
from typing import List, Optional
from .core import AcousticFrame, AcousticValidationError, VoiceSpoofAnalyzer

_DEMO_FRAMES = [
    AcousticFrame(0.0, 31.0, 0.56, 132.0, 0.04, 0.18, ultrasonic_energy_ratio=0.02, codec_discontinuity_score=0.10),
    AcousticFrame(20.0, 31.1, 0.59, 132.1, 0.04, 0.19, ultrasonic_energy_ratio=0.03, codec_discontinuity_score=0.12),
    AcousticFrame(40.0, 44.5, 0.62, 132.0, 0.05, 0.18, ultrasonic_energy_ratio=0.22, codec_discontinuity_score=0.78),
]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score voice turns for deepfake spoofing & ultrasonic injection")
    parser.add_argument("--file", help="JSON file containing a list of AcousticFrame dicts")
    parser.add_argument("--turn-id", default="turn-demo")
    parser.add_argument("--ultrasonic-threshold", type=float, default=0.14)
    args = parser.parse_args(argv)

    try:
        if args.file:
            with open(args.file, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            frames = [AcousticFrame(**item) for item in raw]
        else:
            frames = _DEMO_FRAMES

        report = VoiceSpoofAnalyzer(ultrasonic_threshold=args.ultrasonic_threshold).analyze(
            frames, turn_id=args.turn_id
        )
    except (AcousticValidationError, TypeError, KeyError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1

    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
