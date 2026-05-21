from __future__ import annotations

import argparse

from src.app import main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Tello CIFAR-10 classifier in camera-only or takeoff mode."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--takeoff",
        action="store_true",
        help="Override config and make the drone take off, hover, and classify.",
    )
    mode.add_argument(
        "--no-takeoff",
        action="store_true",
        help="Override config and keep the drone on the ground while classifying.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    auto_takeoff_override = None
    if args.takeoff:
        auto_takeoff_override = True
    elif args.no_takeoff:
        auto_takeoff_override = False

    main(auto_takeoff_override=auto_takeoff_override)
