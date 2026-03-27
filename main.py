import argparse
from config import AppConfig
from src.pipeline import DetectionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Table clearance detection")
    parser.add_argument("--video", type=str, default="video1.mp4")
    parser.add_argument("--output", type=str, default="output.mp4")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--zone", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="Table zone: x y width height")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = AppConfig()
    cfg.video.input_path = args.video
    cfg.video.output_path = args.output
    cfg.video.zone = tuple(args.zone) if args.zone else None
    cfg.detection.confidence_threshold = args.conf
    DetectionPipeline(cfg).run()


if __name__ == "__main__":
    main()