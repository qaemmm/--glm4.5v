import argparse
from pathlib import Path

from config import Config
from pipeline import ProcessingPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AutoCleaner CLI")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config file")
    parser.add_argument("--mode", type=str, default="power", choices=["power", "speed", "detect"], help="Processing mode")
    parser.add_argument("--input", type=str, required=True, help="Input image file or folder")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker threads for folder processing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config.load(args.config)
    pipeline = ProcessingPipeline(cfg)

    input_path = Path(args.input)
    if input_path.is_dir():
        result = pipeline.process_folder(str(input_path), mode=args.mode, workers=args.workers)
        print(result)
    else:
        result = pipeline.process_image(str(input_path), mode=args.mode)
        print(result)


if __name__ == "__main__":
    main()
