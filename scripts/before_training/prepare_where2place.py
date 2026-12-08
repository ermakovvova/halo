#!/usr/bin/env python
"""Write Where2Place (RoboPoint's free-space pointing benchmark, 100 images) as ``pointing`` evaluation rows: the
benchmark's task with Qwen-VL's 0-1000 coordinates and a tagged answer, its image and its mask as COCO RLE JSON text.

    halo run prepare-where2place --output_path data/where2place.parquet
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image as PILImage

from halo.log import configure_cli_logging
from scripts.before_training.pointing_rows import build_pointing_row, save_pointing_rows

logger = logging.getLogger(__name__)

DATASET = "wentao-yuan/where2place"
REVISION = "54e4be4680a4f6c3b9348e5af3497cc36dedc08d"


def target_mask(root: Path, stem: str) -> np.ndarray:
    """The lossless PNG mask where the release has one; else its JPEG, whose compression noise the threshold drops."""
    png = root / "masks" / f"{stem}.png"
    path = png if png.is_file() else root / "masks" / f"{stem}.jpg"
    with PILImage.open(path) as mask:
        return np.asarray(mask.convert("L")) > 127


def build_row(root: Path, question: dict) -> dict:
    image = root / "images" / question["image"]
    mask = target_mask(root, Path(question["image"]).stem)
    with PILImage.open(image) as opened:
        width, height = opened.size
    if mask.shape != (height, width):
        raise ValueError(f"{question['image']}: mask {mask.shape[::-1]} does not match image {(width, height)}")
    return build_pointing_row(
        str(question["question_id"]), question["category"], question["text"], image.read_bytes(), mask
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output_path", required=True, type=Path, help="parquet file to write")
    parser.add_argument("--revision", default=REVISION, help=f"dataset revision (default: {REVISION[:12]})")
    args = parser.parse_args()
    configure_cli_logging()

    root = Path(snapshot_download(DATASET, repo_type="dataset", revision=args.revision))
    lines = (root / "point_questions.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [build_row(root, json.loads(line)) for line in lines if line.strip()]
    save_pointing_rows(rows, args.output_path)
    logger.info(f"{len(rows)} questions written to {args.output_path}")


if __name__ == "__main__":
    main()
