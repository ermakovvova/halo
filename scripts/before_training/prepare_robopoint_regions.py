#!/usr/bin/env python
"""Write RoboPoint's free-space questions (``region_ref``) as ``pointing`` train and test rows, each target the convex
hull of the answer's points dilated by ``--radius``, its images streamed from the start of the release's archive, and
the train rows again as SFT conversations answering with the first ``--reference_points`` of those points.

    halo run prepare-robopoint-regions --output_dir data/robopoint-regions --train_size 5000 --test_size 200
"""

import argparse
import io
import json
import logging
import re
import tarfile
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from huggingface_hub import hf_hub_download, hf_hub_url
from PIL import Image as PILImage

from halo.log import configure_cli_logging
from scripts.before_training.pointing_rows import (
    build_pointing_row,
    build_sft_row,
    save_pointing_rows,
    task_of,
)

logger = logging.getLogger(__name__)

DATASET = "wentao-yuan/robopoint-data"
REVISION = "7b06a4831afe7d5d46f19db0f0042ab4f58388e8"
# The archive's first part: a gzip stream read from its start yields whole members without the other parts.
IMAGES = "images/region_ref.tar.gz.part_00"
_NUMBER = r"-?(?:\d+(?:\.\d*)?|\.\d+)"
_POINT = re.compile(rf"\(\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)")


def convex_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Andrew's monotone chain: the hull's vertices, collinear ones dropped, counter-clockwise with y up (clockwise on
    screen, where y points down)."""
    unique = sorted(set(points))
    if len(unique) <= 2:
        return unique

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def dilated_hull_mask(points: list[tuple[float, float]], height: int, width: int, radius: float) -> np.ndarray:
    """Pixels whose centre lies in the hull of ``points`` (pixel coordinates) or within ``radius`` pixels of it."""
    hull = np.asarray(convex_hull(points), dtype=np.float64)
    ys, xs = np.mgrid[0:height, 0:width]
    centres = np.stack([xs + 0.5, ys + 0.5], axis=-1)
    nearest = np.full((height, width), np.inf)
    edges = [(hull[i], hull[(i + 1) % len(hull)]) for i in range(len(hull))] if len(hull) > 1 else [(hull[0], hull[0])]
    inside = np.full((height, width), len(hull) >= 3)
    for start, end in edges:
        direction = end - start
        offset = centres - start
        span = float(direction @ direction)
        t = np.clip((offset @ direction) / span, 0.0, 1.0) if span else np.zeros((height, width))
        nearest = np.minimum(nearest, np.linalg.norm(offset - t[..., None] * direction, axis=-1))
        if len(hull) >= 3:
            inside &= direction[0] * offset[..., 1] - direction[1] * offset[..., 0] >= 0
    return inside | (nearest <= radius)


def answer_points(answer: str) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x, y in _POINT.findall(answer)]


def build_row(item: dict, image: bytes, radius: float, reference_points: int) -> tuple[dict, dict]:
    """The pointing row and its SFT conversation."""
    with PILImage.open(io.BytesIO(image)) as opened:
        width, height = opened.size
    normalized = answer_points(item["conversations"][1]["value"])
    points = [(x * width, y * height) for x, y in normalized]
    mask = dilated_hull_mask(points, height, width, radius * float(np.hypot(height, width)))
    category = item["id"].rsplit("_", 1)[-1]
    row = build_pointing_row(item["id"], category, item["conversations"][0]["value"], image, mask)
    return row, build_sft_row(row, normalized[:reference_points])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--output_dir", required=True, type=Path, help="directory for train.parquet, test.parquet and sft.parquet"
    )
    parser.add_argument("--train_size", type=int, default=5000, help="train questions (default: 5000)")
    parser.add_argument(
        "--test_size",
        type=int,
        default=200,
        help="at least this many test questions, on images train never sees (default: 200)",
    )
    parser.add_argument("--min_points", type=int, default=3, help="fewest answer points a question keeps (default: 3)")
    parser.add_argument(
        "--max_points",
        type=int,
        default=100,
        help="most answer points a question keeps; the pointing term's max_points must reach it (default: 100)",
    )
    parser.add_argument(
        "--reference_points",
        type=int,
        default=8,
        help="points in each SFT answer; the pointing term scores more than its max_points as 0 (default: 8)",
    )
    parser.add_argument("--radius", type=float, default=0.03, help="hull dilation over the diagonal (default: 0.03)")
    parser.add_argument("--revision", default=REVISION, help=f"dataset revision (default: {REVISION[:12]})")
    args = parser.parse_args()
    if args.train_size < 1 or args.test_size < 1:
        parser.error("--train_size and --test_size must be at least 1")
    if not 1 <= args.min_points <= args.max_points:
        parser.error("--min_points must be at least 1 and at most --max_points")
    if args.reference_points < 1:
        parser.error("--reference_points must be at least 1")
    if args.radius <= 0:
        parser.error("--radius must be positive: a hull of collinear points has no interior, only its dilation")
    configure_cli_logging()

    annotations = hf_hub_download(DATASET, "robopoint_1432k.json", repo_type="dataset", revision=args.revision)
    by_image: dict[str, list[dict]] = defaultdict(list)
    for item in json.loads(Path(annotations).read_text(encoding="utf-8")):
        points = answer_points(item["conversations"][1]["value"])
        if (
            item["id"].startswith("region_ref/")
            and args.min_points <= len(points) <= args.max_points
            and all(0 <= coordinate <= 1 for point in points for coordinate in point)
        ):
            try:
                task_of(item["conversations"][0]["value"])  # a question of another template fails before the stream
            except ValueError as error:
                raise ValueError(f"row {item['id']}: {error}") from error
            by_image[item["image"]].append(item)

    test: list[tuple[dict, dict]] = []
    train: list[tuple[dict, dict]] = []
    url = hf_hub_url(DATASET, IMAGES, repo_type="dataset", revision=args.revision)
    try:
        # No token: the public archive redirects to a CDN, and urllib would forward an Authorization header there.
        with urlopen(url, timeout=60) as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                items = by_image.get(member.name)
                if not member.isfile() or not items:
                    continue
                image = archive.extractfile(member).read()
                # Every question of one image goes to one split, so the test images are ones training never saw.
                split = test if len(test) < args.test_size else train
                split.extend(build_row(item, image, args.radius, args.reference_points) for item in items)
                if len(train) >= args.train_size:
                    break
    except (tarfile.ReadError, EOFError) as error:
        # The archive part's end cuts its gzip stream mid-member; a corrupt or cut download ends the same way.
        raise RuntimeError(
            f"the image stream ended at {len(train)} train questions ({error}); lower --train_size or --test_size, "
            "or retry if the download was cut"
        ) from error
    if len(train) < args.train_size:
        raise RuntimeError(
            f"the archive part ran out at {len(train)} train questions; lower --train_size or --test_size"
        )
    save_pointing_rows([row for row, _ in test], args.output_dir / "test.parquet")
    save_pointing_rows([row for row, _ in train[: args.train_size]], args.output_dir / "train.parquet")
    save_pointing_rows([sft for _, sft in train[: args.train_size]], args.output_dir / "sft.parquet")
    logger.info(f"{args.train_size} train (and SFT) and {len(test)} test questions written to {args.output_dir}")


if __name__ == "__main__":
    main()
