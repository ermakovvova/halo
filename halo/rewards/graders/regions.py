"""Target regions of a pointing reward: a binary mask in COCO uncompressed RLE, encoded from a mask's rows and queried
run by run without decoding."""

import bisect
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def encode_coco_rle(rows: Sequence[Sequence[bool]]) -> dict[str, Any]:
    """COCO uncompressed RLE (``{"size": [h, w], "counts": [...]}``) of a row-major binary mask: column-major runs, the
    first counting background pixels."""
    height, width = len(rows), len(rows[0]) if rows else 0
    if not width or any(len(row) != width for row in rows):
        lengths = [len(row) for row in rows]
        raise ValueError(f"a mask to encode is a non-empty list of equal-length rows, got row lengths {lengths}")
    counts, current, run = [], False, 0
    for col in range(width):
        for row in range(height):
            value = bool(rows[row][col])
            if value != current:
                counts.append(run)
                current, run = value, 0
            run += 1
    counts.append(run)
    return {"size": [height, width], "counts": counts}


@dataclass(frozen=True)
class MaskRegion:
    """A ``height`` x ``width`` binary mask. ``ends`` are the cumulative run ends of COCO's column-major RLE, whose
    first run counts background pixels (0 when the mask starts on the target)."""

    height: int
    width: int
    ends: tuple[int, ...]

    @classmethod
    def from_coco_rle(cls, raw: Mapping[str, Any] | str) -> "MaskRegion":
        """``{"size": [h, w], "counts": [...]}``, or its JSON text. Raises ``ValueError`` on a malformed mask or one
        with no target pixel: a bad row would otherwise score every completion 0 with no error."""
        rle = raw
        if isinstance(raw, str):
            try:
                rle = json.loads(raw)
            except json.JSONDecodeError:
                raise ValueError(
                    f"a target region's text is not JSON, got {raw!r:.200}; store each row's mask as the JSON text "
                    "of its COCO RLE (json.dumps), and drop a row without one"
                ) from None
        if not isinstance(rle, Mapping) or "size" not in rle or "counts" not in rle:
            raise ValueError(
                f"a target region is a COCO RLE mapping with 'size' and 'counts', got {raw!r:.200}; re-encode the "
                "row's mask with compressed=False"
            )
        size, counts = rle["size"], rle["counts"]
        if (
            not isinstance(size, list | tuple)
            or len(size) != 2
            or not all(type(side) is int and side > 0 for side in size)
        ):
            raise ValueError(f"a target region's size is [height, width] of positive ints, got {size!r}")
        if not isinstance(counts, list | tuple) or not all(type(c) is int and c >= 0 for c in counts):
            raise ValueError(
                "a target region's counts are the uncompressed RLE's non-negative ints; encode the mask with "
                "compressed=False (a compressed RLE is a string)"
            )
        height, width = size
        ends, total = [], 0
        for count in counts:
            total += count
            ends.append(total)
        if total != height * width:
            raise ValueError(
                f"a target region's counts sum to {total}, not its {height}x{width}={height * width}; re-encode the "
                "mask with its own [height, width] as size"
            )
        if not any(counts[1::2]):
            raise ValueError("a target region has no target pixel; drop the row, since no point can score on it")
        return cls(height, width, tuple(ends))

    def contains(self, row: int, col: int) -> bool:
        """Whether pixel ``(row, col)`` is on the target; a pixel outside the mask is not."""
        if not (0 <= row < self.height and 0 <= col < self.width):
            return False
        return bisect.bisect_right(self.ends, col * self.height + row) % 2 == 1

    def distance(self, row: float, col: float) -> float:
        """Euclidean distance in pixels from ``(row, col)`` to the nearest target pixel; 0 on the target."""
        best = math.inf
        start = 0
        for index, end in enumerate(self.ends):
            pixel = start
            while index % 2 == 1 and pixel < end:
                column, top = divmod(pixel, self.height)
                segment_end = min(end, (column + 1) * self.height)
                bottom = segment_end - column * self.height - 1
                nearest_row = min(max(row, top), bottom)
                best = min(best, math.hypot(row - nearest_row, col - column))
                pixel = segment_end
            start = end
        return best
