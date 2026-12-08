#!/usr/bin/env python
"""Pointing datasets: the question rewritten to Qwen-VL's tagged 0-1000 answer, and RoboPoint's answer points turned
into a target mask. A hull built clockwise, or a dilation measured from the wrong place, would mark the wrong pixels as
the target and train the policy toward them with no error."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from halo.rewards.graders.regions import MaskRegion
from halo.rewards.graders.verifiable import RLVR_GRADERS, PointingTerm
from scripts.before_training.pointing_rows import INSTRUCTION, build_pointing_row, task_of
from scripts.before_training.prepare_robopoint_regions import (
    answer_points,
    build_row,
    convex_hull,
    dilated_hull_mask,
)

QUESTION = (
    "<image>\nLocate several spots in the vacant area next to the marked item. Your answer should be formatted as a "
    "list of tuples, i.e. [(x1, y1), (x2, y2), ...]. The coordinates should be between 0 and 1."
)


def test_the_question_keeps_its_task_and_takes_the_tagged_instruction():
    assert task_of(QUESTION) == "Locate several spots in the vacant area next to the marked item."
    row = build_pointing_row("r/1_left", "left", QUESTION, b"img", np.eye(3, dtype=bool))
    (text,) = [part["text"] for part in row["prompt"][0]["content"] if part["type"] == "text"]
    assert text == task_of(QUESTION) + INSTRUCTION
    assert row["prompt"][0]["content"][0] == {"type": "image", "text": None}
    region = MaskRegion.from_coco_rle(json.loads(row["answer"]))
    assert [region.contains(i, i) for i in range(3)] == [True] * 3 and not region.contains(0, 1)


def test_a_question_without_its_format_sentence_raises():
    with pytest.raises(ValueError, match="answer-format sentence"):
        task_of("Point at the cup.")


def test_an_empty_mask_raises_at_preparation():
    with pytest.raises(ValueError, match="no target pixel"):
        build_pointing_row("r/1", "left", QUESTION, b"img", np.zeros((2, 2), dtype=bool))


def test_convex_hull_drops_interior_and_collinear_points():
    square = [(0, 0), (4, 0), (4, 4), (0, 4), (2, 2), (2, 0)]
    assert sorted(convex_hull(square)) == [(0, 0), (0, 4), (4, 0), (4, 4)]
    assert convex_hull([(1, 1), (1, 1)]) == [(1, 1)]


def test_the_mask_fills_the_hull_and_its_dilation_only():
    """A triangle over a 10 x 10 image: its interior and a one-pixel band are the target, the far corner is not."""
    mask = dilated_hull_mask([(1, 1), (8, 1), (1, 8)], 10, 10, radius=1.0)
    assert mask[2, 2]  # inside the hull (row, col)
    assert mask[0, 4]  # half a pixel above the top edge: inside the dilation
    assert not mask[8, 8] and not mask[9, 9]  # beyond the hypotenuse by more than the radius
    undilated = dilated_hull_mask([(1, 1), (8, 1), (1, 8)], 10, 10, radius=0.0)
    assert undilated[2, 2] and undilated[3, 4] and not undilated[0, 4]  # no band: only the interior


def test_collinear_points_dilate_into_a_band():
    """RoboPoint's strips are often near-collinear; with no interior the band around the segment is the target."""
    mask = dilated_hull_mask([(1, 5), (5, 5), (8, 5)], 10, 10, radius=1.0)
    assert mask[5, 4] and mask[4, 4] and not mask[2, 4]


def test_answer_points_read_robopoints_tuples():
    assert answer_points("[(0.461, 0.527), (0.498, 0.521)]") == [(0.461, 0.527), (0.498, 0.521)]


def test_the_sft_answer_scores_full_on_its_own_row():
    """The reference answer, cut to two points and put on 0-1000, lands inside the target the same points built."""
    png = io.BytesIO()
    Image.new("RGB", (200, 100)).save(png, format="PNG")
    answer = "[(0.20, 0.30), (0.60, 0.30), (0.40, 0.70), (0.25, 0.65)]"
    item = {"id": "region_ref/7_left", "conversations": [{"value": QUESTION}, {"value": answer}]}
    row, sft = build_row(item, png.getvalue(), radius=0.03, reference_points=2)
    assert sft["prompt"][0] == row["prompt"][0] and sft["answer"] == row["answer"]
    (reply,) = [part["text"] for part in sft["prompt"][1]["content"]]
    assert sft["prompt"][1]["role"] == "assistant" and reply == "<answer>[(200, 300), (600, 300)]</answer>"
    grade = RLVR_GRADERS[PointingTerm](PointingTerm(answer_tag="answer"))
    assert grade(completions=[reply], answer=[row["answer"]]) == [1.0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
