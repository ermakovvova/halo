#!/usr/bin/env python
"""The ``pointing`` RLVR term: points parsed from a completion, scored against a COCO-RLE target mask. This score is the
RL signal of a pointing run, so a wrong pixel lookup or a lenient parse trains the policy on noise with no error."""

import json

import pytest

from halo.entrypoints.offline_reward_scoring import build_reward_functions
from halo.rewards.graders.regions import MaskRegion, encode_coco_rle
from halo.rewards.graders.verifiable import RLVR_GRADERS, RLVR_REWARD_SOURCES, PointingTerm, extract_points
from halo.rewards.terms import parse_reward_terms
from halo.rewards.trl_reward_functions import build_trl_reward_functions

# 4 rows x 5 cols; the target is the top-right 2x2 block (rows 0-1, cols 3-4).
TARGET = encode_coco_rle([[0, 0, 0, 1, 1], [0, 0, 0, 1, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])


def _grade(term: PointingTerm, completions: list[str], target=TARGET) -> list[float]:
    return RLVR_GRADERS[PointingTerm](term)(completions=completions, answer=[target] * len(completions))


def test_encoding_matches_cocos_counts_and_round_trips():
    """pycocotools' counts for this mask; a row-major or ones-first encoding would differ."""
    assert TARGET == {"size": [4, 5], "counts": [12, 2, 2, 2, 2]}
    assert encode_coco_rle([[1, 0], [0, 0]]) == {"size": [2, 2], "counts": [0, 1, 3]}
    region = MaskRegion.from_coco_rle(encode_coco_rle([[1, 0, 1], [0, 1, 1]]))
    assert [[region.contains(r, c) for c in range(3)] for r in range(2)] == [[True, False, True], [False, True, True]]


@pytest.mark.parametrize("rows", [[], [[]], [[1, 0], [1]]])
def test_encoding_refuses_an_empty_or_ragged_mask(rows):
    with pytest.raises(ValueError, match="equal-length rows"):
        encode_coco_rle(rows)


def test_region_lookup_is_column_major_like_coco():
    """A row-major reading of the same counts puts the target in another place, so both orientations are pinned."""
    region = MaskRegion.from_coco_rle(TARGET)
    inside = {(row, col) for row in range(4) for col in range(5) if region.contains(row, col)}
    assert inside == {(0, 3), (0, 4), (1, 3), (1, 4)}
    assert not region.contains(-1, 3) and not region.contains(0, 5)


def test_a_run_crossing_columns_is_split_at_the_column_edge():
    """One run covers rows 2-3 of col 0 and rows 0-1 of col 1; carried across the edge at its start row, it would put
    col 1's part on rows 2-3 and measure (0, 1) a pixel off the target."""
    region = MaskRegion.from_coco_rle(encode_coco_rle([[0, 1], [0, 1], [1, 0], [1, 0]]))
    assert region.ends == (2, 6, 8)
    assert region.distance(0, 1) == 0 and region.distance(3, 0) == 0
    assert region.distance(3, 1) == 1.0 and region.distance(0, 0) == 1.0


def test_points_on_target_score_one_and_off_target_zero():
    term = PointingTerm()
    assert _grade(term, ["(700, 100)", "[900, 400]", "(100, 900)", "(700, 600)"]) == [1.0, 1.0, 0.0, 0.0]


def test_score_is_the_share_of_points_on_target():
    assert _grade(PointingTerm(), ["(700, 100) (100, 900) [900, 400] (100, 100)"]) == [0.5]


def test_no_point_or_too_many_points_score_zero():
    """Spraying points over the image would otherwise earn the target's share of the area."""
    term = PointingTerm(max_points=2)
    assert _grade(term, ["the cup goes on the right", "(700, 100) (900, 100) (800, 300)"]) == [0.0, 0.0]


def test_points_inside_the_reasoning_do_not_score():
    assert _grade(PointingTerm(), ["<think>maybe (100, 900)</think> (700, 100)"]) == [1.0]
    assert _grade(PointingTerm(), ["<think>maybe (700, 100)</think> (100, 900)"]) == [0.0]


def test_a_completion_cut_inside_its_reasoning_scores_zero():
    """A completion truncated at the length cap before ``</think>`` would otherwise score the points it hedged over."""
    assert _grade(PointingTerm(), ["<think>maybe (700, 100) or (900, 100)"]) == [0.0]


def test_thinking_scores_zero_without_a_closing_tag():
    """A template that opens ``<think>`` in the prompt leaves a cut completion with no tag at all."""
    term = PointingTerm(thinking=True)
    assert _grade(term, ["maybe (700, 100) or (900, 100)", "hm</think> (700, 100)"]) == [0.0, 1.0]
    assert _grade(PointingTerm(), ["(700, 100)"]) == [1.0]


def test_answer_tag_reads_only_the_last_tagged_answer():
    """The plain-text reasoning names corners and object positions; only the tagged answer is the model's claim."""
    term = PointingTerm(answer_tag="answer")
    reasoned = "the mug spans (100, 900) to (200, 950). <answer>[(700, 100)]</answer>"
    assert _grade(term, [reasoned, "(700, 100)", "<answer>(100, 900)</answer> then <answer>(700, 100)</answer>"]) == [
        1.0,
        0.0,
        1.0,
    ]
    assert _grade(PointingTerm(), [reasoned]) == [1 / 3]


def test_boxes_and_json_points_parse_as_intended():
    assert extract_points('[{"point_2d": [12, 34.5], "label": "cup"}]') == [(12.0, 34.5)]
    assert extract_points("bbox [1, 2, 3, 4]") == []
    assert extract_points("(1, 2] [3, 4)") == []
    assert extract_points("(1, 2) [3, 4]") == [(1.0, 2.0), (3.0, 4.0)]
    assert extract_points("(.72, .1) (1., 2)") == [(0.72, 0.1), (1.0, 2.0)]


def test_coordinates_outside_the_scale_miss_and_the_far_edge_hits():
    term = PointingTerm()
    assert _grade(term, ["(1000, 0)", "(1001, 100)", "(-1, 100)"]) == [1.0, 0.0, 0.0]


def test_coordinate_scale_reads_normalized_points():
    assert _grade(PointingTerm(coordinate_scale=1.0), ["(0.7, 0.1)", "(0.1, 0.9)"]) == [1.0, 0.0]


def test_distance_scale_credits_a_near_miss_more_than_a_far_one():
    term = PointingTerm(distance_scale=1.0)
    near, far, hit, off_image = _grade(term, ["(500, 100)", "(100, 900)", "(700, 100)", "(1001, 100)"])
    assert hit == 1.0
    assert 0.0 < far < near < 1.0
    assert off_image == 0.0
    assert _grade(PointingTerm(), ["(500, 100)"]) == [0.0]


@pytest.mark.parametrize(
    ("target", "match"),
    [
        ({"size": [4, 5]}, "COCO RLE mapping"),
        ({"size": [4, 5], "counts": "abc"}, "compressed=False"),
        ({"size": [4, 5], "counts": [3, 2]}, "sum to 5"),
        ({"size": [4, 5], "counts": [20]}, "no target pixel"),
        ({"size": [0, 5], "counts": []}, "positive ints"),
        ({"size": [True, 5], "counts": [3, 2]}, "positive ints"),
        ("", "not JSON"),
        ("{'size': [4, 5], 'counts': [20]}", "not JSON"),
    ],
)
def test_a_malformed_target_raises(target, match):
    with pytest.raises(ValueError, match=match):
        _grade(PointingTerm(), ["(700, 100)"], target)


def test_a_json_text_target_is_read_like_a_mapping():
    assert _grade(PointingTerm(), ["(700, 100)"], json.dumps(TARGET)) == [1.0]


def test_the_term_parses_from_config_and_shapes_through_trl():
    (term,) = parse_reward_terms([{"source": "pointing", "weight": 2.0, "exponent": 2.0}], RLVR_REWARD_SOURCES)
    assert isinstance(term, PointingTerm) and term.reads_answer
    functions, weights = build_trl_reward_functions((term,), RLVR_GRADERS, reference_column="answer")
    assert weights == [2.0]
    assert functions[0](prompts=["p"], completions=["(700, 100) (100, 900)"], answer=[TARGET]) == [0.25]


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ({"coordinate_scale": 0}, "coordinate_scale"),
        ({"max_points": 0}, "max_points"),
        ({"distance_scale": -0.1}, "distance_scale"),
        ({"thinking": "yes"}, "thinking"),
        ({"answer_tag": "<answer>"}, "answer_tag"),
        ({"answer_tag": True}, "answer_tag"),
    ],
)
def test_bad_options_raise_at_config_time(spec, match):
    with pytest.raises(ValueError, match=match):
        parse_reward_terms([{"source": "pointing", **spec}], RLVR_REWARD_SOURCES)


def test_offline_scoring_refuses_a_pointing_term_without_an_answer_field(tmp_path):
    config = tmp_path / "rewards.yaml"
    config.write_text("rewards:\n  - source: pointing\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"the pointing reward term.*--answer_field"):
        build_reward_functions(config, with_reference=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
