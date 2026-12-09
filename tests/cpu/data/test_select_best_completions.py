#!/usr/bin/env python
"""Best-completion SFT rows: the highest-reward completion answers its prompt, a prompt below the bar is left out, and
image bytes reach the SFT file unchanged. Picking the wrong completion would train on a worse answer with no error."""

import io
import sys

import pytest
from datasets import Dataset, Features, Image, List, Value
from PIL import Image as PILImage

from scripts.before_training import select_best_completions
from scripts.before_training.select_best_completions import build_best_completion_row

PROMPT = [{"role": "user", "content": [{"type": "image", "text": None}, {"type": "text", "text": "point"}]}]


def _completion(text: str, reasoning: str | None = None) -> list[dict]:
    return [{"role": "assistant", "content": text, "reasoning_content": reasoning}]


def test_the_best_completion_answers_the_prompt_in_its_content_shape():
    row = {
        "id": "a",
        "prompt": PROMPT,
        "completions": [_completion(t) for t in "xyzw"],
        "rewards": [0.2, 0.9, 0.9, 0.5],
    }
    kept = build_best_completion_row(row, min_reward=0.9)
    assert kept == {"id": "a", "prompt": [*PROMPT, {"role": "assistant", "content": [{"type": "text", "text": "y"}]}]}


def test_a_prompt_whose_best_completion_is_below_the_bar_is_left_out():
    row = {"prompt": PROMPT, "completions": [_completion("x"), _completion("y")], "rewards": [0.5, 0.99]}
    assert build_best_completion_row(row, min_reward=1.0) is None


def test_a_text_prompt_keeps_string_content():
    prompt = [{"role": "user", "content": "q"}]
    row = {"prompt": prompt, "completions": [_completion("a")], "rewards": [1.0]}
    assert build_best_completion_row(row, min_reward=1.0)["prompt"] == [*prompt, {"role": "assistant", "content": "a"}]


def test_a_kept_completion_with_reasoning_raises():
    row = {"prompt": PROMPT, "completions": [_completion("a", reasoning="think")], "rewards": [1.0]}
    with pytest.raises(ValueError, match=r"\['reasoning_content'\]"):
        build_best_completion_row(row, min_reward=0.0)


def test_a_parts_reply_on_a_string_prompt_raises():
    row = {
        "prompt": [{"role": "user", "content": "q"}],
        "completions": [[{"role": "assistant", "content": [{"type": "text", "text": "a"}]}]],
        "rewards": [1.0],
    }
    with pytest.raises(ValueError, match="one shape"):
        build_best_completion_row(row, min_reward=1.0)


@pytest.mark.parametrize("rewards", [[float("nan"), 1.0], [None, 1.0], []], ids=["nan", "none", "empty"])
def test_a_group_without_finite_rewards_raises(rewards):
    row = {"prompt": PROMPT, "completions": [_completion("a") for _ in rewards], "rewards": rewards}
    with pytest.raises(ValueError, match="no finite score"):
        build_best_completion_row(row, min_reward=1.0)


def test_the_script_writes_the_kept_rows_with_their_image_bytes(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    PILImage.new("RGB", (4, 3), (10, 20, 30)).save(buffer, format="PNG")
    image = buffer.getvalue()
    part = {"type": Value("string"), "text": Value("string")}
    turn = {"role": Value("string"), "content": Value("string"), "reasoning_content": Value("string")}
    features = Features(
        {
            "prompt": List({"role": Value("string"), "content": List(part)}),
            "images": List(Image()),
            "completions": List(List(turn)),
            "rewards": List(Value("float64")),
        }
    )
    rows = [
        {
            "prompt": PROMPT,
            "images": [{"bytes": image, "path": None}],
            "completions": [_completion("hit")],
            "rewards": [1.0],
        },
        {
            "prompt": PROMPT,
            "images": [{"bytes": image, "path": None}],
            "completions": [_completion("miss")],
            "rewards": [0.0],
        },
    ]
    source, output = tmp_path / "groups.parquet", tmp_path / "sft.parquet"
    Dataset.from_list(rows, features=features).to_parquet(source)
    argv = ["select_best_completions.py", "--input", str(source), "--output", str(output), "--min_reward", "1.0"]
    monkeypatch.setattr(sys, "argv", argv)
    select_best_completions.main()
    written = Dataset.from_parquet(str(output))
    assert written.features["images"] == List(Image())
    written = written.cast_column("images", List(Image(decode=False)))
    assert written.column_names == ["prompt", "images"]
    assert [row["prompt"][-1]["content"] for row in written] == [[{"type": "text", "text": "hit"}]]
    assert written[0]["images"][0]["bytes"] == image


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
