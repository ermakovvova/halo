#!/usr/bin/env python
"""Image prompts sent to a chat server and the groups written back. A part filled out of order asks about a picture the
model never saw, a cut completion would train as one that ended there, and images under another column or behind a path
would reach offline GRPO without pixels."""

import asyncio
import base64
import io
import json
from types import SimpleNamespace

import httpx
import pytest
from datasets import Dataset, Image, List
from openai import APIConnectionError
from PIL import Image as PILImage

from halo.entrypoints import image_group_generation
from halo.entrypoints.image_group_generation import build_chat_messages, run_image_group_generation
from halo.rewards.graders.regions import encode_coco_rle

# 2 x 2 mask, target at the top-right pixel: (750, 250) on 0-1000 lands on it.
TARGET = json.dumps(encode_coco_rle([[0, 1], [0, 0]]))
CONFIG = "rewards:\n  - {source: pointing, answer_tag: answer}\n  - {source: pointing, name: untagged, weight: 0.0}\n"


def _image_bytes(color: str, fmt: str) -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (4, 3), color).save(buffer, format=fmt)
    return buffer.getvalue()


def _prompt(*parts: str) -> list[dict]:
    content = [
        {"type": "image", "text": None} if part == "<image>" else {"type": "text", "text": part} for part in parts
    ]
    return [{"role": "user", "content": content}]


def _choice(text: str, finish_reason: str = "stop", reasoning: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(message=SimpleNamespace(content=text, reasoning=reasoning), finish_reason=finish_reason)


def _args(tmp_path, dataset, **overrides) -> SimpleNamespace:
    config = tmp_path / "rewards.yaml"
    config.write_text(CONFIG)
    fields = {
        "dataset": str(dataset),
        "images_field": "images",
        "answer_field": "answer",
        "rewards_config": str(config),
        "output_path": str(tmp_path / "out.parquet"),
        "limit": 0,
        "base_url": "http://server/v1",
        "api_key": "k",
        "model": "m",
        "num_generations": 3,
        "temperature": 1.0,
        "max_tokens": 64,
        "max_workers": 4,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    return SimpleNamespace(**{**fields, **overrides})


def test_image_parts_become_data_uris_in_order_with_their_own_mime():
    red, blue = _image_bytes("red", "PNG"), _image_bytes("blue", "JPEG")
    prompt = [{"role": "system", "content": "be brief"}, *_prompt("<image>", "left", "<image>", "right")]
    messages = build_chat_messages(prompt, [red, blue])
    assert messages[0] == {"role": "system", "content": "be brief"}
    first, text, second, _ = messages[1]["content"]
    assert text == {"type": "text", "text": "left"}
    assert first["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(red).decode()
    assert second["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(blue).decode()


@pytest.mark.parametrize(
    ("parts", "images", "match"), [(("<image>", "<image>"), 1, "more image parts"), (("q",), 1, "no image part")]
)
def test_an_image_count_unequal_to_the_image_parts_raises(parts, images, match):
    with pytest.raises(ValueError, match=match):
        build_chat_messages(_prompt(*parts), [_image_bytes("red", "PNG")] * images)


def test_a_run_writes_offline_grpo_rows_and_scores_what_it_left_out_as_zero(tmp_path, monkeypatch, caplog):
    """Row 0 gets a tagged hit, an untagged hit and a completion cut at the cap; row 1's request fails. The cut one is
    not written, the failed row is counted, and the score counts both as 0 over the six requested completions."""
    (tmp_path / "frames").mkdir()
    (tmp_path / "frames" / "a.png").write_bytes(_image_bytes("red", "PNG"))
    rows = [
        {"prompt": _prompt("<image>", "point"), "frames": ["frames/a.png"], "answer": TARGET},
        {"prompt": _prompt("<image>", "fail"), "frames": ["frames/a.png"], "answer": TARGET},
    ]
    dataset = tmp_path / "rows.jsonl"
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    seen = []

    async def fake_completion(client, **request):
        seen.append(request)
        if request["messages"][0]["content"][1]["text"] == "fail":
            raise APIConnectionError(request=httpx.Request("POST", "http://server/v1/chat/completions"))
        choices = [
            _choice("<answer>(750, 250)</answer>", reasoning="the top right is free"),
            _choice("(750, 250)"),
            _choice("<answer>(750, 2", finish_reason="length"),
        ]
        return SimpleNamespace(choices=choices)

    monkeypatch.setattr(image_group_generation, "chat_completion", fake_completion)
    args = _args(tmp_path, dataset, images_field="frames")
    with caplog.at_level("INFO"):
        asyncio.run(run_image_group_generation(args))

    assert seen[0]["n"] == 3 and seen[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    (written,) = Dataset.from_parquet(args.output_path).to_list()
    assert "frames" not in written
    assert written["images"][0]["bytes"] == (tmp_path / "frames" / "a.png").read_bytes()
    assert written["rewards"] == [1.0, 0.0]
    assert [c[0]["content"] for c in written["completions"]] == ["<answer>(750, 250)</answer>", "(750, 250)"]
    assert written["completions"][0][0]["reasoning_content"] == "the top right is free"
    assert "score 0.1667 over 6 requested" in caplog.text
    assert "pointing 0.5000, untagged 1.0000" in caplog.text
    assert "1 completion(s) cut at --max_tokens, 1 failed row(s)" in caplog.text


def test_a_malformed_row_raises_instead_of_counting_as_a_failed_request(tmp_path, monkeypatch):
    """A row with more images than image parts is broken data; scoring it 0 would lower the evaluation silently."""
    row = {
        "prompt": _prompt("point"),
        "images": [{"bytes": _image_bytes("red", "PNG"), "path": None}],
        "answer": TARGET,
    }
    dataset = tmp_path / "rows.parquet"
    Dataset.from_list([row]).cast_column("images", List(Image())).to_parquet(dataset)

    async def fake_completion(client, **request):
        raise AssertionError("a malformed row must not reach the server")

    monkeypatch.setattr(image_group_generation, "chat_completion", fake_completion)
    with pytest.raises(ValueError, match="no image part"):
        asyncio.run(run_image_group_generation(_args(tmp_path, dataset)))


@pytest.mark.parametrize(
    ("columns", "overrides", "match"),
    [({"frames", "images"}, {"images_field": "frames"}, "both 'frames' and 'images'"), ({"images"}, {}, "'answer'")],
)
def test_columns_the_run_cannot_honor_raise_before_any_request(tmp_path, columns, overrides, match):
    image = [{"bytes": _image_bytes("red", "PNG"), "path": None}]
    row = {"prompt": _prompt("<image>", "point"), **dict.fromkeys(columns, image)}
    if "answer" not in match:
        row["answer"] = TARGET
    dataset = tmp_path / "rows.parquet"
    Dataset.from_list([row]).to_parquet(dataset)
    with pytest.raises(ValueError, match=match):
        asyncio.run(run_image_group_generation(_args(tmp_path, dataset, **overrides)))


def test_written_rows_load_back_as_image_columns(tmp_path, monkeypatch):
    """The parquet holds an ``Image`` column, so offline GRPO's image path reads it without a cast."""
    row = {
        "prompt": _prompt("<image>", "point"),
        "images": [{"bytes": _image_bytes("red", "JPEG"), "path": None}],
        "answer": TARGET,
    }
    dataset = tmp_path / "rows.parquet"
    Dataset.from_list([row]).cast_column("images", List(Image())).to_parquet(dataset)

    async def fake_completion(client, **request):
        return SimpleNamespace(choices=[_choice("<answer>(750, 250)</answer>")])

    monkeypatch.setattr(image_group_generation, "chat_completion", fake_completion)
    args = _args(tmp_path, dataset, num_generations=1)
    asyncio.run(run_image_group_generation(args))
    written = Dataset.from_parquet(args.output_path)
    assert written.features["images"] == List(Image())
    assert written[0]["images"][0].size == (4, 3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
