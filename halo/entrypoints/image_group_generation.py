"""Completion groups for image prompts from an OpenAI-compatible server, priced by a config's reward terms: an
evaluation at one greedy completion per row, offline-GRPO rows at several sampled ones."""

import asyncio
import base64
import io
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from datasets import Dataset, Image, List, load_dataset
from openai import OpenAIError
from PIL import Image as PILImage
from tqdm.asyncio import tqdm_asyncio

from halo.data.sources.paths import data_file_builder
from halo.entrypoints.offline_reward_scoring import (
    ROWS_PER_BATCH,
    attach_rewards,
    build_reward_functions,
    price_completions,
    verified_scorers,
)
from halo.inference.openai_client import EmptyChoicesError, build_openai_client, chat_completion
from halo.inference.response import ENGINE_CUT_FINISH_REASONS, get_reasoning_text

logger = logging.getLogger(__name__)

# The column offline GRPO reads a row's images from, whatever column the input held them in.
OUTPUT_IMAGES_FIELD = "images"


def load_image_rows(path: str, images_field: str) -> Dataset:
    """A local data file whose ``images_field`` holds each row's images in the order of its prompt's image parts, read
    undecoded so a JPEG reaches the server as the file encoded it. An empty file raises."""
    builder = data_file_builder(path)
    if builder is None:
        raise ValueError(f"{path} is not a local data file (.jsonl, .json, .parquet, .arrow or .csv)")
    rows = load_dataset(builder, data_files=path, split="train")
    if images_field not in rows.column_names:
        raise ValueError(f"{path} has no {images_field!r} column; pass --images_field naming the image column")
    if not len(rows):
        raise ValueError(f"{path} has no rows")
    return rows.cast_column(images_field, List(Image(decode=False)))


def read_image_bytes(image: Mapping[str, Any], root: Path) -> bytes:
    """An image's own bytes, or its file's, a relative path read against the dataset's directory ``root``."""
    if image.get("bytes") is not None:
        return image["bytes"]
    return (root / image["path"]).read_bytes()


def _data_uri(data: bytes) -> str:
    with PILImage.open(io.BytesIO(data)) as opened:
        mime = PILImage.MIME[opened.format]
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def build_chat_messages(prompt: Sequence[Mapping[str, Any]], images: Sequence[bytes]) -> list[dict]:
    """The prompt with each ``{"type": "image"}`` part filled, in order, by the row's next image as the ``image_url``
    data URI a chat server takes. A count of image parts unequal to the row's images raises."""
    queue = list(images)
    messages = []
    for message in prompt:
        content = message["content"]
        if isinstance(content, str):
            messages.append({"role": message["role"], "content": content})
            continue
        parts = []
        for part in content:
            if part["type"] == "image":
                if not queue:
                    raise ValueError("a prompt has more image parts than its row has images")
                parts.append({"type": "image_url", "image_url": {"url": _data_uri(queue.pop(0))}})
            else:
                parts.append({"type": "text", "text": part["text"]})
        messages.append({"role": message["role"], "content": parts})
    if queue:
        raise ValueError(f"a row has {len(queue)} image(s) its prompt has no image part for")
    return messages


async def _generate_group(
    client, row: Mapping[str, Any], root: Path, args, semaphore: asyncio.Semaphore
) -> tuple[dict[str, Any] | None, int, str | None]:
    """The row with its finished completions and its images as bytes, the count cut at ``max_tokens`` (dropped, since a
    cut completion would train as one that ended there) and a failed request's error. The row is ``None`` when none
    finished. Only a request error is caught: a malformed row raises."""
    extra_body = {"chat_template_kwargs": args.chat_template_kwargs} if args.chat_template_kwargs else None
    async with semaphore:
        # Read inside the semaphore, so only the rows in flight hold their images and data URIs.
        images = [read_image_bytes(image, root) for image in row[args.images_field]]
        messages = build_chat_messages(row["prompt"], images)
        try:
            reply = await chat_completion(
                client,
                model=args.model,
                messages=messages,
                n=args.num_generations,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                extra_body=extra_body,
            )
        except (OpenAIError, EmptyChoicesError) as error:
            return None, 0, f"{type(error).__name__}: {error}"
    finished = [choice for choice in reply.choices if choice.finish_reason not in ENGINE_CUT_FINISH_REASONS]
    # A reasoning parser returns the chain of thought beside the content; the chat template renders it back.
    completions = [
        [
            {
                "role": "assistant",
                "content": choice.message.content or "",
                "reasoning_content": get_reasoning_text(choice.message),
            }
        ]
        for choice in finished
    ]
    cut = len(reply.choices) - len(finished)
    if not completions:
        return None, cut, None
    group = {key: value for key, value in row.items() if key != args.images_field}
    group[OUTPUT_IMAGES_FIELD] = [{"bytes": data, "path": None} for data in images]
    return {**group, "completions": completions}, cut, None


def _write(scored: list[dict[str, Any]], output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(scored).cast_column(OUTPUT_IMAGES_FIELD, List(Image())).to_parquet(output_path)


async def run_image_group_generation(args) -> None:
    """Writes ``args.output_path`` (parquet): each row with its ``completions``, their ``rewards`` and its images in
    ``images``, generated and priced ``ROWS_PER_BATCH`` rows at a time; a run that fails writes the batches it priced.
    Logs the score, the reward summed over every requested completion with a missing one as 0, the mean reward over
    the written completions, and each term's mean over every priced one. A failed request's row is left out and
    counted; none left raises."""
    rows = load_image_rows(args.dataset, args.images_field)
    if args.answer_field not in rows.column_names:
        raise ValueError(f"{args.dataset} has no {args.answer_field!r} column; pass --answer_field naming it")
    if args.images_field != OUTPUT_IMAGES_FIELD and OUTPUT_IMAGES_FIELD in rows.column_names:
        raise ValueError(
            f"{args.dataset} has both {args.images_field!r} and {OUTPUT_IMAGES_FIELD!r}; the output writes the "
            f"images under {OUTPUT_IMAGES_FIELD!r}, so drop or rename that column"
        )
    if args.limit:
        rows = rows.select(range(min(args.limit, len(rows))))
    root = Path(args.dataset).parent
    functions, weights = build_reward_functions(args.rewards_config, with_reference=True)
    client = build_openai_client(base_url=args.base_url, api_key_override=args.api_key)
    semaphore = asyncio.Semaphore(args.max_workers)
    scored: list[dict[str, Any]] = []
    priced: list[tuple[float | None, ...]] = []
    cut = dropped = 0
    failures: list[str] = []
    try:
        async with verified_scorers(functions):
            for start in range(0, len(rows), ROWS_PER_BATCH):
                batch = rows.select(range(start, min(start + ROWS_PER_BATCH, len(rows))))
                results = await tqdm_asyncio.gather(
                    *(_generate_group(client, row, root, args, semaphore) for row in batch),
                    desc=f"rows {start}-{start + len(batch)}",
                )
                groups = [group for group, _, _ in results if group is not None]
                cut += sum(count for _, count, _ in results)
                failures += [error for _, _, error in results if error is not None]
                batch_priced = await price_completions(groups, functions, answer_field=args.answer_field)
                batch_scored, batch_dropped = attach_rewards(groups, batch_priced, weights)
                priced += batch_priced
                scored += batch_scored
                dropped += batch_dropped
    finally:
        if scored:
            _write(scored, args.output_path)
    for error in failures[:3]:
        logger.warning(f"a row's request failed: {error}")
    if not scored:
        raise RuntimeError(
            f"no completion of {args.dataset} was written: {len(failures)} request(s) failed, {cut} completion(s) "
            f"cut at --max_tokens, {dropped} unscored"
        )
    rewards = [reward for row in scored for reward in row["rewards"]]
    # The evaluation's score: a cut, failed or unscored completion counts 0, so leaving it out cannot raise the score.
    requested = len(rows) * args.num_generations
    # Every term's own mean, a zero-weight term's included: it reports beside the reward without moving it.
    term_means = ", ".join(
        f"{function.__name__} {fmean(v[index] for v in priced if v[index] is not None):.4f}"
        for index, function in enumerate(functions)
    )
    logger.info(
        f"score {sum(rewards) / requested:.4f} over {requested} requested completion(s); "
        f"{len(scored)} of {len(rows)} rows, {len(rewards)} completions: mean reward {fmean(rewards):.4f} "
        f"({term_means}), rows with a positive reward {fmean(max(row['rewards']) > 0 for row in scored):.4f}; "
        f"left out: {cut} completion(s) cut at --max_tokens, {len(failures)} failed row(s), {dropped} unscored "
        f"completion(s); wrote {args.output_path}"
    )
