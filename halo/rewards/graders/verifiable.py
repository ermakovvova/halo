"""The RLVR graders (strict ``\\boxed{}`` accuracy, a regex format check and points scored against a target mask),
their reward terms, and the reward sources the RLVR arm admits."""

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from halo.config_validation import require_bool, require_finite, require_int
from halo.rewards.graders.matching import extract_last_boxed
from halo.rewards.graders.regions import MaskRegion
from halo.rewards.terms import JudgeTerm, RewardModelTerm, RewardTerm, WhiteCircleTerm, sources_of

_DEFAULT_FORMAT_PATTERN = r"<think>.*?</think>\s*<answer>.*?</answer>"
_NUMBER = r"-?(?:\d+(?:\.\d*)?|\.\d+)"
_PAIR = rf"\s*({_NUMBER})\s*,\s*({_NUMBER})\s*"
# A bracketed pair, ``(x, y)`` or ``[x, y]``; a four-number box and mismatched brackets do not match.
_POINT = re.compile(rf"\({_PAIR}\)|\[{_PAIR}\]")


@dataclass(frozen=True, kw_only=True)
class AccuracyTerm(RewardTerm):
    """The completion's last ``\\boxed{}`` equals the row's answer (1) or not (0)."""

    source: ClassVar[str] = "accuracy"

    name: str = "accuracy"

    @property
    def reads_answer(self) -> bool:
        return True


@dataclass(frozen=True, kw_only=True)
class FormatTerm(RewardTerm):
    """The completion matches ``pattern`` (1) or not (0); the pattern spans lines."""

    source: ClassVar[str] = "format"

    name: str = "format"
    pattern: str = _DEFAULT_FORMAT_PATTERN

    def __post_init__(self) -> None:
        super().__post_init__()
        try:
            compiled = re.compile(self.pattern, re.DOTALL)
        except re.error as e:
            raise ValueError(f"format term {self.name!r}: invalid pattern {self.pattern!r}: {e}") from e
        # Not a field: a config cannot set it, and the term compares by its pattern.
        object.__setattr__(self, "compiled", compiled)


@dataclass(frozen=True, kw_only=True)
class PointingTerm(RewardTerm):
    """The share of the completion's points on the row's target mask (``answer``, a COCO uncompressed RLE).
    Points are ``(x, y)``, both axes normalized to ``[0, coordinate_scale]``; none, or more than ``max_points``,
    scores 0. A positive ``distance_scale`` credits a miss ``1 - d / distance_scale``, ``d`` its distance to the target
    over the diagonal. ``thinking`` marks a template that opens ``<think>`` in the prompt, so a completion without
    ``</think>`` was cut inside its reasoning. ``answer_tag`` reads only the last ``<tag>...</tag>``, so coordinates
    the model reasons over in plain text never score; a completion without it has no points."""

    source: ClassVar[str] = "pointing"

    name: str = "pointing"
    coordinate_scale: float = 1000.0
    max_points: int = 8
    distance_scale: float = 0.0
    thinking: bool = False
    answer_tag: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        require_finite(self.owner, gt=0, coordinate_scale=self.coordinate_scale)
        require_int(self.owner, ge=1, max_points=self.max_points)
        require_finite(self.owner, ge=0, distance_scale=self.distance_scale)
        require_bool(self.owner, thinking=self.thinking)
        if self.answer_tag is not None and not (
            isinstance(self.answer_tag, str) and re.fullmatch(r"[A-Za-z_][\w-]*", self.answer_tag)
        ):
            raise ValueError(f"{self.owner}: answer_tag must be a tag name such as 'answer', got {self.answer_tag!r}")

    @property
    def reads_answer(self) -> bool:
        return True


def completion_text(completion: Any) -> str:
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return completion


def accuracy_reward(completions: Sequence[Any], answer: Sequence[Any], **kwargs: Any) -> list[float]:
    """1.0 where the completion's last ``\\boxed{}`` equals the ground truth, else 0.0.

    Strict on purpose, unlike :func:`halo.rewards.graders.matching.is_correct_answer`: it strips a GSM8K ``####``
    rationale prefix and ``,``/``$`` from both sides and requires string equality. Swapping in that chain would
    silently re-grade every shipped RLVR recipe (``0.5`` vs ``.5`` and ``7 \\boxed{42}`` vs ``42`` flip verdicts).
    """
    # strict: a short answer column would otherwise score a different set of rows than was generated.
    rewards = []
    for completion, gt in zip(completions, answer, strict=True):
        extracted = (extract_last_boxed(completion_text(completion)) or "").strip()
        # GSM8K stores the rationale plus "#### <final>"; keep only the final answer.
        gt_normalized = str(gt)
        if "####" in gt_normalized:
            gt_normalized = gt_normalized.rsplit("####", 1)[-1]
        gt_normalized = gt_normalized.strip().replace(",", "").replace("$", "")
        extracted = extracted.replace(",", "").replace("$", "")
        # An empty extraction is never correct, even against a blank ground truth: a missing answer
        # column would otherwise pay full reward for every box-less completion.
        rewards.append(1.0 if extracted and extracted == gt_normalized else 0.0)
    return rewards


def _format_grader(term: FormatTerm):
    def grader(completions: Sequence[Any], **kwargs: Any) -> list[float]:
        return [1.0 if term.compiled.search(completion_text(completion)) else 0.0 for completion in completions]

    return grader


def extract_points(text: str, *, thinking: bool = False, answer_tag: str | None = None) -> list[tuple[float, float]]:
    """Every bracketed ``(x, y)`` pair after the last ``</think>``, so points the model only considered never score; a
    completion cut inside its reasoning (a ``<think>`` never closed, or no ``</think>`` under ``thinking``) has none.
    With ``answer_tag``, only the pairs inside the last ``<answer_tag>...</answer_tag>`` count."""
    _, closed, answer = text.rpartition("</think>")
    if "<think>" in answer or (thinking and not closed):
        return []
    if answer_tag is not None:
        tagged = re.findall(rf"<{answer_tag}>(.*?)</{answer_tag}>", answer, re.DOTALL)
        if not tagged:
            return []
        answer = tagged[-1]
    pairs = _POINT.findall(answer)
    return [(float(px or bx), float(py or by)) for px, py, bx, by in pairs]


def _point_score(term: PointingTerm, region: MaskRegion, x: float, y: float) -> float:
    """A point off the image misses outright, near-miss credit included."""
    if not (0 <= x <= term.coordinate_scale and 0 <= y <= term.coordinate_scale):
        return 0.0
    col = min(int(x / term.coordinate_scale * region.width), region.width - 1)
    row = min(int(y / term.coordinate_scale * region.height), region.height - 1)
    if region.contains(row, col):
        return 1.0
    if not term.distance_scale:
        return 0.0
    # Pixel centers sit at index + 0.5, so the point moves back half a pixel onto the index grid.
    row_f = y / term.coordinate_scale * region.height - 0.5
    col_f = x / term.coordinate_scale * region.width - 0.5
    gap = region.distance(row_f, col_f) / math.hypot(region.height, region.width)
    return max(0.0, 1.0 - gap / term.distance_scale)


def _pointing_grader(term: PointingTerm):
    def grader(completions: Sequence[Any], answer: Sequence[Any], **kwargs: Any) -> list[float]:
        rewards = []
        # A group's completions repeat one target, parsed once.
        regions: dict[str, MaskRegion] = {}
        for completion, target in zip(completions, answer, strict=True):
            key = target if isinstance(target, str) else json.dumps(target, sort_keys=True, default=str)
            if key not in regions:
                regions[key] = MaskRegion.from_coco_rle(target)
            region = regions[key]
            points = extract_points(completion_text(completion), thinking=term.thinking, answer_tag=term.answer_tag)
            if not points or len(points) > term.max_points:
                rewards.append(0.0)
                continue
            rewards.append(sum(_point_score(term, region, x, y) for x, y in points) / len(points))
        return rewards

    return grader


RLVR_GRADERS = {AccuracyTerm: lambda term: accuracy_reward, FormatTerm: _format_grader, PointingTerm: _pointing_grader}
RLVR_REWARD_SOURCES = sources_of(AccuracyTerm, FormatTerm, PointingTerm, JudgeTerm, RewardModelTerm, WhiteCircleTerm)
