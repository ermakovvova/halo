#!/usr/bin/env python
"""fla's gated chunk backward at Qwen3.5's GatedDeltaNet shapes against an fp32 recurrence. Where fla refuses its
Triton kernel and Halo has not verified it (SM90, fla #640), the op trains through the torch backward. Elsewhere the
torch backward, forced, matches fla's kernel and the recurrence; under verified releases on SM90 fla's kernel matches
both at every autotune config, run to run, at every head count Halo verified, padded batches included.
"""

import contextlib
import os
import sys

import torch
import torch.nn.functional as F
import triton
from fla.ops.common import chunk_o
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule

from halo.kernels import gated_delta_backward
from halo.kernels.fla_launch import apply_fla_launch_options
from halo.kernels.gated_delta_backward import (
    SM90_VERIFIED_DELTA_RULE_HEADS,
    TorchGatedBackwardBackend,
    VerifiedTritonGatedBackwardBackend,
    chunk_bwd_dqkwg_torch,
    is_gated_backward_refused,
    uses_torch_gated_backward,
)
from tests.common.fla_gated_backward import calls_to, pinned_dqkwg_configs
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, max_abs_rel_err, worst_relative_l2
from tests.common.rank_log import log

SEED = 1234
# Qwen3.5-9B's GatedDeltaNet: 16 query/key heads for 32 value heads, head dim 128.
HEADS, VALUE_HEADS, HEAD_DIM = 16, 32, 128
# One packed row of four documents, the layout the padding-free collators emit.
CU_SEQLENS = (0, 900, 2047, 3583, 4096)
OP_INPUTS = ("q", "k", "v", "beta", "g")
GRADS = tuple(f"d{name}" for name in OP_INPUTS)
# fla's restricted Blackwell op scores above 0.9999 against this recurrence (test_fla_blackwell_autotune).
TOL_GRAD_COS = 0.9999
TOL_GRAD_REL = 2e-2
TOL_KERNEL_MAXREL = 2e-2
# One unpacked row of the same tokens, ending in a partial 64-token chunk.
UNPACKED_LENGTH = 4000
# (rows, row length) of padded batches cut from the same tokens, each row ending in a partial chunk.
BATCHES = ((2, 2000), (5, 700))


def _inputs(device, value_heads: int = VALUE_HEADS) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    total = CU_SEQLENS[-1]
    rand = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    a_log = torch.empty(value_heads).uniform_(0.01, 16, generator=gen).log()
    leaves = {
        "q": rand(1, total, HEADS, HEAD_DIM).to(torch.bfloat16),
        "k": rand(1, total, HEADS, HEAD_DIM).to(torch.bfloat16),
        "v": rand(1, total, value_heads, HEAD_DIM).to(torch.bfloat16),
        "beta": rand(1, total, value_heads).sigmoid().to(torch.bfloat16),
        "g": -a_log.exp() * F.softplus(rand(1, total, value_heads) + 1.0),
        "do": rand(1, total, value_heads, HEAD_DIM),
    }
    return {name: tensor.to(device) for name, tensor in leaves.items()}


def _fresh(leaves, dtype=None) -> dict[str, torch.Tensor]:
    return {name: leaves[name].detach().to(dtype or leaves[name].dtype).clone().requires_grad_() for name in OP_INPUTS}


def _run(
    leaves, cu_seqlens: tuple[int, ...] | None = CU_SEQLENS, index_dtype: torch.dtype = torch.int32
) -> dict[str, torch.Tensor]:
    """The op on ``leaves`` as one packed row, or one unpacked row without ``cu_seqlens``. The padding-free collators
    hand a packed row's ``cu_seqlens`` to the layer as int32, which compiles its own kernel."""
    inputs = _fresh(leaves)
    o, _ = chunk_gated_delta_rule(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        g=inputs["g"],
        beta=inputs["beta"],
        cu_seqlens=None
        if cu_seqlens is None
        else torch.tensor(cu_seqlens, device=leaves["q"].device, dtype=index_dtype),
        use_qk_l2norm_in_kernel=True,
    )
    (o.float() * leaves["do"]).sum().backward()
    return {"o": o.detach(), **{f"d{name}": inputs[name].grad for name in OP_INPUTS}}


def _reference(leaves, documents: tuple[int, ...] = CU_SEQLENS) -> dict[str, torch.Tensor]:
    """fla's naive recurrence in fp32, one document at a time from a zero state, query/key heads repeated per group."""
    inputs = _fresh(leaves, torch.float32)
    group = inputs["v"].shape[2] // inputs["q"].shape[2]
    q, k = (F.normalize(inputs[name], dim=-1, eps=1e-6).repeat_interleave(group, dim=2) for name in ("q", "k"))
    outputs = [
        naive_recurrent_gated_delta_rule(
            q[:, s:e], k[:, s:e], inputs["v"][:, s:e], inputs["beta"][:, s:e], inputs["g"][:, s:e]
        )[0]
        for s, e in zip(documents[:-1], documents[1:], strict=True)
    ]
    o = torch.cat(outputs, dim=1)
    (o * leaves["do"]).sum().backward()
    return {"o": o.detach(), **{f"d{name}": inputs[name].grad for name in OP_INPUTS}}


def _check_matches_recurrence(result, reference, label: str) -> None:
    """Gradients within the recurrence's tolerances, in direction and in size."""
    worst = min(cos_sim(result[name], reference[name], label=name) for name in GRADS)
    error, name = worst_relative_l2({n: result[n] for n in GRADS}, {n: reference[n] for n in GRADS})
    log(f"  {label}: worst gradient cosine vs recurrence {worst:.6f}, worst relative L2 {error:.2e} ({name})")
    assert worst > TOL_GRAD_COS, f"{label}: worst gradient cosine {worst:.6f} under {TOL_GRAD_COS}"
    assert error < TOL_GRAD_REL, f"{label}: {name} is {error:.2e} from the recurrence, over {TOL_GRAD_REL:.0e}"


def _check_op_against_recurrence(leaves, reference) -> None:
    """The op's gradients through the torch backward alone."""
    with calls_to(TorchGatedBackwardBackend) as calls:
        result = _run(leaves)
    assert calls, "fla dispatched the gated chunk backward elsewhere: the torch backward never ran"
    _check_matches_recurrence(result, reference, "torch backward")


def _check_unverified_form_takes_torch(leaves, reference) -> None:
    """A packed row with int64 ``cu_seqlens``, a form Halo did not verify fla's kernel on, through the torch backward."""
    with (
        calls_to(VerifiedTritonGatedBackwardBackend) as kernel_calls,
        calls_to(TorchGatedBackwardBackend) as torch_calls,
    ):
        result = _run(leaves, index_dtype=torch.int64)
    assert torch_calls and not kernel_calls, "int64 cu_seqlens did not reach the torch backward"
    _check_matches_recurrence(result, reference, "int64 cu_seqlens through the torch backward")


@contextlib.contextmanager
def _torch_backward_only():
    """Halo's verified backend refuses every call while open, so its torch backend takes them."""
    verified = gated_delta_backward.is_release_verified
    gated_delta_backward.is_release_verified = lambda: False
    try:
        yield
    finally:
        gated_delta_backward.is_release_verified = verified


def _check_flas_kernel_at_every_config(device, reference) -> None:
    """The op's gradients through fla's Triton kernel, each autotune config pinned in turn and run twice, at each value
    head count Halo verified, on the packed row, on one unpacked row and on padded batches, rows ending in a partial
    chunk: the same bits both times, within the recurrence's tolerances of the torch backward (itself held to the
    recurrence) and of the recurrence on the 32-head packed row and batches, through Halo's verified backend only and
    at exactly the (batch, heads) planned."""
    layouts = []
    references = {f"packed HV={VALUE_HEADS}": reference}
    for value_heads in sorted(value for _, value in SM90_VERIFIED_DELTA_RULE_HEADS):
        leaves = _inputs(device, value_heads)
        unpacked = {name: tensor[:, :UNPACKED_LENGTH] for name, tensor in leaves.items()}
        layouts += [(f"packed HV={value_heads}", leaves, CU_SEQLENS), (f"unpacked HV={value_heads}", unpacked, None)]
        layouts += [
            (
                f"batch {rows}x{length} HV={value_heads}",
                {
                    name: tensor[:, : rows * length].reshape(rows, length, *tensor.shape[2:])
                    for name, tensor in leaves.items()
                },
                None,
            )
            for rows, length in BATCHES
        ]
        if value_heads == VALUE_HEADS:
            for rows, length in BATCHES:
                tokens = {name: tensor[:, : rows * length] for name, tensor in leaves.items()}
                references[f"batch {rows}x{length} HV={value_heads}"] = _reference(
                    tokens, tuple(range(0, rows * length + 1, length))
                )
    with _torch_backward_only():
        expected = [_run(inputs, cu_seqlens) for _, inputs, cu_seqlens in layouts]
    with (
        calls_to(VerifiedTritonGatedBackwardBackend) as kernel_calls,
        calls_to(TorchGatedBackwardBackend) as torch_calls,
        pinned_dqkwg_configs() as (configs, pin),
    ):
        for config in configs:
            pin(config)
            for (layout, inputs, cu_seqlens), torch_result in zip(layouts, expected, strict=True):
                first, second = (_run(inputs, cu_seqlens) for _ in range(2))
                label = f"{layout} num_warps={config.num_warps} num_stages={config.num_stages}"
                _check_matches_recurrence(first, torch_result, f"{label} vs torch backward")
                if layout in references:
                    as_one_row = {name: tensor.reshape(1, -1, *tensor.shape[2:]) for name, tensor in first.items()}
                    _check_matches_recurrence(as_one_row, references[layout], label)
                assert all(torch.equal(first[n], second[n]) for n in GRADS), f"{label}: two runs differ"
    planned = {(inputs["k"].shape[0], HEADS, inputs["v"].shape[2]) for _, inputs, _ in layouts}
    assert not torch_calls, "the gated chunk backward ran on the torch backend"
    assert set(kernel_calls) == planned, f"Halo's verified backend ran {set(kernel_calls)}, not {planned}"
    assert {call[1:] for call in planned} == SM90_VERIFIED_DELTA_RULE_HEADS, "a verified head count went unchecked"


def _kernel_call(device) -> dict[str, torch.Tensor]:
    """A ``chunk_bwd_dqkwg`` call at the op's shapes: bf16 q/k/v/do/w/dv, fp32 log2 gates, bf16 states."""
    gen = torch.Generator(device="cpu").manual_seed(SEED + 1)
    total, chunks = (
        CU_SEQLENS[-1],
        sum(-(-(e - s) // 64) for s, e in zip(CU_SEQLENS[:-1], CU_SEQLENS[1:], strict=True)),
    )
    rand = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    lengths = [e - s for s, e in zip(CU_SEQLENS[:-1], CU_SEQLENS[1:], strict=True)]
    # Cumulative within each 64-token chunk of each document, a document's last chunk partial.
    gates = torch.cat(
        [chunk.cumsum(1) for n in lengths for chunk in (-F.softplus(rand(1, n, VALUE_HEADS))).split(64, dim=1)], 1
    )
    call = {
        "q": F.normalize(rand(1, total, HEADS, HEAD_DIM), dim=-1),
        "k": F.normalize(rand(1, total, HEADS, HEAD_DIM), dim=-1),
        "v": rand(1, total, VALUE_HEADS, HEAD_DIM),
        "do": rand(1, total, VALUE_HEADS, HEAD_DIM),
        "w": rand(1, total, VALUE_HEADS, HEAD_DIM),
        "dv": rand(1, total, VALUE_HEADS, HEAD_DIM),
        "h": rand(1, chunks, VALUE_HEADS, HEAD_DIM, HEAD_DIM) * 0.1,
        "dh": rand(1, chunks, VALUE_HEADS, HEAD_DIM, HEAD_DIM) * 0.1,
    }
    call = {name: tensor.to(device, torch.bfloat16) for name, tensor in call.items()}
    call["g"] = (gates / torch.log(torch.tensor(2.0))).to(device)
    call["cu_seqlens"] = torch.tensor(CU_SEQLENS, device=device, dtype=torch.int32)
    # fla's Triton kernel compiles only with the scale passed; the layers pass their own.
    call["scale"] = HEAD_DIM**-0.5
    return call


def _check_against_kernel(device) -> None:
    call = _kernel_call(device)
    with calls_to(TorchGatedBackwardBackend) as torch_calls:
        expected = chunk_o.chunk_bwd_dqkwg(**call)
    assert not torch_calls, "fla dispatched the kernel side of the comparison to Halo's torch backward"
    got = chunk_bwd_dqkwg_torch(**call)
    for name, want, have in zip(("dq", "dk", "dw", "dg"), expected, got, strict=True):
        error = max_abs_rel_err(have.float(), want.float())
        log(f"  {name}: max-rel vs fla's Triton kernel {error:.2e}")
        assert error < TOL_KERNEL_MAXREL, f"{name} max-rel {error:.2e} vs fla's kernel exceeds {TOL_KERNEL_MAXREL:.0e}"


def _check_autocast_is_ignored(device) -> None:
    """fla's backward restores the forward's autocast, under which a matmul of fp32 operands returns bf16."""
    call = _kernel_call(device)
    expected = chunk_bwd_dqkwg_torch(**call)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        got = chunk_bwd_dqkwg_torch(**call)
    for name, want, have in zip(("dq", "dk", "dw", "dg"), expected, got, strict=True):
        assert have.dtype == want.dtype, f"{name} came back {have.dtype} under autocast, {want.dtype} without"
        assert torch.equal(have, want), f"{name} differs under bf16 autocast"


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="test_gated_delta_torch_backward")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    # fla's TileLang backend, where one is installed, would take the call before Halo's.
    os.environ["FLA_TILELANG"] = "0"
    apply_fla_launch_options()
    leaves = _inputs(ctx.device)
    reference = _reference(leaves)
    log("\n--- torch backward under bf16 autocast ---")
    record_check(checks, "torch_backward_ignores_autocast", lambda: _check_autocast_is_ignored(ctx.device))
    unverified_gpu = is_gated_backward_refused() and not gated_delta_backward._is_verified_device(
        torch.device(ctx.device)
    )
    if uses_torch_gated_backward() or unverified_gpu:
        log("\n--- fla refuses its Triton kernel here: the op trains through the torch backward ---")
        record_check(checks, "refused_op_matches_recurrence", lambda: _check_op_against_recurrence(leaves, reference))
        return {"checks": checks}
    if is_gated_backward_refused():
        log(f"\n--- SM90 under Triton {triton.__version__}: fla's kernel through the op, every autotune config ---")
        record_check(
            checks, "flas_kernel_matches_recurrence", lambda: _check_flas_kernel_at_every_config(ctx.device, reference)
        )
        record_check(
            checks, "unverified_form_takes_torch", lambda: _check_unverified_form_takes_torch(leaves, reference)
        )
    log("\n--- torch backward vs fla's Triton kernel ---")
    record_check(checks, "torch_backward_matches_kernel", lambda: _check_against_kernel(ctx.device))
    log("\n--- forced torch backward through the op ---")
    gated_delta_backward.is_gated_backward_refused = lambda: True
    gated_delta_backward.is_release_verified = lambda: False
    record_check(checks, "forced_op_matches_recurrence", lambda: _check_op_against_recurrence(leaves, reference))
    return {"checks": checks}


if __name__ == "__main__":
    if not torch.cuda.is_available():
        log("SKIP: needs a CUDA device")
        sys.exit(0)
    run()
