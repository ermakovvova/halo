"""fla's gated chunk backward (``chunk_bwd_dqkwg`` with a per-token gate) on SM90, which fla refuses under a Triton in
[3.4.0, 3.7.1) (fla #640), as two fla backends for exactly the refused calls: fla's own Triton kernel for the calls
Halo verified it on, and a torch implementation for the rest. fla's TileLang backend, where it accepts the call, runs
before both; anywhere else fla's Triton kernel runs."""

import functools
import importlib.metadata
import inspect
import logging
import types

import torch
import triton
from fla.backends import BaseBackend, register
from fla.ops.common import chunk_o as fla_chunk_o
from fla.ops.common.backends.tilelang import CommonTileLangBackend

from halo.log import warn_once

logger = logging.getLogger(__name__)

# Chunks per slice: bounds the fp32 transients (per value head, two [K, V] states and four [BT, K|V] tiles a chunk).
_CHUNKS_PER_SLICE = 64
# Triton and fla releases, and the key and value head width, at which fla's Triton kernel matches the fp32 recurrence
# on SM90 at every autotune config, for the gated delta rule's call and Lightning Attention-2's, packed and unpacked.
SM90_VERIFIED_TRITON = frozenset({"3.6.0"})
SM90_VERIFIED_FLA = frozenset({"0.6.0"})
# Prefix of the device names fla's kernel runs on: every H100 SKU is taken as the one verified.
SM90_VERIFIED_DEVICE = "NVIDIA H100"
SM90_VERIFIED_HEAD_DIM = 128
# (query/key heads, value heads) of the verified calls, each its own compiled kernel, on one row packed with int32
# cu_seqlens (unpacked rows run as one): the delta rule's 16 key heads for Qwen3.5's 32, 48 and 64 value
# heads, Lightning Attention-2's 16 for 16.
SM90_VERIFIED_DELTA_RULE_HEADS = frozenset({(16, 32), (16, 48), (16, 64)})
SM90_VERIFIED_LIGHTNING_HEADS = frozenset({(16, 16)})

# Call forms that went to the torch backward under verified releases, each named once per process.
_warned_unverified_forms: set[str] = set()


class _PastSm90Refusal(dict):
    """Globals for a copy of an fla ``chunk_o`` function: its version flag reads as Triton >= 3.7.1, every other name
    reads through to fla's module as it stands at the call."""

    def __missing__(self, name: str):
        return vars(fla_chunk_o)[name]


def _past_sm90_refusal(function: types.FunctionType) -> types.FunctionType:
    """A copy of fla's function that skips its #640 refusal, the only read of its version flag: fla's module and
    every other caller keep the flag, from any thread."""
    overlay = _PastSm90Refusal(TRITON_ABOVE_3_7_1=True, __builtins__=function.__globals__["__builtins__"])
    copy = types.FunctionType(
        function.__code__, overlay, function.__name__, function.__defaults__, function.__closure__
    )
    copy.__kwdefaults__ = function.__kwdefaults__
    return copy


# fla's Triton kernel launch, undecorated as fla's own backend dispatch calls it, without the refusal.
chunk_bwd_dqkwg_triton = _past_sm90_refusal(inspect.unwrap(fla_chunk_o.chunk_bwd_dqkwg))


def chunk_bwd_dqkwg_rows_as_documents(q, k, v, do, h, dh, w=None, g=None, dv=None, cu_seqlens=None, **kwargs):
    """fla's kernel on a verified call, unpacked rows run as one packed row holding each as a document: the kernel
    compiles per batch size, so every batch takes the one packed form."""
    if cu_seqlens is not None:
        return chunk_bwd_dqkwg_triton(q, k, v, do, h, dh, w=w, g=g, dv=dv, cu_seqlens=cu_seqlens, **kwargs)
    kwargs.pop("chunk_indices", None)
    batch, length = k.shape[:2]
    chunks = h.shape[1]
    packed = [
        x if x is None else x.reshape(1, batch * x.shape[1], *x.shape[2:]) for x in (q, k, v, do, h, dh, w, g, dv)
    ]
    int32 = {"dtype": torch.int32, "device": k.device}
    starts = torch.arange(0, (batch + 1) * length, length, **int32)
    # Built here from the uniform layout: fla's own build reads the chunk count on the host.
    chunk_indices = torch.stack(
        [torch.arange(batch, **int32).repeat_interleave(chunks), torch.arange(chunks, **int32).repeat(batch)], 1
    )
    grads = chunk_bwd_dqkwg_triton(
        *packed[:6], w=packed[6], g=packed[7], dv=packed[8], cu_seqlens=starts, chunk_indices=chunk_indices, **kwargs
    )
    return tuple(x if x is None else x.view(batch, length, *x.shape[2:]) for x in grads)


def is_gated_backward_refused() -> bool:
    """Whether fla refuses its Triton kernel for a gated ``chunk_bwd_dqkwg`` in this process, read off the flags its own
    check reads: fla evaluates them once at import, on device 0."""
    return fla_chunk_o.IS_NVIDIA_HOPPER and fla_chunk_o.TRITON_ABOVE_3_4_0 and not fla_chunk_o.TRITON_ABOVE_3_7_1


@functools.cache
def _installed_fla_core() -> str | None:
    """fla-core's installed release, or ``None`` for an install without its distribution metadata."""
    try:
        return importlib.metadata.version("fla-core")
    except importlib.metadata.PackageNotFoundError:
        return None


@functools.cache
def _is_verified_device(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_name(device).startswith(SM90_VERIFIED_DEVICE)


def is_release_verified() -> bool:
    """Whether the installed Triton and fla-core are exactly releases in :data:`SM90_VERIFIED_TRITON` and
    :data:`SM90_VERIFIED_FLA`: a local build of either is code Halo never ran. Says nothing of the device: pair it
    with :func:`is_gated_backward_refused`."""
    return triton.__version__ in SM90_VERIFIED_TRITON and _installed_fla_core() in SM90_VERIFIED_FLA


def uses_torch_gated_backward() -> bool:
    """Whether every refused gated call trains through the torch backward in this process: Halo has not verified the
    installed releases."""
    return is_gated_backward_refused() and not is_release_verified()


def _find_refusal_reason(g, g_gamma) -> str | None:
    """Why neither Halo backend takes the call, or ``None``: both take only the gated calls fla refuses."""
    if g is None or g_gamma is not None:
        return "Halo's backends cover the per-token gate only"
    if not is_gated_backward_refused():
        return "fla runs its Triton kernel on this device and Triton release"
    return None


def _find_unverified_form(
    q,
    k,
    v,
    do,
    h,
    dh,
    w=None,
    g=None,
    dv=None,
    scale=None,
    state_v_first=False,
    cu_seqlens=None,
    chunk_size=64,
    chunk_indices=None,
    **unknown,
) -> str | None:
    """How the call differs from those Halo's GPU tests ran fla's kernel on, or ``None``: each argument, and whether it
    is passed, is part of the compiled kernel's key. The delta rule passes ``w`` and ``dv`` with bf16 states (as does
    any fla op sharing its call, which takes the same compiled kernel), Lightning Attention-2 neither with fp32
    states; fla's kernel does not compile without a scale."""
    if torch.are_deterministic_algorithms_enabled():
        # fla's autotuner picks the kernel's config by timing, so two runs could pick different ones.
        return "fla's kernel picks its config by timing, which deterministic algorithms rule out"
    if not _is_verified_device(k.device):
        return f"Halo verified fla's kernel on {SM90_VERIFIED_DEVICE} GPUs only"
    if k.shape[-1] != SM90_VERIFIED_HEAD_DIM or v.shape[-1] != SM90_VERIFIED_HEAD_DIM:
        return f"Halo verified fla's kernel on SM90 at head width {SM90_VERIFIED_HEAD_DIM} only"
    delta_rule = w is not None
    verified_heads = SM90_VERIFIED_DELTA_RULE_HEADS if delta_rule else SM90_VERIFIED_LIGHTNING_HEADS
    heads = (k.shape[2], v.shape[2])
    if k.shape[0] != 1 and (cu_seqlens is not None or chunk_indices is not None):
        return "fla takes cu_seqlens on one row only"
    if heads not in verified_heads:
        return f"Halo verified fla's kernel on SM90 at (key, value) heads {sorted(verified_heads)} only"
    if any(x.dtype != torch.bfloat16 for x in (q, k, v, do, w, dv) if x is not None) or g.dtype != torch.float32:
        return "Halo verified fla's kernel on SM90 on bf16 inputs and fp32 gates only"
    if (
        (dv is not None) != delta_rule
        or dh.dtype != h.dtype
        or h.dtype != (torch.bfloat16 if delta_rule else torch.float32)
    ):
        return "Halo verified fla's kernel on SM90 for the delta rule's call and Lightning Attention-2's only"
    if state_v_first or chunk_size != 64:
        return "Halo verified fla's kernel on SM90 at fla's default 64-token chunk and key-major states only"
    if any(index is not None and index.dtype != torch.int32 for index in (cu_seqlens, chunk_indices)):
        return "Halo verified fla's kernel on SM90 with int32 cu_seqlens and chunk indices only"
    if scale is None:
        return "fla's kernel needs the scale passed"
    if unknown:
        return f"Halo has not verified fla's kernel on SM90 with {sorted(unknown)} passed"
    return None


def _chunk_layout(
    batch: int,
    length: int,
    chunk_size: int,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(token index into the flattened ``[B * T]`` rows, validity), each ``[chunks, BT]``, chunks in fla's state
    order: row-major over (batch, chunk), or ``chunk_indices`` order over the ``cu_seqlens`` segments."""
    offsets = torch.arange(chunk_size, device=device)
    if cu_seqlens is None:
        starts = torch.arange(0, length, chunk_size, device=device)
        rows = torch.arange(batch, device=device)[:, None] * length + starts[None, :]
        ends = (rows - starts[None, :] + length).flatten()
        starts = rows.flatten()
    else:
        if chunk_indices is None:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            counts = (lengths + chunk_size - 1) // chunk_size
            segments = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
            first = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
            chunk_indices = torch.stack((segments, torch.arange(len(segments), device=device) - first), dim=1)
        segment, chunk = chunk_indices[:, 0].long(), chunk_indices[:, 1].long()
        starts = cu_seqlens[segment].long() + chunk * chunk_size
        ends = cu_seqlens[segment + 1].long()
    index = starts[:, None] + offsets[None, :]
    valid = index < ends[:, None]
    return index.clamp(max=batch * length - 1), valid


def chunk_bwd_dqkwg_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """fla's gated ``chunk_bwd_kernel_dqkwg`` in torch: returns ``(dq, dk, dw, dg)`` as fla's ``chunk_bwd_dqkwg`` does,
    with the kernel's casts (``h`` to the input dtype in its matmuls, the intra-chunk score gradient to ``k``'s dtype)
    and fp32 accumulation (the input's precision when wider), with autocast off as in the kernel. Raises without ``g``
    or with ``g_gamma``, which the verifier leaves to fla."""
    if g is None or g_gamma is not None:
        raise ValueError("chunk_bwd_dqkwg_torch implements the per-token gate only: g set, g_gamma None")
    batch, length, heads, key_dim = k.shape
    value_heads = v.shape[2]
    group = value_heads // heads
    scale = key_dim**-0.5 if scale is None else scale
    index, valid = _chunk_layout(batch, length, chunk_size, cu_seqlens, chunk_indices, q.device)
    states = h.reshape(-1, value_heads, *h.shape[-2:])
    state_grads = dh.reshape(-1, value_heads, *dh.shape[-2:])

    dq = q.new_zeros(batch * length, value_heads, key_dim)
    dk = k.new_zeros(batch * length, value_heads, key_dim)
    dw = None if w is None else w.new_zeros(batch * length, value_heads, key_dim)
    dg = torch.zeros(batch * length, value_heads, dtype=torch.promote_types(g.dtype, torch.float32), device=g.device)
    flat = {
        "q": q.reshape(batch * length, heads, key_dim),
        "k": k.reshape(batch * length, heads, key_dim),
        "v": v.reshape(batch * length, value_heads, -1),
        "do": do.reshape(batch * length, value_heads, -1),
        "g": g.reshape(batch * length, value_heads),
    }
    if dv is not None:
        flat["dv"] = dv.reshape(batch * length, value_heads, -1)

    # fla's backward restores the forward's autocast, which would round every matmul below to its dtype.
    with torch.autocast(q.device.type, enabled=False):
        for start in range(0, index.shape[0], _CHUNKS_PER_SLICE):
            rows, mask = index[start : start + _CHUNKS_PER_SLICE], valid[start : start + _CHUNKS_PER_SLICE]
            result = _chunk_bwd_slice(
                flat,
                states[start : start + _CHUNKS_PER_SLICE],
                state_grads[start : start + _CHUNKS_PER_SLICE],
                rows,
                mask,
                group,
                scale,
                state_v_first,
                torch.promote_types(q.dtype, torch.float32),
            )
            targets = rows[mask]
            dq[targets] = result["dq"][mask].to(dq.dtype)
            dk[targets] = result["dk"][mask].to(dk.dtype)
            dg[targets] = result["dg"][mask]
            if dw is not None:
                dw[targets] = result["dw"][mask].to(dw.dtype)

        dq = dq.view(batch, length, value_heads, key_dim)
        dk = dk.view(batch, length, value_heads, key_dim)
        if group != 1:
            dq = dq.view(batch, length, heads, group, key_dim).sum(3)
            dk = dk.view(batch, length, heads, group, key_dim).sum(3)
    return dq, dk, None if dw is None else dw.view_as(w), dg.view_as(g)


def _chunk_bwd_slice(flat, states, state_grads, rows, mask, group, scale, state_v_first, compute) -> dict:
    """One slice of chunks, computed ``[chunks, HV, BT, ...]`` in ``compute`` (fp32 or wider) and returned
    ``[chunks, BT, HV, ...]``; rows past a chunk's end are zero."""

    def gather(name: str, repeat: int = 1, cast: torch.dtype | None = None) -> torch.Tensor:
        tiles = flat[name][rows]
        tiles = tiles.masked_fill(~mask.view(*mask.shape, *([1] * (tiles.dim() - 2))), 0)
        if cast is not None:
            tiles = tiles.to(cast)
        return tiles.repeat_interleave(repeat, dim=2).transpose(1, 2).to(compute)

    def transposed_state(state: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """``[chunks, HV, V, K]`` rounded to ``dtype``, as the kernel casts a state before each matmul."""
        return (state if state_v_first else state.transpose(-1, -2)).to(dtype).to(compute)

    q, k = gather("q", group), gather("k", group)
    v, do, g = gather("v"), gather("do"), gather("g")
    value_dtype, k_dtype = flat["v"].dtype, flat["k"].dtype
    last = (mask.sum(1) - 1).view(-1, 1, 1).expand(-1, g.shape[1], 1)
    g_last = g.gather(2, last)

    dg_last = (states.to(compute) * state_grads.to(compute)).sum((-2, -1)) * torch.exp2(g_last.squeeze(2))
    dq = do @ transposed_state(states, flat["do"].dtype) * torch.exp2(g)[..., None] * scale
    dk = v @ transposed_state(state_grads, value_dtype) * torch.exp2(g_last - g)[..., None]
    dg_last = dg_last + (dk * k).sum((-2, -1))

    causal = torch.ones(mask.shape[1], mask.shape[1], dtype=torch.bool, device=mask.device).tril()
    # Validity too: a padding row's zeroed gate against a strongly decayed one overflows exp2.
    scores_mask = causal & mask[:, None, :, None] & mask[:, None, None, :]
    scores = do @ v.transpose(-1, -2)
    scores = torch.where(scores_mask, scores * torch.exp2(g[..., :, None] - g[..., None, :]), 0) * scale
    scores = scores.to(k_dtype).to(compute)
    dq = dq + scores @ k
    dk = dk + scores.transpose(-1, -2) @ q

    dg = ((dq * q).sum(-1) - (dk * k).sum(-1)).scatter_add(2, last, dg_last[..., None])
    result = {"dq": dq.transpose(1, 2), "dk": dk.transpose(1, 2), "dg": dg.transpose(1, 2)}
    if "dv" in flat:
        dv = gather("dv", cast=value_dtype)
        result["dw"] = -(dv @ transposed_state(states, value_dtype)).transpose(1, 2)
    return result


class VerifiedTritonGatedBackwardBackend(BaseBackend):
    """fla backend for ``chunk_bwd_dqkwg``: fla's own Triton kernel for the refused calls Halo verified, after fla's
    TileLang backend and before the torch one in priority."""

    backend_type = "halo_verified_triton"
    priority = CommonTileLangBackend.priority + 1

    def chunk_bwd_dqkwg_verifier(self, q, k, v, do, h, dh, w=None, g=None, g_gamma=None, **kwargs):
        """Accepts a refused gated call under verified releases in the form Halo's GPU tests ran."""
        if (reason := _find_refusal_reason(g, g_gamma)) is not None:
            return False, reason
        if not is_release_verified():
            return (
                False,
                f"Halo has not verified fla-core {_installed_fla_core() or '(no package metadata)'}'s kernel on SM90 under "
                f"Triton {triton.__version__}",
            )
        if (form := _find_unverified_form(q, k, v, do, h, dh, w, g, **kwargs)) is not None:
            return False, form
        return True, None

    chunk_bwd_dqkwg = staticmethod(chunk_bwd_dqkwg_rows_as_documents)


class TorchGatedBackwardBackend(BaseBackend):
    """fla backend for ``chunk_bwd_dqkwg``: the torch implementation, after fla's TileLang backend and Halo's verified
    Triton one in priority."""

    backend_type = "halo_torch"
    priority = VerifiedTritonGatedBackwardBackend.priority + 1

    def chunk_bwd_dqkwg_verifier(self, q, k, v, do, h, dh, w=None, g=None, g_gamma=None, **kwargs):
        """Accepts the gated calls fla refuses, by fla's flags (device 0); a call with ``g_gamma`` too stays fla's. Under
        verified releases each form fla's kernel was not verified on is named once per process, on every rank, since the
        load-time warning covers only unverified releases."""
        if (reason := _find_refusal_reason(g, g_gamma)) is not None:
            return False, reason
        if is_release_verified() and (form := _find_unverified_form(q, k, v, do, h, dh, w, g, **kwargs)) is not None:
            warn_once(
                logger,
                _warned_unverified_forms,
                form,
                "fla's gated chunk backward runs in torch in this process, slower than fla's kernel, for this call: %s.",
                form,
            )
        return True, None

    chunk_bwd_dqkwg = staticmethod(chunk_bwd_dqkwg_torch)


def register_gated_backward_backends() -> None:
    """Idempotent: fla's ``common`` registry keys a backend by its type."""
    register("common")(VerifiedTritonGatedBackwardBackend)
    register("common")(TorchGatedBackwardBackend)
