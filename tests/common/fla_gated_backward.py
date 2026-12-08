"""Pins for tests of fla's gated chunk backward on SM90: which of Halo's fla backends took a call, and each autotune
config of fla's Triton kernel in turn."""

import contextlib
from collections.abc import Callable, Iterator

from fla.ops.common import chunk_o
from triton import Config

from halo.kernels.fla_launch import triton_autotuner


@contextlib.contextmanager
def calls_to(backend: type) -> Iterator[list[tuple[int, int, int]]]:
    """Each call ``backend`` takes appends its (batch, query/key heads, value heads) to the yielded list, read off the
    keyword arguments fla's ops pass; its kernel is restored on exit."""
    calls = []
    kernel = backend.chunk_bwd_dqkwg

    def counted(*args, **kwargs):
        calls.append((kwargs["k"].shape[0], kwargs["k"].shape[2], kwargs["v"].shape[2]))
        return kernel(*args, **kwargs)

    backend.chunk_bwd_dqkwg = staticmethod(counted)
    try:
        yield calls
    finally:
        backend.chunk_bwd_dqkwg = staticmethod(kernel)


@contextlib.contextmanager
def pinned_dqkwg_configs() -> Iterator[tuple[list[Config], Callable[[Config], None]]]:
    """The autotune configs of fla's ``chunk_bwd_kernel_dqkwg`` and a function pinning one; restored on exit."""
    tuner = triton_autotuner(chunk_o.chunk_bwd_kernel_dqkwg)
    assert tuner is not None, "fla's chunk_bwd_kernel_dqkwg is no longer an autotuned kernel"
    configs = list(tuner.configs)

    def pin(config: Config) -> None:
        tuner.configs, tuner.cache = [config], {}

    try:
        yield configs, pin
    finally:
        tuner.configs, tuner.cache = configs, {}
