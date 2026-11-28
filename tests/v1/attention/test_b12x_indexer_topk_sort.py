# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for canonical ascending top-k ID ordering in sparse indexers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla import b12x_indexer
from vllm.v1.attention.backends.mla.sparse_utils import (
    _SORT_TOPK_IDS_KERNEL,
    triton_sort_topk_ids,
)


def _reference_sort_topk_ids(ids: torch.Tensor) -> torch.Tensor:
    sentinel = 2147483647
    keys = torch.where(ids >= 0, ids, torch.full_like(ids, sentinel))
    sorted_keys, _ = torch.sort(keys, dim=-1, descending=False)
    return torch.where(sorted_keys == sentinel, -1, sorted_keys).to(torch.int32)


@pytest.mark.parametrize("topk", [1, 16, 512, 1024, 2048, 2051])
def test_triton_sort_topk_ids_cpu_canonical_and_permutation_invariant(
    topk: int,
) -> None:
    gen = torch.Generator().manual_seed(17 + topk)
    rows = 4
    base = torch.empty((rows, topk), dtype=torch.int32)
    for row in range(rows):
        valid = 0 if row == 0 else max(1, (topk * (row + 1)) // (rows + 1))
        vals = torch.full((topk,), -1, dtype=torch.int32)
        if valid > 0:
            vals[:valid] = torch.randperm(topk * 4, generator=gen)[:valid].to(
                torch.int32
            )
        base[row] = vals[torch.randperm(topk, generator=gen)]

    expected = _reference_sort_topk_ids(base)

    out_a = base.clone()
    out_b = torch.stack(
        [row[torch.randperm(topk, generator=gen)] for row in base], dim=0
    )
    triton_sort_topk_ids(out_a)
    triton_sort_topk_ids(out_b)

    torch.testing.assert_close(out_a, expected, rtol=0, atol=0)
    torch.testing.assert_close(out_b, expected, rtol=0, atol=0)


def test_triton_sort_topk_ids_empty_noop() -> None:
    empty = torch.empty((0, 2048), dtype=torch.int32)
    triton_sort_topk_ids(empty)
    assert empty.shape == (0, 2048)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize("topk", [16, 512, 1024, 2048, 2051])
def test_triton_sort_topk_ids_cuda_matches_reference(topk: int) -> None:
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(101 + topk)
    rows = 6
    host = torch.empty((rows, topk), dtype=torch.int32)
    for row in range(rows):
        valid = 0 if row == 0 else (topk if row == 1 else max(1, topk // (row + 1)))
        vals = torch.full((topk,), -1, dtype=torch.int32)
        if valid > 0:
            vals[:valid] = torch.randperm(topk * 8, generator=gen)[:valid].to(
                torch.int32
            )
        host[row] = vals[torch.randperm(topk, generator=gen)]

    expected = _reference_sort_topk_ids(host).to(device)

    # Also verify non-unit row stride (strided slice into a wider buffer).
    wide = torch.full((rows, topk + 7), -99, dtype=torch.int32, device=device)
    view = wide[:, :topk]
    view.copy_(host.to(device))
    triton_sort_topk_ids(view)
    torch.accelerator.synchronize()

    torch.testing.assert_close(view, expected, rtol=0, atol=0)
    assert torch.all(wide[:, topk:] == -99)


def test_sort_topk_ids_kernel_warmup_keys() -> None:
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=2048),
        )
    )
    keys = _SORT_TOPK_IDS_KERNEL.get_warmup_keys(cfg)
    assert len(keys) == 1
    assert keys[0].topk == 2048
    assert keys[0].block_n == 2048
    assert keys[0].num_warps == 8

    c4_keys = _SORT_TOPK_IDS_KERNEL.get_warmup_keys(cfg, topk=512)
    assert len(c4_keys) == 1
    assert c4_keys[0].topk == 512
    assert c4_keys[0].block_n == 512
    assert c4_keys[0].num_warps == 4

    assert _SORT_TOPK_IDS_KERNEL.get_warmup_keys(cfg, topk=1) == []
    assert _SORT_TOPK_IDS_KERNEL.get_warmup_keys(cfg, topk=4096) == []


def test_b12x_run_paged_topk_sorts_only_when_scores_omitted(monkeypatch) -> None:
    unordered = torch.tensor([[42, -1, 7, 19, -1, 3]], dtype=torch.int32)

    class _FakeModule:
        @staticmethod
        def scratch_specs(plan, *, device):
            del plan, device
            return ()

        @staticmethod
        def bind(plan, **kwargs):
            del plan
            return kwargs

        @staticmethod
        def run(binding):
            binding["output_indices"].copy_(unordered)
            if binding["output_scores"] is not None:
                binding["output_scores"].copy_(
                    torch.tensor([[1.0, -float("inf"), 5.0, 2.0, -float("inf"), 9.0]])
                )

    monkeypatch.setattr(
        b12x_indexer,
        "current_workspace_manager",
        lambda: SimpleNamespace(get_simultaneous=lambda *specs: ()),
    )

    kv_cache = torch.zeros((2, 64, 132), dtype=torch.uint8)
    q = torch.zeros((1, 4, 128), dtype=torch.uint8)
    weights = torch.ones((1, 4), dtype=torch.float32)
    seq_lens = torch.tensor([64], dtype=torch.int32)
    block_table = torch.zeros((1, 1), dtype=torch.int32)
    active_width = torch.tensor([64], dtype=torch.int32)

    # Single-rank path (scores=None): output is canonicalized ascending.
    out_single = torch.empty_like(unordered)
    b12x_indexer._run_paged_topk(
        module=_FakeModule,
        plan=object(),
        q=q,
        weights=weights,
        kv_cache=kv_cache,
        seq_lens=seq_lens,
        block_table=block_table,
        active_width=active_width,
        output=out_single,
        scores=None,
    )
    assert out_single.tolist() == [[3, 7, 19, 42, -1, -1]]

    # DCP path (scores is not None): pairing with scores stays intact for merge.
    out_dcp = torch.empty_like(unordered)
    scores_dcp = torch.empty_like(unordered, dtype=torch.float32)
    b12x_indexer._run_paged_topk(
        module=_FakeModule,
        plan=object(),
        q=q,
        weights=weights,
        kv_cache=kv_cache,
        seq_lens=seq_lens,
        block_table=block_table,
        active_width=active_width,
        output=out_dcp,
        scores=scores_dcp,
    )
    assert out_dcp.tolist() == unordered.tolist()
