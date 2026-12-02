# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.nn.functional as F

import xformers.ops as xops


@pytest.mark.parametrize("batch_shape", [(), (0,), (3,), (2, 0), (0, 5), (2, 3)])
@pytest.mark.parametrize("packed", [False, True])
def test_swiglu_cpu_batch_shapes(batch_shape, packed):
    # Empty batches (e.g. an expert that received no token) used to fail in the
    # final `reshape([*batch_shape, -1])`, which is ambiguous for 0 elements.
    in_features, hidden_features, out_features = 8, 16, 4
    torch.manual_seed(0)
    x = torch.randn(*batch_shape, in_features)
    w1 = torch.randn(hidden_features, in_features)
    w2 = torch.randn(hidden_features, in_features)
    w3 = torch.randn(out_features, hidden_features)
    b1 = torch.randn(hidden_features)
    b2 = torch.randn(hidden_features)
    b3 = torch.randn(out_features)

    expected = F.linear(F.silu(F.linear(x, w1, b1)) * F.linear(x, w2, b2), w3, b3)
    assert expected.shape == (*batch_shape, out_features)

    out = xops.swiglu(x, w1, b1, w2, b2, w3, b3, op=xops.SwiGLUEagerOp)
    assert out.shape == expected.shape
    torch.testing.assert_close(out, expected)

    module = xops.SwiGLU(
        in_features, hidden_features, out_features, _pack_weights=packed
    )
    out = module(x)
    assert out.shape == (*batch_shape, out_features)
