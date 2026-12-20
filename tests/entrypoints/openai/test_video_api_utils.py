# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for frame coercion in the OpenAI video API utils.

Covers the list-of-frames branch of ``_coerce_video_to_frames`` /
``_normalize_frames``: bfloat16 frame tensors previously raised
``TypeError: Got unsupported ScalarType BFloat16`` because ``.numpy()`` was
called directly on them. The whole-video tensor branch was fixed in #4114, but
this separate list-of-frames branch still had the same conversion problem.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vllm_omni.entrypoints.openai.video_api_utils import (
    _coerce_video_to_frames,
    _normalize_frames,
)


def test_normalize_frames_bfloat16_list():
    """bfloat16 frame lists must convert instead of raising (issue #12678)."""
    frames = [torch.full((8, 8, 3), 0.5, dtype=torch.bfloat16)]
    out = _coerce_video_to_frames(frames)
    assert len(out) == 1
    assert out[0].dtype == np.float32
    assert out[0].min() == pytest.approx(0.5)
    assert out[0].max() == pytest.approx(0.5)


def test_normalize_frames_bfloat16_minus_one_to_one():
    """bfloat16 frames in [-1, 1] are mapped into [0, 1]."""
    frames = [
        torch.full((8, 8, 3), -1.0, dtype=torch.bfloat16),
        torch.full((8, 8, 3), 1.0, dtype=torch.bfloat16),
    ]
    out = _coerce_video_to_frames(frames)
    assert out[0].min() == pytest.approx(0.0)
    assert out[1].max() == pytest.approx(1.0)


def test_normalize_frames_bfloat16_channel_first():
    """bfloat16 channel-first (C, H, W) frames are transposed to (H, W, C)."""
    frames = [torch.full((3, 8, 8), 0.5, dtype=torch.bfloat16)]
    out = _coerce_video_to_frames(frames)
    assert out[0].shape == (8, 8, 3)
    assert out[0].dtype == np.float32


def test_normalize_frames_float32_unchanged():
    """float32 frames in [0, 1] pass through the range check unchanged."""
    frames = [torch.full((8, 8, 3), 0.5, dtype=torch.float32)]
    out = _coerce_video_to_frames(frames)
    assert out[0].dtype == np.float32
    assert out[0].min() == pytest.approx(0.5)


def test_normalize_frames_uint8_unchanged():
    """uint8 frames pass through unchanged (no float conversion)."""
    frames = [torch.full((8, 8, 3), 128, dtype=torch.uint8)]
    out = _coerce_video_to_frames(frames)
    assert out[0].dtype == np.uint8
    assert out[0].min() == 128
    assert out[0].max() == 128


def test_normalize_frames_float16_value_preserved():
    """float16 frames are upcast to float32 without changing values."""
    frames = [torch.full((8, 8, 3), 0.25, dtype=torch.float16)]
    out = _coerce_video_to_frames(frames)
    assert out[0].dtype == np.float32
    assert out[0].min() == pytest.approx(0.25)


def test_normalize_frames_int32_divided_by_255():
    """non-uint8 integer frames are scaled by 1/255."""
    frames = [torch.full((8, 8, 3), 128, dtype=torch.int32)]
    out = _coerce_video_to_frames(frames)
    assert out[0].dtype == np.float32
    assert out[0].min() == pytest.approx(128 / 255)


def test_normalize_frames_direct_bfloat16():
    """_normalize_frames itself accepts bfloat16 tensors."""
    frames = [torch.full((8, 8, 3), 0.75, dtype=torch.bfloat16)]
    out = _normalize_frames(frames)
    assert out[0].dtype == np.float32
    assert out[0].min() == pytest.approx(0.75)
