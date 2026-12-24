# SPDX-License-Identifier: OpenMDW-1.1

"""CPU regressions for FD probe isolation and fixed batch identity."""

import random
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.umift.clinical_us.fd_runtime import (
    check_vae_prefix,
    fixed_probe_fingerprint,
    fixed_probe_loss,
    fixed_probe_video,
    probe_parameter_digest,
)


def _batch():
    return {
        "video": [[torch.zeros(3, 21, 32, 32, dtype=torch.uint8)]],
        "action": [[torch.zeros(16, 64)]],
        "conditioning_fps": [torch.tensor(20.0)],
        "domain_id": [torch.tensor(6)],
        "text_token_ids": [[torch.tensor([1, 2])]],
    }


class _Executor:
    def __init__(self):
        self.pipeline = SimpleNamespace(
            device=torch.device("cpu"), parallel_dims=None, cape_pose_observations="previous",
        )
        self._optimizer_window_modality_input_presence = torch.tensor([False])
        self._optimizer_window_modality_target_presence = torch.tensor([False])

    @contextmanager
    def sampling_scope(self, *, use_ema):
        assert not use_ema
        py_state, np_state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)

    def _update_train_stats(self, batch):
        pytest.fail("the live training statistics must not advance")

    def training_step(self, batch, iteration):
        assert iteration == 0
        assert not torch.backends.cudnn.benchmark and torch.backends.cudnn.deterministic
        self._update_train_stats(batch)
        assert self._optimizer_window_modality_input_presence is None
        assert self._optimizer_window_modality_target_presence is None
        self._optimizer_window_modality_target_presence = torch.tensor([True])
        self.pipeline.cape_pose_observations = "probe only"
        batch["video"][0][0][:] = 255
        return {}, torch.rand(()) + random.random() + np.random.rand()


def test_probe_loss_replays_and_restores_live_batch_and_rng():
    batch = _batch()
    signature = fixed_probe_fingerprint(batch)
    executor = _Executor()
    cpu_state, py_state, np_state = torch.get_rng_state(), random.getstate(), np.random.get_state()
    with torch.backends.cudnn.flags(benchmark=True, deterministic=False):
        expected = fixed_probe_loss(executor, batch, seed=81)
        assert torch.backends.cudnn.benchmark and not torch.backends.cudnn.deterministic
    assert fixed_probe_loss(executor, batch, seed=81) == expected
    assert fixed_probe_loss(executor, batch, seed=82) != expected
    assert torch.equal(cpu_state, torch.get_rng_state())
    assert random.getstate() == py_state
    np.testing.assert_equal(np_state, np.random.get_state())
    assert executor.pipeline.cape_pose_observations == "previous"
    assert not executor._optimizer_window_modality_target_presence.any()
    assert fixed_probe_fingerprint(batch) == signature
    batch["action"][0][0][0, 0] = 1
    assert fixed_probe_fingerprint(batch) != signature


def test_prefix_probe_clears_cache_and_detects_leak():
    cache_resets = []

    class Model:
        tokenizer_vision_gen = SimpleNamespace(
            model=SimpleNamespace(clear_encoder_cache=lambda: cache_resets.append(True)),
        )
        leaks = False

        def _normalize_uint8_vision_item(self, item):
            return item.float() / 127.5 - 1

        def encode(self, pixels):
            encoded = pixels[:, :, ::4].clone()
            if self.leaks:
                encoded[:, :, :2] += pixels[:, :, -1:]
            return encoded

    video = fixed_probe_video(_batch())
    model = Model()
    assert max(check_vae_prefix(model, video, atol=0.0).values()) == 0.0
    assert len(cache_resets) == 4
    model.leaks = True
    with pytest.raises(RuntimeError, match="history differs"):
        check_vae_prefix(model, video, atol=0.0)
    assert len(cache_resets) == 8


def test_probe_parameter_digest_covers_frozen_and_bfloat16_shards():
    model = torch.nn.Linear(3, 4, dtype=torch.bfloat16)
    model.bias.requires_grad_(False)
    original = probe_parameter_digest(model)
    model.bias.add_(1)
    changed = probe_parameter_digest(model)
    assert original != changed
    with torch.no_grad():
        model.weight[0, 0] += 1
    assert changed != probe_parameter_digest(model)
