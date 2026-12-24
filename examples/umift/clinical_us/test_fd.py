# SPDX-License-Identifier: OpenMDW-1.1

"""Small CPU regressions for the US FD data boundary and paired replay."""

from functools import partial
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cosmos_framework.data.sequence_packing.common.sequence import PackedSequenceBuilder
from examples.umift.clinical_us import fd
from examples.umift.clinical_us.fd_runtime import checkpoint_evidence, prepare_video, restore_video


PREPARE = partial(prepare_video, pad_multiple=32, resize_long_edge=None)
DATA_ARGS = {"prepare": PREPARE, "fps": 20.0, "domain_id": 6}


def _window():
    history = np.arange(5 * 29 * 31, dtype=np.uint8).reshape(5, 29, 31)
    future = np.full((16, 29, 31), 240, np.uint8)
    actions = np.zeros((16, 10), np.float32)
    actions[:, 3] = 1.0
    actions[:, 7] = 1.0
    return SimpleNamespace(history=history, future=future, actions=actions)


def test_training_sample_packs_clean_history_and_all_actions():
    window = _window()
    sample = fd.training_sample(window, **DATA_ARGS)
    video = sample["video"]
    actions = sample["action"]
    plan = sample["sequence_plan"]
    assert video.shape == (3, 21, 32, 32)
    assert actions.shape == (16, 64) and not actions[:, 10:].count_nonzero()
    torch.testing.assert_close(actions[:, :10], torch.asarray(window.actions))
    torch.testing.assert_close(video[:, :5], PREPARE(torch.asarray(window.history))[0])
    torch.testing.assert_close(video[:, 5:], PREPARE(torch.asarray(window.future))[0])
    assert sample["ai_caption"] == "" and sample["mode"] == "forward_dynamics"
    builder = PackedSequenceBuilder()
    builder.begin_sample(0)
    video_tokens = builder.pack_vision_tokens(
        input_vision_tokens=torch.zeros(1, 48, 6, 38, 42),
        condition_frame_indexes_vision=plan.condition_frame_indexes_vision,
        input_timestep=0.5, latent_patch_size=2, vision_fps=float(sample["conditioning_fps"]),
        enable_fps_modulation=True, base_fps=24.0, temporal_compression_factor=4,
        vision_temporal_positions=None, temporal_position_period=None,
    )
    action_tokens = builder.pack_action_tokens(
        input_action_tokens=actions, condition_frame_indexes_action=plan.condition_frame_indexes_action,
        input_timestep=0.5, action_temporal_offset=0, action_start_frame_offset=plan.action_start_frame_offset,
        enable_fps_modulation=True, base_fps=24.0, action_fps=float(sample["conditioning_fps"]),
        base_temporal_compression_factor=4,
    )
    assert (video_tokens, action_tokens) == (2394, 16)
    assert builder.vision.mse_loss_indexes == list(range(798, 2394))
    assert not builder.action.mse_loss_indexes
    positions = torch.cat(builder.position_ids, dim=1)[0]
    torch.testing.assert_close(positions[:video_tokens:399][2:], positions[video_tokens:][3::4])


def test_inference_is_independent_from_truth_and_checks_shape():
    window = _window()

    class Sampler:
        def generate_samples_from_batch(self, batch, *, seed, num_steps, **kwargs):
            video = batch["video"][0]
            assert not video[:, 5:].count_nonzero()
            assert num_steps == 2 and kwargs == {"guidance": 1.0, "has_negative_prompt": False, "upsample_task": None}
            result = video.detach().float().div(127.5).sub(1).unsqueeze(0)
            noise = torch.randn(result[:, :, 5:].shape, generator=torch.Generator().manual_seed(seed[0]))
            result[:, :, 5:] = noise * 0.1 + batch["action"][0][:, 0].view(1, 1, 16, 1, 1)
            return {"vision": [result]}

        def decode(self, latent):
            return latent

    def draw(actions):
        return fd.predict(Sampler(), window.history, actions, restore=restore_video,
                          noise_seed=123, num_steps=2, **DATA_ARGS)

    expected = draw(window.actions)
    window.future[:] = 0
    torch.testing.assert_close(draw(window.actions), expected, rtol=0, atol=0)
    del window.future
    torch.testing.assert_close(draw(window.actions), expected, rtol=0, atol=0)
    assert expected.shape == (16, 29, 31)
    changed = window.actions.copy()
    changed[:, 0] = 0.5
    assert not torch.equal(draw(changed), expected)
    with pytest.raises(ValueError, match="5 grayscale"):
        fd.inference_batch(np.zeros((21, 29, 31), np.uint8), window.actions, **DATA_ARGS)
    with pytest.raises(ValueError, match="10-D actions"):
        fd.inference_batch(window.history, window.actions[:, :9], **DATA_ARGS)
    changed[:, 9] = 0.5
    with pytest.raises(ValueError, match="compatibility channel"):
        fd.inference_batch(window.history, changed, **DATA_ARGS)


def test_sampling_pairs_and_resumes_world_stream():
    class Source:
        read_training = staticmethod(int)

    def stream(rank, size, offset, steps, seed=901):
        windows = fd.ClinicalFDWindows(Source(), list(range(5)), int, seed=seed)
        windows.shard_rank = rank
        windows.shard_world_size = size
        windows.set_start_iteration(offset)
        return list(islice(windows, steps))

    sequential = stream(0, 1, 0, 20)
    rank0 = stream(0, 2, 0, 10)
    rank1 = stream(1, 2, 0, 10)
    assert sequential == [value for pair in zip(rank0, rank1) for value in pair]
    for start in range(0, 20, 5):
        assert sorted(sequential[start:start + 5]) == list(range(5))
    assert rank1[4:] == stream(1, 2, 4, 6)
    assert sequential != stream(0, 1, 0, 20, seed=902)


def test_synthetic_forward_backward_update_and_strict_dcp(tmp_path):
    from torch.distributed.checkpoint import load, save

    class TinyFD(torch.nn.Module):
        def __init__(self, action_dims=64):
            super().__init__()
            self.tokenizer = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)
            self.action2llm = torch.nn.Linear(action_dims, 1)

        def forward(self, sample):
            observed = sample["video"].float().div(255).mean(dim=(0, 2, 3)).unsqueeze(1)
            encoded = self.tokenizer(observed)
            velocity = self.action2llm(sample["action"])
            return (velocity - (encoded[:1] - encoded[5:])).square().mean()

    torch.manual_seed(410)
    sample = fd.training_sample(_window(), **DATA_ARGS)
    model = TinyFD()
    optimizer = torch.optim.SGD(model.action2llm.parameters(), lr=0.01)
    frozen = model.tokenizer.weight.detach().clone()
    before = model(sample)
    before.backward()
    assert model.tokenizer.weight.grad is None
    assert torch.isfinite(model.action2llm.weight.grad).all() and model.action2llm.weight.grad.norm() > 0
    optimizer.step()
    after = model(sample)
    assert after < before
    torch.testing.assert_close(model.tokenizer.weight, frozen, rtol=0, atol=0)
    save(model.state_dict(), checkpoint_id=tmp_path)
    assert checkpoint_evidence(model, tmp_path)["model_keys"] == 3
    reloaded = TinyFD()
    state = reloaded.state_dict()
    load(state, checkpoint_id=tmp_path)
    reloaded.load_state_dict(state, strict=True)
    torch.testing.assert_close(reloaded(sample), after, rtol=0, atol=0)
    with pytest.raises(ValueError, match="shape=.*action2llm.weight"):
        checkpoint_evidence(TinyFD(action_dims=63), tmp_path)


def test_approved_toml_pairs():
    import tomllib

    from cosmos_framework.configs.toml_config.sft_config import SFTExperimentConfig
    from cosmos_framework.configs.toml_config.toml_config_helper import build_hydra_overrides
    from examples.umift.clinical_us.training_config import build_toml

    for steps, probe in ((1000, False), (8, True)):
        a, b = [tomllib.loads(build_toml(variant, steps, probe=probe)) for variant in ("A", "B")]
        SFTExperimentConfig.model_validate(a)
        SFTExperimentConfig.model_validate(b)
        assert a["job"].pop("name") != b["job"].pop("name")
        assert a == b
        assert a["checkpoint"]["save_iter"] == (steps if probe else steps // 4)
        assert a["trainer"]["grad_accum_iter"] == 8
        assert "optimizer.lr_multipliers.action2llm=5.0" in build_hydra_overrides(a)
    with pytest.raises(ValueError, match="multiple of four"):
        build_toml("A", 1002)
