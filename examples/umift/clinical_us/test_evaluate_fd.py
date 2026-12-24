# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise the CLI with local synthetic takes and a CPU-only fake Cosmos backend."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys

import numpy as np
import pytest
import torch

from examples.umift.clinical_us import evaluate_fd as runner
from examples.umift.clinical_us.rollout import STATIC_ACTION


def _take(root, name, direction, count=37):
    take = root / name
    take.mkdir()
    frames = np.broadcast_to(np.arange(count, dtype=np.uint8)[:, None, None] + 100, (count, 4, 5)).copy()
    poses = np.repeat(np.eye(4)[None], count, axis=0)
    poses[:, 0, 3] = np.arange(count) * direction
    np.save(take / "frames.npy", frames)
    np.savez(
        take / "metadata.npz", time_s=np.arange(count) / 20, tracker_from_plane_mm=poses,
        valid=np.ones(count, dtype=bool),
    )


def _fixture(tmp_path, split):
    _take(tmp_path, "anonymous-a", 1)
    _take(tmp_path, "anonymous-b", -1)
    takes = ["anonymous-a", "anonymous-b"]
    windows = [{"take_id": take, "start": 0} for take in takes]
    spec = {
        "split": split, "root": str(tmp_path), "max_dt_s": 0.1,
        "selections": [{"take_id": name} for name in takes],
        "windows": windows,
        "action_stats": {"center": STATIC_ACTION, "scale": [1] * 10},
        "groups": {"anonymous-a": "private-group-a", "anonymous-b": "private-group-b"},
    }
    manifest = tmp_path / "roster.json"
    manifest.write_text(json.dumps(spec), encoding="utf-8")
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps({
        "split": split,
        "windows": windows,
        "long_cases": [{"take_id": name, "segment_start": 0, "percent": 0} for name in takes],
    }), encoding="utf-8")
    recipe = tmp_path / "recipe.toml"
    recipe.write_text("", encoding="utf-8")
    vae = tmp_path / "vae.pth"
    vae.write_bytes(b"stub")
    checkpoint, base = tmp_path / "checkpoint", tmp_path / "base"
    for model in (checkpoint, base):
        model.mkdir()
        (model / ".metadata").write_bytes(b"stub metadata")
    return [
        "--manifest", str(manifest), "--sft-toml", str(recipe), "--checkpoint", str(checkpoint),
        "--base-checkpoint", str(base), "--vae", str(vae), "--edge-hf-snapshot", str(tmp_path),
        "--fps", "20", "--domain-id", "1", "--pad-multiple", "32",
    ], cases, base


def _mock_cosmos(monkeypatch, *, perturb_reload=False, fail_static=False):
    from types import SimpleNamespace

    calls, loads = [], []
    initialized = []

    def init_script():
        assert not loads and not initialized
        initialized.append(True)

    monkeypatch.setitem(sys.modules, "cosmos_framework.inference.common.init", SimpleNamespace(init_script=init_script))

    class FakeCosmos:
        config = SimpleNamespace(rectified_flow_inference_config=SimpleNamespace(scheduler_type="unipc"))

        def __init__(self, offset):
            self.offset = offset

        def generate_samples_from_batch(self, batch, *, seed, num_steps, guidance, has_negative_prompt, upsample_task):
            video = batch["video"][0]
            action = batch["action"][0]
            assert video.shape == (3, 21, 32, 32)
            assert not torch.any(video[:, 5:])
            assert action.shape == (16, 64) and not torch.any(action[:, 10:])
            assert num_steps == 30 and guidance == 1 and not has_negative_prompt and upsample_task is None
            assert batch["conditioning_fps"].tolist() == [20]
            assert int(batch["domain_id"][0]) == 1
            calls.append((seed[0], action[0, 0].item()))
            if fail_static and not torch.any(action[:, 0]):
                raise RuntimeError("failed static branch")
            real_history = video[:, :5].float()
            now = real_history[:, -1:]
            future = now + torch.cumsum(action[:, 0], 0)[None, :, None, None] * 1000 + self.offset
            decoded = (torch.cat((real_history, future), dim=1).clamp(0, 255) / 127.5 - 1).unsqueeze(0)
            return {"vision": [decoded]}

        def decode(self, vision):
            return vision

    def load(toml, checkpoint):
        assert initialized == [True]
        loads.append(checkpoint.name)
        tokenizer = SimpleNamespace(vlm_config=SimpleNamespace(tokenizer="mock"))
        offset = int(perturb_reload and len(loads) > 1)
        return FakeCosmos(offset), SimpleNamespace(model=SimpleNamespace(config=tokenizer)), {"model_keys": 3}

    def tokenize(sample):
        return {**sample, "text_token_ids": torch.empty(0, dtype=torch.long)}

    monkeypatch.setattr(runner.fd_runtime, "load_model", load)
    monkeypatch.setattr(runner.fd_runtime, "make_tokenizer", lambda _: tokenize)
    for name in (
        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "WAN_VAE_PATH", "EDGE_HF_SNAPSHOT_PATH",
        "BASE_CHECKPOINT_PATH", "US_FD_MANIFEST", "US_FD_FPS", "US_FD_DOMAIN_ID",
        "US_FD_PAD_MULTIPLE", "US_FD_RESIZE_LONG_EDGE",
    ):
        monkeypatch.setenv(name, "original")
    return calls, loads


@pytest.mark.parametrize("perturb_reload", (False, True))
def test_probe_same_noise_and_reload_evidence(tmp_path, monkeypatch, capsys, perturb_reload):
    args, _, _ = _fixture(tmp_path, "train")
    calls, loads = _mock_cosmos(monkeypatch, perturb_reload=perturb_reload)
    from examples.umift.clinical_us.data import ClinicalUSData

    def prohibit_future(*args, **kwargs):
        pytest.fail("Single-window generation must not read true future pixels.")

    monkeypatch.setattr(ClinicalUSData, "read_training", prohibit_future)
    monkeypatch.setattr(sys, "argv", [
        "evaluate_fd", "probe", *args, "--window-index", "0", "--seed", "43",
        "--reload-atol-8bit", "0", "--min-action-mae-8bit", "0",
    ])
    assert runner.main() == int(perturb_reload)
    assert loads == ["checkpoint", "checkpoint"]
    np.testing.assert_allclose(calls, [(43, 0.001), (43, 0.0), (43, 0.001)])
    output = capsys.readouterr().out
    assert "anonymous-a" not in output and "private-group-a" not in output
    report = json.loads(output)
    assert report["steps"] == 30 and report["action_response_passed"]
    assert report["prediction_shape"] == [16, 4, 5]
    assert report["reload_passed"] == (not perturb_reload)
    assert report["action_mae_8bit"] == pytest.approx(8.5, abs=0.001)


def _benchmark_args(args, cases, mode):
    cli = [
        "evaluate_fd", mode, *args, "--split", "dev", "--cases", str(cases), "--seeds", "41", "44", "47",
        "--ring-px", "2", "--max-direction-cosine", "0", "--bootstrap-draws", "20", "--bootstrap-seed", "12",
        "--confidence", "0.95",
    ]
    if mode == "long":
        cli += ["--pad-dt-s", "0.05"]
    return cli


@pytest.mark.parametrize("mode", ("short", "long"))
def test_benchmark_real_adapter_and_serial_baseline(tmp_path, monkeypatch, capsys, mode):
    args, cases, base = _fixture(tmp_path, "dev")
    calls, loads = _mock_cosmos(monkeypatch)
    scores = tmp_path / "scores.jsonl.gz"
    monkeypatch.setattr(sys, "argv", _benchmark_args(args, cases, mode) + [
        "--score-file", str(scores),
        "--reference-checkpoint", str(base), "--base-cache-root", str(tmp_path),
    ])
    assert runner.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["noise_seeds"] == [41, 44, 47]
    assert result["complete"] and result["seed_evaluations"] == 6
    assert result["baseline_failures"] == 0
    assert result["patients"] == 2
    assert result["scores_sha256"] == hashlib.sha256(scores.read_bytes()).hexdigest()
    raw = gzip.decompress(scores.read_bytes())
    assert b"private-group-" not in raw and b"anonymous-" not in raw and bytes(tmp_path) not in raw
    rows = [json.loads(line) for line in raw.splitlines()]
    assert {(row["case"], row["seed"]) for row in rows} == {(i, s) for i in range(2) for s in (41, 44, 47)}
    assert all(row["score"]["patient_id"] == row["base_score"]["patient_id"] for row in rows)
    assert sum(len(row["score"]["frames"]) for row in rows) == result["coverage"]["expected_targets"]
    assert scores.stat().st_mode & 0o077 == 0
    assert loads == ["base", "checkpoint"]
    assert len(calls) == (24 if mode == "short" else 72)
    assert result["coverage"]["expected_targets"] == (96 if mode == "short" else 216)
    assert not list(tmp_path.glob("us-fd-reference-*"))
    assert result["paired_correct_vs"]["mismatch"]["paired_frames"] == result["coverage"]["expected_targets"]


@pytest.mark.parametrize("fail_static", (False, True))
def test_no_eligible_mismatch_preserves_coverage_and_other_errors(tmp_path, monkeypatch, capsys, fail_static):
    args, cases, _ = _fixture(tmp_path, "dev")
    roster = json.loads(cases.read_text())
    roster["long_cases"] = roster["long_cases"][:1]
    cases.write_text(json.dumps(roster))
    _mock_cosmos(monkeypatch, fail_static=fail_static)
    monkeypatch.setattr(sys, "argv", _benchmark_args(args, cases, "long"))
    assert runner.main() == int(fail_static)
    result = json.loads(capsys.readouterr().out)
    assert not result["complete"] and result["execution_complete"] == (not fail_static)
    assert result["missing_mismatch_runs"] == result["seed_evaluations"] == 3
    assert result["paired_correct_vs"]["mismatch"]["paired_frames"] == 0
    assert result["paired_correct_vs"]["static"]["paired_frames"] == (0 if fail_static else 108)


def test_split_and_case_rosters_fail_closed(tmp_path):
    args, cases, _ = _fixture(tmp_path, "dev")
    manifest = runner.Path(args[1])
    with pytest.raises(ValueError, match="split"):
        runner._get_manifest(manifest, "train")
    cases.write_text(json.dumps({"split": "dev", "windows": [{"take_id": "anonymous-a", "start": 1}]}))
    _, windows, groups = runner._get_manifest(manifest, "dev")
    with pytest.raises(ValueError, match="approved"):
        runner._cases(cases, "short", "dev", set(windows), groups)
    with pytest.raises(ValueError, match="distinct"):
        runner._validate_seeds([4, 4, 4])


def test_long_review_cli_keeps_selected_case_and_separates_seeds(tmp_path, monkeypatch, capsys):
    from contextlib import contextmanager

    from examples.umift.clinical_us import evaluation

    recordings = {}

    @contextmanager
    def record(path, *, output_root):
        assert output_root == tmp_path
        blocks = []
        yield blocks.append
        recordings[path.name] = [i for block in blocks for i in block.frame_indices]

    args, cases, _ = _fixture(tmp_path, "dev")
    _mock_cosmos(monkeypatch)
    monkeypatch.setattr(evaluation, "long_review", record)
    monkeypatch.setattr(sys, "argv", _benchmark_args(args, cases, "long") + [
        "--review-dir", str(tmp_path), "--review-case-index", "1",
    ])
    assert runner.main() == 0
    assert json.loads(capsys.readouterr().out)["complete"]
    assert recordings == {f"case-000001-seed-{seed}.mp4": list(range(37)) for seed in (41, 44, 47)}


def test_short_reuse_matches_fresh_three_seed_scores(tmp_path, monkeypatch, capsys):
    args, cases, _ = _fixture(tmp_path, "dev")
    scores = tmp_path / "first.jsonl.gz"
    report = tmp_path / "first.json"
    cli = _benchmark_args(args, cases, "short")
    start = cli.index("--seeds") + 1
    cli[start:start + 3] = ["42", "43", "44"]

    def run(command):
        calls, _ = _mock_cosmos(monkeypatch)
        monkeypatch.setattr(sys, "argv", command)
        assert runner.main() == 0
        return json.loads(capsys.readouterr().out), calls

    first, _ = run(cli[:start + 1] + cli[start + 3:] + ["--score-file", str(scores)])
    report.write_text(json.dumps(first))
    fresh, all_calls = run(cli)
    reuse = cli + ["--reuse-first-seed", str(report), str(scores)]
    merged, calls = run(reuse)
    assert merged.pop("reused_seeds") == [42] and fresh.pop("reused_seeds") == []
    assert merged == fresh
    assert calls == [call for call in all_calls if call[0] != 42] and len(calls) == 12

    with pytest.raises(ValueError, match="development checkpoint"):
        run(reuse + ["--use-labels"])
    with scores.open("ab") as stream:
        stream.write(b"bad")
    with pytest.raises(ValueError, match="digest mismatch"):
        run(reuse)
