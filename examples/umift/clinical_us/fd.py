# SPDX-License-Identifier: OpenMDW-1.1

"""Clinical ultrasound H5 forward dynamics on the fused Cosmos Edge recipe.

Training: torchrun ... -m examples.umift.clinical_us.fd --sft-toml=...
The TOML uses job.experiment=action_fd_clinical_us. The window manifest is
controlled input and is read only when the training loader is instantiated.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import IterableDataset

HISTORY_FRAMES = 5
FUTURE_FRAMES = 16
WINDOW_FRAMES = HISTORY_FRAMES + FUTURE_FRAMES
ACTION_DIM = 10
MAX_ACTION_DIM = 64
EXPERIMENT = "action_fd_clinical_us"
TRAINABLE_MODULES = (
    "moe_gen", "time_embedder", "vae2llm", "llm2vae", "action2llm", "llm2action", "action_modality_embed",
)


def _sample(
    video: torch.Tensor, actions: Any, *, fps: float, domain_id: int, tokenize: Callable | None,
) -> dict[str, Any]:
    from cosmos_framework.data.sequence_packing.common.sequence import SequencePlan

    if video.dtype != torch.uint8 or video.ndim != 4 or video.shape[:2] != (3, WINDOW_FRAMES):
        raise ValueError("FD video must be uint8 [3,21,H,W]")
    height, width = video.shape[-2:]
    if height <= 0 or width <= 0 or height % 32 or width % 32:
        raise ValueError("FD canvas dimensions must be positive multiples of 32")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("FD model FPS must be finite and positive")
    action = torch.as_tensor(actions, dtype=torch.float32, device=video.device)
    if action.shape != (FUTURE_FRAMES, ACTION_DIM) or not torch.isfinite(action).all():
        raise ValueError("FD expects 16 finite, already normalized 10-D actions")
    if torch.count_nonzero(action[:, 9]):
        raise ValueError("the action compatibility channel must remain zero")
    sample = {
        "video": video,
        "action": torch.nn.functional.pad(action, (0, MAX_ACTION_DIM - ACTION_DIM)),
        "raw_action_dim": torch.tensor(ACTION_DIM, dtype=torch.long, device=video.device),
        "mode": "forward_dynamics",
        "ai_caption": "",
        "image_size": torch.tensor([height, width, height, width], dtype=torch.float32, device=video.device),
        "conditioning_fps": torch.tensor(fps, dtype=torch.float32, device=video.device),
        "domain_id": torch.tensor(domain_id, dtype=torch.long, device=video.device),
        "sequence_plan": SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[0, 1],
            has_action=True,
            condition_frame_indexes_action=list(range(FUTURE_FRAMES)),
            action_start_frame_offset=HISTORY_FRAMES,
        ),
    }
    return tokenize(sample) if tokenize is not None else sample


def _video(frames: Any, count: int, prepare: Callable) -> tuple[torch.Tensor, Any]:
    if hasattr(frames, "flags") and not frames.flags.writeable:
        frames = frames.copy()
    frames = torch.as_tensor(frames)
    if frames.dtype != torch.uint8 or frames.ndim != 3 or frames.shape[0] != count:
        raise ValueError(f"FD requires {count} grayscale uint8 frames")
    return prepare(frames)


def training_sample(
    window: Any, *, prepare: Callable, fps: float, domain_id: int, tokenize: Callable | None = None,
) -> dict[str, Any]:
    """Adapt one US training window without carrying identifiers or labels into Cosmos."""
    history, layout = _video(window.history, HISTORY_FRAMES, prepare)
    future, future_layout = _video(window.future, FUTURE_FRAMES, prepare)
    if layout != future_layout:
        raise ValueError("history and future need identical spatial geometry")
    return _sample(torch.cat((history, future), dim=1), window.actions,
                   fps=fps, domain_id=domain_id, tokenize=tokenize)


def inference_batch(
    history: Any, actions: Any, *, prepare: Callable, fps: float, domain_id: int,
    tokenize: Callable | None = None,
) -> tuple[dict[str, Any], Any]:
    """Build the independent evaluator request from exactly five real frames and planned actions."""
    prefix, layout = _video(history, HISTORY_FRAMES, prepare)
    zeros = prefix.new_zeros((3, FUTURE_FRAMES, *prefix.shape[-2:]))
    sample = _sample(torch.cat((prefix, zeros), dim=1), actions, fps=fps,
                     domain_id=domain_id, tokenize=tokenize)
    batch = {key: [value] for key, value in sample.items()}
    batch["image_size"] = [sample["image_size"].unsqueeze(0)]
    batch["conditioning_fps"] = sample["conditioning_fps"].reshape(1)
    batch["fps"] = batch["conditioning_fps"].clone()
    batch["num_frames"] = torch.tensor([WINDOW_FRAMES], device=prefix.device)
    return batch, layout


@torch.no_grad()
def predict(
    model: Any, history: Any, actions: Any, *, prepare: Callable, restore: Callable,
    fps: float, domain_id: int, noise_seed: int, num_steps: int, tokenize: Callable | None = None,
) -> torch.Tensor:
    """Return the 16 predicted grayscale frames in the source geometry and [0,1]."""
    if num_steps < 1:
        raise ValueError("sampling steps must be positive")
    batch, layout = inference_batch(history, actions, prepare=prepare, fps=fps,
                                    domain_id=domain_id, tokenize=tokenize)
    result = model.generate_samples_from_batch(
        batch, seed=[noise_seed], num_steps=num_steps, guidance=1.0,
        has_negative_prompt=False, upsample_task=None,
    )
    vision = result.get("vision")
    if not isinstance(vision, list) or len(vision) != 1:
        raise ValueError("FD requires one vision output")
    decoded = model.decode(vision[0])
    expected = (1, 3, WINDOW_FRAMES, *batch["video"][0].shape[-2:])
    if decoded.shape != expected or not torch.isfinite(decoded).all():
        raise ValueError("FD decoder returned an invalid video")
    decoded = decoded[0, :, HISTORY_FRAMES:].float().clamp(-1, 1)
    return restore(decoded, layout)


class ClinicalFDWindows(IterableDataset):
    """Deterministic manifest order, rank striding, and exact microbatch offsets."""

    def __init__(self, source: Any, windows: Sequence, transform: Callable, *, seed: int) -> None:
        super().__init__()
        self.source = source
        self.windows = tuple(windows)
        if not self.windows or len(set(self.windows)) != len(self.windows):
            raise ValueError("FD manifest needs a non-empty, duplicate-free window list")
        self.transform = transform
        self.seed = seed
        self.shard_world_size = 1
        self.shard_rank = 0
        self.start_iteration = 0

    def __len__(self) -> int:
        return len(self.windows)

    def set_start_iteration(self, iteration: int) -> None:
        self.start_iteration = iteration

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("FD exact resume requires num_workers=0")
        index = self.shard_rank + self.start_iteration * self.shard_world_size
        epoch = -1
        order = []
        generator = torch.Generator()
        while True:
            next_epoch, offset = divmod(index, len(self.windows))
            if next_epoch != epoch:
                epoch = next_epoch
                generator.manual_seed(self.seed + epoch)
                order = torch.randperm(len(self.windows), generator=generator).tolist()
            window = self.source.read_training(self.windows[order[offset]])
            yield self.transform(window)
            index += self.shard_world_size


def load_manifest(path: str | Path) -> tuple[Any, tuple]:
    """Read approved training rows, fitted normalization and the explicit window order."""
    from examples.umift.clinical_us.data import ActionStats, ClinicalUSData, TakeSelection, WindowRef

    with Path(path).open(encoding="utf-8") as stream:
        spec = json.load(stream)
    rows = [TakeSelection(item["take_id"], item.get("normal_index_row")) for item in spec["selections"]]
    stats = ActionStats(**spec["action_stats"])
    source = ClinicalUSData(spec["root"], rows, max_dt_s=spec["max_dt_s"], action_stats=stats)
    windows = tuple(WindowRef(item["take_id"], item["start"]) for item in spec["windows"])
    return source, windows


def main() -> int:
    from cosmos_framework.scripts.train import main as train_main

    from examples.umift.clinical_us.fd_runtime import register_experiment

    register_experiment()
    return train_main()


if __name__ == "__main__":
    raise SystemExit(main())
