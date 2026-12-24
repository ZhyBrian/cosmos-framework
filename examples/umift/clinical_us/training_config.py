# SPDX-License-Identifier: OpenMDW-1.1

"""Build the approved paired US-1 recipe without embedding data or checkpoint paths."""

from __future__ import annotations


def build_toml(variant: str, steps: int, *, probe: bool = False) -> str:
    """Render a structured SFT TOML for A or B and a fixed update horizon."""
    if variant not in {"A", "B"}:
        raise ValueError("US-1 variant must be A or B")
    if type(steps) is not int or steps < 4 or steps % 4:
        raise ValueError("US-1 steps must be a positive multiple of four")
    warm_up = 100
    if probe:
        if not 8 <= steps <= 20:
            raise ValueError("US-1 probe must use 8–20 updates")
    elif steps <= warm_up:
        raise ValueError("formal US-1 steps must extend past the approved warmup")
    name = f"us1{variant.lower()}" + ("_probe" if probe else "")
    cycle = max(steps, warm_up + 1)
    return f'''[job]
task = "vfm"
experiment = "action_fd_clinical_us"
project = "cosmos3_clinical_us"
group = "action_sft"
name = "{name}"
wandb_mode = "disabled"

[model]
precision = "bfloat16"
joint_attn_implementation = "two_way"

[model.ema]
enabled = false

[model.parallelism]
data_parallel_shard_degree = 2
data_parallel_replicate_degree = 1

[model.activation_checkpointing]
mode = "selective"

[model.compile]
enabled = false

[optimizer]
betas = [0.9, 0.99]
eps = 1e-8
lr = 1e-5
weight_decay = 0.05

[optimizer.lr_multipliers]
action2llm = 5.0
llm2action = 5.0
action_modality_embed = 5.0

[scheduler]
cycle_lengths = [{cycle}]
f_max = [1.0]
f_min = [0.1]
f_start = [0.0]
warm_up_steps = [{warm_up}]

[trainer]
distributed_parallelism = "fsdp"
grad_accum_iter = 8
max_iter = {steps}
logging_iter = {1 if probe else 10}

[trainer.callbacks.compile_tokenizer]
enabled = false

[checkpoint]
load_path = "${{oc.env:BASE_CHECKPOINT_PATH}}"
save_iter = {steps if probe else steps // 4}
dcp_async_mode_enabled = false

[dataloader_train]
max_samples_per_batch = 1
'''
