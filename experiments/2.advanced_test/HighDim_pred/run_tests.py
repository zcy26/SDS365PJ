#!/usr/bin/env python3
"""Evaluate the frozen baseline on five lattice sizes, saving each test separately."""

import hashlib
import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import torch
import yaml


def main() -> None:
    output_dir = Path(__file__).resolve().parent
    project_dir = output_dir.parents[2]
    source_dir = project_dir / "experiments/1.initial_test"
    checkpoint_path = output_dir / "baseline_checkpoint.ckpt"
    base_config_path = output_dir / "test_policy_base.yaml"
    ising_path = output_dir / "ising_model.json"

    # Freeze inputs once so later baseline training cannot overwrite these weights.
    if not checkpoint_path.exists():
        checkpoint = torch.load(source_dir / "best_checkpoint.ckpt", map_location="cpu", weights_only=True)
        baseline = json.loads((project_dir / "report/baseline/provenance.json").read_text())
        if (checkpoint["period"], checkpoint["step"], checkpoint["validation_energy_gain"]) != (
            baseline["best_checkpoint_period"], baseline["best_checkpoint_step"],
            baseline["best_checkpoint_validation_energy_gain"],
        ):
            raise ValueError("The source checkpoint no longer matches the report's baseline weights")
        shutil.copy2(source_dir / "best_checkpoint.ckpt", checkpoint_path)
    if not base_config_path.exists():
        shutil.copy2(source_dir / "test_policy.yaml", base_config_path)
    if not ising_path.exists():
        shutil.copy2(source_dir / "ising_model.json", ising_path)

    base_config = yaml.safe_load(base_config_path.read_text())
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cases = [(8, 64), (12, 144), (16, 256), (20, 400), (24, 576)]
    manifest = {
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "checkpoint_period": checkpoint["period"],
        "checkpoint_step": checkpoint["step"],
        "num_samples": base_config.get("num_samples", 1),
        "lattice_seed": base_config["lattice_seed"],
        "cases": [{"size": size, "max_flip": budget} for size, budget in cases],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    for size, budget in cases:
        case_dir = output_dir / f"size_{size}_max_flip_{budget}"
        case_dir.mkdir(exist_ok=True)
        config = deepcopy(base_config)
        config["checkpoint"] = "../baseline_checkpoint.ckpt"
        config["ising_model"] = "../ising_model.json"
        config.setdefault("lattice_kwargs", {})["size"] = size
        config.setdefault("episode_kwargs", {})["max_flip"] = budget
        # Output is local to each case, including all enabled plot types.
        config["output"] = Path(base_config.get("output", "energy_history.png")).name
        (case_dir / "test_policy.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        log_path = case_dir / "test.log"
        print(f"Testing size={size}, max_flip={budget}; outputs: {case_dir}", flush=True)
        with log_path.open("w") as log:
            result = subprocess.run(
                [sys.executable, "-B", str(project_dir / "experiments/test_policy.py"), "test_policy.yaml"],
                cwd=case_dir, stdout=log, stderr=subprocess.STDOUT,
            )
        if result.returncode:
            raise RuntimeError(f"Test failed for size={size}; see {log_path}")
        print(f"Completed size={size}", flush=True)


if __name__ == "__main__":
    main()
