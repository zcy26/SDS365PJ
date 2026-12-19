#!/usr/bin/env python3
"""Train and test independent models at message-passing depths 2, 3, 5, and 7."""

import argparse
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import yaml


DEPTHS = (2, 3, 5, 7)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=DEPTHS, nargs="+", default=DEPTHS)
    args = parser.parse_args()
    depths = tuple(dict.fromkeys(args.depth))
    study_dir = Path(__file__).resolve().parent
    experiments_dir = study_dir.parents[1]
    source_dir = experiments_dir / "1.initial_test"
    train_template = yaml.safe_load((source_dir / "train_double_dqn.yaml").read_text())
    test_template = yaml.safe_load((source_dir / "test_policy.yaml").read_text())
    env = dict(os.environ)
    # The training entry point imports the project package from the checkout.
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(experiments_dir.parent), env.get("PYTHONPATH")))
    )

    for depth in depths:
        case_dir = study_dir / f"num_layers_{depth}"
        if case_dir.exists() and any(case_dir.iterdir()):
            parser.error(f"Run directory already contains files: {case_dir}")

    # Save all run configurations before training so the study uses one snapshot.
    for depth in depths:
        case_dir = study_dir / f"num_layers_{depth}"
        case_dir.mkdir(exist_ok=True)
        train_config = deepcopy(train_template)
        train_config["model_kwargs"]["num_layers"] = depth
        train_config["train_dir"] = "./"
        test_config = dict(test_template)
        test_config["checkpoint"] = Path(test_template["checkpoint"]).name
        test_config["ising_model"] = "ising_model.json"
        test_config["output"] = Path(test_template.get("output", "energy_history.png")).name
        for filename, config in (
            ("train_double_dqn.yaml", train_config),
            ("test_policy.yaml", test_config),
        ):
            (case_dir / filename).write_text(yaml.safe_dump(config, sort_keys=False))

    for depth in depths:
        case_dir = study_dir / f"num_layers_{depth}"
        for stage, entry_point in (("train", "train_double_dqn"), ("test", "test_policy")):
            log_path = case_dir / f"{stage}.log"
            print(f"Depth {depth}: starting {stage}; log {log_path}", flush=True)
            with log_path.open("w") as log:
                result = subprocess.run(
                    [sys.executable, "-B", str(experiments_dir / f"{entry_point}.py"), f"{entry_point}.yaml"],
                    cwd=case_dir, env=env, stdout=log, stderr=subprocess.STDOUT,
                )
            if result.returncode:
                raise SystemExit(f"Depth {depth}: {stage} failed; see {log_path}")
        print(f"Depth {depth}: training and test complete", flush=True)


if __name__ == "__main__":
    main()
