#!/usr/bin/env python3
"""Train and test independent models with five exploration schedules."""

import argparse
import csv
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


SCHEDULES = {
    "1_to_0.1": (1.0, 0.1),
    "0.5_to_0.1": (0.5, 0.1),
    "0.25_to_0.1": (0.25, 0.1),
    "0.1_to_0.1": (0.1, 0.1),
    "0_to_0": (0.0, 0.0),
}


def export_training_metrics(case_dir: Path) -> None:
    (event_file,) = case_dir.glob("events.out.tfevents.*")
    events = EventAccumulator(str(event_file), size_guidance={"scalars": 0}).Reload()
    tags = {
        "train_loss": "train/loss",
        "validation_loss": "validation/loss",
        "validation_mean_final_energy_gain": "validation/mean_final_energy_gain",
    }
    metrics = {column: {record.step: record.value for record in events.Scalars(tag)}
               for column, tag in tags.items()}
    with (case_dir / "training_metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["optimizer_step", *metrics])
        for step in sorted(metrics["train_loss"]):
            writer.writerow([step, *(values.get(step, "") for values in metrics.values())])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", choices=SCHEDULES, nargs="+", default=tuple(SCHEDULES))
    args = parser.parse_args()
    schedules = tuple(dict.fromkeys(args.schedule))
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

    for schedule in schedules:
        case_dir = study_dir / f"epsilon_{schedule}"
        if case_dir.exists() and any(case_dir.iterdir()):
            parser.error(f"Run directory already contains files: {case_dir}")

    # Save all run configurations before training so the study uses one snapshot.
    for schedule in schedules:
        case_dir = study_dir / f"epsilon_{schedule}"
        case_dir.mkdir(exist_ok=True)
        train_config = deepcopy(train_template)
        train_config["epsilon_init"], train_config["epsilon_final"] = SCHEDULES[schedule]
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

    for schedule in schedules:
        case_dir = study_dir / f"epsilon_{schedule}"
        for stage, entry_point in (("train", "train_double_dqn"), ("test", "test_policy")):
            log_path = case_dir / f"{stage}.log"
            print(f"Schedule {schedule}: starting {stage}; log {log_path}", flush=True)
            command = [sys.executable, "-B", str(experiments_dir / f"{entry_point}.py"), f"{entry_point}.yaml"]
            if stage == "test":
                command += ["--save-histories", "energy_histories.json"]
            with log_path.open("w") as log:
                result = subprocess.run(
                    command,
                    cwd=case_dir, env=env, stdout=log, stderr=subprocess.STDOUT,
                )
            if result.returncode:
                raise SystemExit(f"Schedule {schedule}: {stage} failed; see {log_path}")
            if stage == "train":
                export_training_metrics(case_dir)
        print(f"Schedule {schedule}: training and test complete", flush=True)


if __name__ == "__main__":
    main()
