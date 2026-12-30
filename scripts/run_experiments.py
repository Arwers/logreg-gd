#!/usr/bin/env python3
"""Run the report's experiment plan and combine the raw CSV files."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class Sweep:
    group: str
    backend: str
    seed: int
    batch_sizes: tuple
    samples: int = 16_384
    threads: int = 1
    ranks: int = 0
    block: int = 128

    @property
    def name(self):
        return (f"{self.group}_{self.backend}_s{self.seed}_n{self.samples}"
                f"_t{self.threads}_p{self.ranks}_b{self.block}")


def plan():
    for seed in (17, 29):
        yield Sweep("batch", "sequential", seed, (32, 128, 512))
        yield Sweep("batch", "openmp", seed, (32, 128, 512), threads=4)
        yield Sweep("batch", "mpi", seed, (32, 128, 512), ranks=4)
        yield Sweep("batch", "cuda", seed, (32, 128, 512))
        for workers in (1, 2, 4, 6):
            yield Sweep("scaling", "openmp", seed, (128,), threads=workers)
            yield Sweep("scaling", "mpi", seed, (128,), ranks=workers)
        for samples in (4096, 16_384, 65_536):
            for block in (64, 128, 256):
                yield Sweep("gpu", "cuda", seed, (128,), samples=samples, block=block)


def training_settings(sweep):
    return [
        "--backend", sweep.backend, "--seed", str(sweep.seed),
        "--n-samples", str(sweep.samples), "--n-features", "32", "--learning-rate", "0.1",
        "--epochs", "8", "--validation-accuracy-threshold", "0.85", "--no-early-stopping",
        "--threads", str(sweep.threads), "--cuda-block-size", str(sweep.block),
    ]


def launch(trainer, mpi, sweep, config_path, env, *, report_output=True):
    command = [trainer, "--config", str(config_path)]
    if sweep.ranks:
        command = [mpi, "-n", str(sweep.ranks), *command]
    start = perf_counter()
    subprocess.run(command, check=True, env=env,
                   stdout=None if report_output else subprocess.DEVNULL)
    return perf_counter() - start


def run_sweep(trainer, mpi, sweep, raw_dir, env):
    destination = raw_dir / sweep.name
    config_path = raw_dir / f"{sweep.name}.json"
    settings = [
        *training_settings(sweep),
        "--batch-sizes", ",".join(map(str, sweep.batch_sizes)),
        "--experiment-dir", str(destination), "--warmups", "1", "--repeats", "5",
    ]
    subprocess.run([trainer, "--save-config", str(config_path), *settings],
                   check=True, env=env, stdout=subprocess.DEVNULL)
    return destination, launch(trainer, mpi, sweep, config_path, env)


def measure_pipeline(trainer, mpi, records, raw_dir, output, env):
    with (output / "end_to_end.csv").open("w", newline="", encoding="utf-8") as raw, \
         (output / "end_to_end_summary.csv").open("w", newline="", encoding="utf-8") as summary:
        columns = ["experiment", "sweep", "backend", "seed", "n_samples", "n_features",
                   "batch_size", "threads", "mpi_ranks", "cuda_block_size"]
        rows = csv.writer(raw, lineterminator="\n")
        aggregates = csv.writer(summary, lineterminator="\n")
        rows.writerow([*columns, "repetition", "process_wall_seconds"])
        aggregates.writerow([*columns, "repeats", "median_process_wall_seconds",
                             "iqr_process_wall_seconds"])
        for sweep, _, _ in records:
            print(f"Measuring process wall time for {sweep.name}", flush=True)
            for batch in sweep.batch_sizes:
                root = raw_dir / "pipeline" / sweep.name / str(batch)
                root.mkdir(parents=True)
                config = root / "config.json"
                settings = [
                    *training_settings(sweep), "--batch-size", str(batch),
                    "--best-model", str(root / "best.json"), "--last-model", str(root / "last.json"),
                    "--history-csv", str(root / "history.csv"),
                    "--measurements-csv", str(root / "measurements.csv"),
                ]
                subprocess.run([trainer, "--save-config", str(config), *settings],
                               check=True, env=env, stdout=subprocess.DEVNULL)
                launch(trainer, mpi, sweep, config, env, report_output=False)
                times = [launch(trainer, mpi, sweep, config, env, report_output=False)
                         for _ in range(5)]
                identity = [sweep.group, sweep.name, sweep.backend, sweep.seed, sweep.samples,
                            32, batch, sweep.threads, sweep.ranks, sweep.block]
                for index, wall in enumerate(times, start=1):
                    rows.writerow([*identity, index, f"{wall:.9f}"])
                q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive")
                aggregates.writerow([*identity, len(times), f"{statistics.median(times):.9f}",
                                     f"{q3 - q1:.9f}"])


def gpu_info():
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return []
    result = subprocess.run(
        [executable, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True, capture_output=True, check=True,
    )
    return result.stdout.splitlines()


def write_combined(output, records):
    result_names = ("epochs.csv", "runs.csv", "summary.csv", "test_metrics.csv")
    prefixes = {
        "summary.csv": ["backend", "seed", "n_samples", "n_features", "threads",
                        "mpi_ranks", "cuda_block_size"],
    }
    for name in result_names:
        with (output / name).open("w", newline="", encoding="utf-8") as target:
            writer = None
            for sweep, destination, _ in records:
                with (destination / name).open(newline="", encoding="utf-8") as source:
                    reader = csv.DictReader(source)
                    if writer is None:
                        columns = ["experiment", "sweep", *prefixes.get(name, []), *reader.fieldnames]
                        writer = csv.DictWriter(target, fieldnames=columns, lineterminator="\n")
                        writer.writeheader()
                    for row in reader:
                        extra = {}
                        if name == "summary.csv":
                            extra = dict(backend=sweep.backend, seed=sweep.seed, n_samples=sweep.samples,
                                         n_features=32, threads=sweep.threads, mpi_ranks=sweep.ranks,
                                         cuda_block_size=sweep.block)
                        writer.writerow(dict(experiment=sweep.group, sweep=sweep.name, **extra, **row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--raw-dir", type=Path, required=True, help="new directory for individual sweeps")
    parser.add_argument("--output", type=Path, required=True, help="new directory for aggregate results")
    parser.add_argument("--build-info", default="", help="compiler, runtime, and measurement-machine details")
    args = parser.parse_args()
    mpi = shutil.which(args.mpiexec)
    if mpi is None:
        parser.error(f"MPI launcher not found: {args.mpiexec}")
    trainer = str(args.trainer.absolute())
    raw_dir = args.raw_dir.absolute()
    output = args.output.absolute()
    if raw_dir.exists() or output.exists():
        parser.error("both output directories must be new")
    raw_dir.mkdir(parents=True)
    output.mkdir(parents=True)

    env = dict(os.environ, OMP_DYNAMIC="FALSE")
    records = []
    for sweep in plan():
        print(f"Running {sweep.name}", flush=True)
        destination, wall = run_sweep(trainer, mpi, sweep, raw_dir, env)
        records.append((sweep, destination, wall))
    write_combined(output, records)
    measure_pipeline(trainer, mpi, records, raw_dir, output, env)

    with (output / "wall_time.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(["experiment", "sweep", "process_wall_seconds"])
        for sweep, _, wall in records:
            writer.writerow([sweep.group, sweep.name, f"{wall:.9f}"])
    manifest = {
        "environment": {
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "processor": platform.processor(),
            "gpus": gpu_info(),
            "build_info": args.build_info,
            "OMP_DYNAMIC": env["OMP_DYNAMIC"],
        },
        "sweeps": {
            sweep.name: json.loads((destination / "config.json").read_text(encoding="utf-8"))
            for sweep, destination, _ in records
        },
        "end_to_end": {
            "warmups": 1,
            "repeats": 5,
            "artifacts": ["best.json", "last.json", "history.csv", "measurements.csv"],
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
