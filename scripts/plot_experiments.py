#!/usr/bin/env python3
"""Build the report figures and derived comparison tables from measured CSV files."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {"sequential": "#25354e", "openmp": "#006e70", "mpi": "#9f3c26", "cuda": "#633e97"}
BACKENDS = {"sequential": "Sekwencyjny", "openmp": "OpenMP", "mpi": "MPI lokalne", "cuda": "CUDA"}
STYLES = {17: "-", 29: "--"}
SEEDS = sorted(STYLES)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def by(rows, **criteria):
    return [row for row in rows if all(row[key] == str(value) for key, value in criteria.items())]


def line_labels(ax, x_label, y_label):
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(color="#e0e5eb", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, target, title):
    fig.suptitle(title, x=0.08, y=0.98, ha="left", fontsize=17, weight="bold", color="#25354e")
    fig.tight_layout(rect=(0.03, 0.06, 0.99, 0.92))
    fig.savefig(target, dpi=145, facecolor="white")
    plt.close(fig)


def plot_batch(summary, output):
    rows = by(summary, experiment="batch")
    fig, grid = plt.subplots(2, 2, figsize=(11.2, 7.5))
    axes = list(grid.flat)
    fields = [
        ("median_validation_accuracy", "Najlepsza validation accuracy (%)", 100.0),
        ("median_validation_loss", "Validation loss dla wybranego modelu", 1.0),
        ("median_full_epoch_seconds", "Pełny czas epoki (ms)", 1000.0),
        ("median_time_to_quality_seconds", "Czas do 85% validation accuracy (ms)", 1000.0),
    ]
    for ax, (field, label, factor) in zip(axes, fields):
        common_quality = ax in axes[:2] and all(
            math.isclose(float(row[field]), float(by(rows, backend="sequential",
                               seed=row["seed"], batch_size=row["batch_size"])[0][field]),
                         rel_tol=1e-10, abs_tol=1e-12)
            for row in rows
        )
        series_colors = {"sequential": "#25354e"} if common_quality else COLORS
        for backend, color in series_colors.items():
            for seed in SEEDS:
                series = sorted(by(rows, backend=backend, seed=seed), key=lambda r: int(r["batch_size"]))
                ax.plot([int(row["batch_size"]) for row in series],
                        [float(row[field]) * factor if row[field] else float("nan") for row in series],
                        STYLES[seed], color=color, marker="o", markersize=4,
                        label=BACKENDS[backend] if seed == SEEDS[0] else None)
        if common_quality:
            ax.set_title("Wspólny przebieg dla czterech backendów",
                         loc="left", fontsize=9, color="#475569")
        line_labels(ax, "Globalny rozmiar batcha", label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([32, 128, 512], labels=["32", "128", "512"])
    axes[0].axhline(85, color="#858b92", linewidth=0.85, linestyle=":")
    for ax in axes[2:]:
        ax.set_yscale("log")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=4, frameon=False, bbox_to_anchor=(0.5, 0.035))
    fig.text(0.5, 0.021, "Linia ciągła: seed 17. Linia przerywana: seed 29. Brak punktu: próg nieosiągnięty.",
             ha="center", color="#475569", fontsize=9)
    save(fig, output / "batch_comparison.png", "Rozmiar batcha, jakość i czas treningu")


def plot_scaling(summary, output):
    rows = by(summary, experiment="scaling")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7))
    derived = []
    for backend, rank_field in (("openmp", "threads"), ("mpi", "mpi_ranks")):
        for seed in SEEDS:
            series = sorted(by(rows, backend=backend, seed=seed), key=lambda r: int(r[rank_field]))
            workers = [int(row[rank_field]) for row in series]
            seconds = [float(row["median_full_epoch_seconds"]) for row in series]
            speed = [seconds[0] / time for time in seconds]
            efficiency = [ratio / p for ratio, p in zip(speed, workers)]
            for row, p, time, ratio, eff in zip(series, workers, seconds, speed, efficiency):
                derived.append(dict(backend=backend, seed=seed, workers=p, batch_size=row["batch_size"],
                                    n_samples=row["n_samples"], n_features=row["n_features"],
                                    median_full_epoch_seconds=time, iqr_full_epoch_seconds=row["iqr_full_epoch_seconds"],
                                    baseline_seconds=seconds[0], speedup=ratio, efficiency=eff))
            for ax, values in zip(axes, ([1000 * value for value in seconds], speed, efficiency)):
                ax.plot(workers, values, STYLES[seed], color=COLORS[backend], marker="o",
                        label=BACKENDS[backend] if seed == SEEDS[0] else None)
    for ax, label in zip(axes, ("Pełny czas epoki (ms)", "Przyspieszenie S(p)", "Efektywność E(p)")):
        line_labels(ax, "Liczba wątków lub procesów", label)
        ax.set_xticks([1, 2, 4, 6])
    axes[1].axhline(1, color="#858b92", linewidth=0.85, linestyle=":")
    axes[2].axhline(1, color="#858b92", linewidth=0.85, linestyle=":")
    for ax in axes[1:]:
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, frameon=False, bbox_to_anchor=(0.5, 0.035))
    fig.text(0.5, 0.018, "16 384 rekordy, 32 cechy, globalny batch 128. Linia ciągła: seed 17. Przerywana: seed 29.",
             ha="center", color="#475569", fontsize=9)
    save(fig, output / "cpu_scaling.png", "Skalowanie OpenMP i lokalnego MPI")
    write_csv(output / "cpu_scaling.csv", derived)


def plot_gpu(summary, raw, output):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7))
    rows = by(summary, experiment="gpu", backend="cuda")
    derived = []
    for block, color in {64: "#006e70", 128: "#633e97", 256: "#9f3c26"}.items():
        for seed in SEEDS:
            series = sorted(by(rows, seed=seed, cuda_block_size=block), key=lambda r: int(r["n_samples"]))
            training_rows = [int(by(raw, sweep=row["sweep"])[0]["train_rows"]) for row in series]
            count = [int(row["n_samples"]) for row in series]
            core = [float(row["median_core_seconds"]) for row in series]
            full = [float(row["median_full_epoch_seconds"]) for row in series]
            core_throughput = [n / time for n, time in zip(training_rows, core)]
            full_throughput = [n / time for n, time in zip(training_rows, full)]
            for row, n, training, kernel, complete, kt, ft in zip(
                    series, count, training_rows, core, full, core_throughput, full_throughput):
                derived.append(dict(seed=seed, n_samples=n, train_rows=training, block_size=block,
                                    batch_size=row["batch_size"], median_core_seconds=kernel,
                                    median_full_epoch_seconds=complete, core_rows_per_second=kt,
                                    full_rows_per_second=ft))
            values = ([ms * 1000 for ms in full],
                      [rate / 1e6 for rate in core_throughput], [rate / 1e6 for rate in full_throughput])
            for ax, y in zip(axes, values):
                ax.plot(count, y, STYLES[seed], color=color, marker="o",
                        label=f"Blok {block}" if seed == SEEDS[0] else None)
    for ax, label in zip(axes, ("Pełny czas epoki (ms)", "Rdzeń (mln rekordów train/s)",
                                "Pełna epoka (mln rekordów train/s)")):
        line_labels(ax, "Liczba rekordów generatora", label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([4096, 16384, 65536], labels=["4096", "16 384", "65 536"])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False, bbox_to_anchor=(0.5, 0.035))
    fig.text(0.5, 0.018, "32 cechy, globalny batch 128. Linia ciągła: seed 17. Przerywana: seed 29.",
             ha="center", color="#475569", fontsize=9)
    save(fig, output / "gpu_configuration.png", "Rozmiar danych i konfiguracja bloków CUDA")
    write_csv(output / "gpu_throughput.csv", derived)

    comparisons = []
    for cuda in by(summary, experiment="batch", backend="cuda"):
        reference = by(summary, experiment="batch", backend="sequential",
                       seed=cuda["seed"], batch_size=cuda["batch_size"])[0]
        cpu_seconds = float(reference["median_full_epoch_seconds"])
        gpu_seconds = float(cuda["median_full_epoch_seconds"])
        comparisons.append(dict(seed=cuda["seed"], n_samples=cuda["n_samples"],
                                batch_size=cuda["batch_size"], cuda_block_size=cuda["cuda_block_size"],
                                reference="sequential", reference_full_epoch_seconds=cpu_seconds,
                                cuda_full_epoch_seconds=gpu_seconds, speedup=cpu_seconds / gpu_seconds,
                                reference_validation_accuracy=reference["median_validation_accuracy"],
                                cuda_validation_accuracy=cuda["median_validation_accuracy"]))
    write_csv(output / "gpu_vs_sequential.csv", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelpad": 7})
    summary = read_csv(args.results / "summary.csv")
    raw = read_csv(args.results / "runs.csv")
    plot_batch(summary, args.results)
    plot_scaling(summary, args.results)
    plot_gpu(summary, raw, args.results)


if __name__ == "__main__":
    main()
