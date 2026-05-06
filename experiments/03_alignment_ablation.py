from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import compute_aligned_umap_embedding, run_evolution_benchmark
from experiments.shared import (
    CACHE_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    ensure_dirs,
    count_attractors_dbscan,
    plot_compact_vector_field,
    plot_fitness_panel,
    save_results_csv,
    temporal_coherence,
)

logging.basicConfig(
    filename="errors.log",
    filemode="a",
    format="%(asctime)s %(levelname)s %(message)s",
    level=logging.ERROR,
)

LAMBDA_SWEEP = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
SEED = 42
BENCHMARK_NAME = "make_moons"
GRID_RES = 22


def cache_path() -> Path:
    return CACHE_DIR / "exp3_alignment_ablation.npz"


def get_cached_data(force_rerun: bool = False) -> dict | None:
    path = cache_path()
    if path.exists() and not force_rerun:
        try:
            data = np.load(path, allow_pickle=True)
            return {key: data[key] for key in data.files}
        except Exception:
            pass

    try:
        result = run_evolution_benchmark(
            benchmark_name=BENCHMARK_NAME,
            pop_size=50,
            n_generations=80,
            hidden_dim=16,
            mutation_rate=0.11,
            seed=SEED,
        )
    except Exception as exc:
        logging.error("Exp3 evolution failed: %s\n%s", exc, traceback.format_exc())
        return None

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        weights_by_gen=np.array(result.weights_by_gen, dtype=object),
        fitness_by_gen=np.array(result.fitness_by_gen, dtype=object),
    )
    return {"weights_by_gen": result.weights_by_gen, "fitness_by_gen": result.fitness_by_gen}


def build_figure(results: list[dict]) -> None:
    # Main grid: 3 rows (gen, fitness, vf) × 6 cols (lambda values)
    fig = plt.figure(figsize=(24, 9), dpi=150)
    gs = fig.add_gridspec(3, len(LAMBDA_SWEEP), hspace=0.30, wspace=0.30)

    row_labels = ["Generation", "Fitness", "Vector field"]
    for col, result in enumerate(results):
        lam = result["lambda_align"]
        emb_all = result["emb_all"]
        per_gen = result["per_gen"]
        fitness_concat = result["fitness_concat"]

        ax = fig.add_subplot(gs[0, col])
        ax.scatter(emb_all[:, 0], emb_all[:, 1],
                   c=np.repeat(np.arange(len(per_gen)), [len(x) for x in per_gen]),
                   cmap=plt.cm.turbo, s=8, alpha=0.8)
        ax.set_title(f"$\\lambda={lam}$", fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

        ax = fig.add_subplot(gs[1, col])
        plot_fitness_panel(ax, emb_all, fitness_concat)
        ax.set_xticks([])
        ax.set_yticks([])

        ax = fig.add_subplot(gs[2, col])
        plot_compact_vector_field(ax, per_gen, emb_all, grid_res=GRID_RES)
        ax.set_xticks([])
        ax.set_yticks([])

    for row, label in enumerate(row_labels):
        fig.add_subplot(gs[row, 0]).set_ylabel(label, fontsize=10)

    fig.tight_layout()
    fig_path = FIGURES_DIR / "exp3_alignment_ablation.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {fig_path}")

    # Standalone TC vs lambda chart
    fig2, ax2 = plt.subplots(figsize=(6, 4), dpi=150)
    x = [r["lambda_align"] for r in results]
    y = [r["temporal_coherence"] for r in results]
    ax2.plot(x, y, marker="o", color="#264653", linewidth=2, markersize=8)
    ax2.axvline(0.8, color="#e76f51", linestyle="--", linewidth=1.5, label="$\\lambda=0.8$ (selected)")
    ax2.set_xlabel("$\\lambda$", fontsize=13)
    ax2.set_ylabel("Temporal coherence (TC)", fontsize=12)
    ax2.set_xticks(x)
    ax2.set_ylim(-0.1, 1.05)
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.3, linestyle="--")
    fig2.tight_layout()
    fig2_path = FIGURES_DIR / "exp3_tc_curve.png"
    fig2.savefig(fig2_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print(f"Saved {fig2_path}")


def main(force_rerun: bool = False) -> None:
    ensure_dirs()
    data = get_cached_data(force_rerun=force_rerun)
    if data is None:
        print("Failed to obtain data for Exp 3")
        return

    weights_by_gen = list(data["weights_by_gen"])
    fitness_by_gen = list(data["fitness_by_gen"])
    fitness_concat = np.concatenate(fitness_by_gen)
    results = []

    for lam in tqdm(LAMBDA_SWEEP, desc="lambda sweep"):
        emb_all, gen_labels, per_gen = compute_aligned_umap_embedding(
            weights_by_gen,
            lambda_align=lam,
            random_state=SEED,
            pca_dims=None,
        )
        coherence = temporal_coherence(per_gen)
        attractors = count_attractors_dbscan(emb_all, min_samples=5)
        results.append(
            {
                "lambda_align": lam,
                "temporal_coherence": coherence,
                "attractor_count": attractors,
                "spread_1": float(np.std(emb_all[:, 0])),
                "spread_2": float(np.std(emb_all[:, 1])),
                "emb_all": emb_all,
                "per_gen": per_gen,
                "fitness_concat": fitness_concat,
            }
        )

    output_metrics = [
        {
            "lambda_align": r["lambda_align"],
            "temporal_coherence": r["temporal_coherence"],
            "attractor_count": r["attractor_count"],
            "spread_1": r["spread_1"],
            "spread_2": r["spread_2"],
        }
        for r in results
    ]
    save_results_csv(output_metrics, RESULTS_DIR / "exp3_alignment_coherence.csv")
    build_figure(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp 3: Alignment ablation")
    parser.add_argument("--force-rerun", action="store_true", help="Ignore cache and re-run")
    args = parser.parse_args()
    main(force_rerun=args.force_rerun)
