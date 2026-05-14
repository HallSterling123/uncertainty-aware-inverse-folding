"""Entropy comparison figures from ProteinMPNN ensemble vs single-structure predictions."""

import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

PROJECT_ROOT    = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PREDICTIONS_DIR = os.path.join(PROJECT_ROOT, "results", "predictions")
FIGURES_DIR     = os.path.join(PROJECT_ROOT, "results", "figures")

os.makedirs(FIGURES_DIR, exist_ok=True)

def load_all_results() -> pd.DataFrame:
    """
    Load all *_ensemble.csv files (they contain both entropy_single and
    entropy_ensemble columns).
    """
    pattern = os.path.join(PREDICTIONS_DIR, "*_ensemble.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"ERROR: No ensemble prediction CSVs found in {PREDICTIONS_DIR}")
        print("Run 04_perturb_and_run_mpnn.py first.")
        sys.exit(1)

    dfs = []
    for fp in files:
        pdb_id = os.path.basename(fp).replace("_ensemble.csv", "")
        df = pd.read_csv(fp)
        df["pdb_id"] = pdb_id
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(combined):,} residues from {len(files)} protein(s): "
          f"{[os.path.basename(f) for f in files]}")
    return combined

def add_bfactor_quartile(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'quartile' column (Q1=ordered, Q4=flexible) based on sigma rank."""
    df = df.copy()
    # Use rank-based percentile to handle clipped sigma values cleanly
    pct = df["sigma"].rank(pct=True)
    labels = ["Q1 (ordered)", "Q2", "Q3", "Q4 (flexible)"]
    df["quartile"] = pd.cut(
        pct, bins=[0, 0.25, 0.5, 0.75, 1.0],
        labels=labels, include_lowest=True
    )
    return df

def regression_line(x: np.ndarray, y: np.ndarray):
    slope, intercept, r, p, se = stats.linregress(x, y)
    return slope, intercept, r, p

def make_entropy_comparison_figure(df: pd.DataFrame, out_path: str):
    """
    Two-panel figure:
      Left  — scatter: σᵢ vs. entropy (ensemble blue, single orange)
      Right — violin: entropy by B-factor quartile
    """
    df = add_bfactor_quartile(df)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Entropy comparison: B-factor–guided ensemble vs. single-structure ProteinMPNN",
        fontsize=12, fontweight="bold", y=1.01
    )

    # ---- Panel A: scatter + regression ------------------------------------
    ax = axes[0]
    alpha = min(0.4, max(0.05, 500 / max(len(df), 1)))   # adaptive transparency

    ax.scatter(df["sigma"], df["entropy_single"],
               c="#E87722", s=6, alpha=alpha, label="Single structure", linewidths=0)
    ax.scatter(df["sigma"], df["entropy_ensemble"],
               c="#2166AC", s=6, alpha=alpha, label="Ensemble (K=50)", linewidths=0)

    # Regression lines
    x = df["sigma"].values
    for col, color, label in [
        ("entropy_single",   "#E87722", "Single"),
        ("entropy_ensemble", "#2166AC", "Ensemble"),
    ]:
        y = df[col].values
        slope, intercept, r, p = regression_line(x, y)
        x_line = np.linspace(x.min(), x.max(), 200)
        ax.plot(x_line, slope * x_line + intercept, color=color,
                linewidth=2, linestyle="-",
                label=f"{label}: slope={slope:.2f}, r={r:.2f} (p={p:.1e})")

    ax.set_xlabel("σᵢ (Å) — B-factor–derived displacement", fontsize=11)
    ax.set_ylabel("Shannon entropy (nats)", fontsize=11)
    ax.set_title("Panel A: Entropy vs. per-residue σ", fontsize=10)
    ax.legend(fontsize=9, loc="upper left")

    # Annotation of expected finding
    ax.text(0.97, 0.05,
            "Expected: ensemble slope > single slope\n"
            "at high-σ (flexible) residues",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, style="italic",
            bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="gray", alpha=0.85))

    # ---- Panel B: violin by quartile --------------------------------------
    ax2 = axes[1]
    plot_df = pd.melt(
        df[["quartile", "entropy_single", "entropy_ensemble"]],
        id_vars="quartile",
        value_vars=["entropy_single", "entropy_ensemble"],
        var_name="Method",
        value_name="Entropy"
    )
    plot_df["Method"] = plot_df["Method"].map({
        "entropy_single": "Single",
        "entropy_ensemble": "Ensemble"
    })

    palette = {"Single": "#E87722", "Ensemble": "#2166AC"}
    sns.violinplot(
        data=plot_df, x="quartile", y="Entropy", hue="Method",
        palette=palette, split=False, inner="quartile",
        ax=ax2, linewidth=0.8
    )
    ax2.set_xlabel("B-factor quartile (Q1 = ordered, Q4 = flexible)", fontsize=10)
    ax2.set_ylabel("Shannon entropy (nats)", fontsize=11)
    ax2.set_title("Panel B: Entropy by B-factor quartile", fontsize=10)
    ax2.legend(fontsize=9, title="Method")
    ax2.tick_params(axis="x", labelsize=8)

    # Per-quartile delta annotation
    categories = list(df["quartile"].cat.categories)
    for x_pos, q_label in enumerate(categories):
        sub = df[df["quartile"] == q_label]
        if len(sub) == 0:
            continue
        delta = sub["entropy_ensemble"].mean() - sub["entropy_single"].mean()
        ax2.text(x_pos, ax2.get_ylim()[1] * 0.98,
                 f"Δ={delta:+.2f}", ha="center", va="top", fontsize=8,
                 color="black")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved {out_path}")

def print_summary_stats(df: pd.DataFrame):
    """Print statistics useful for writing the Results section."""
    df = add_bfactor_quartile(df)
    
    print(f"Total residues analysed: {len(df):,}")
    print(f"Proteins: {df['pdb_id'].nunique()}")

    for col, label in [("entropy_single", "Single"), ("entropy_ensemble", "Ensemble")]:
        print(f"{label} entropy:")
        print(f"  Mean  = {df[col].mean():.3f} nats")
        print(f"  Median= {df[col].median():.3f} nats")
        print(f"  Std   = {df[col].std():.3f} nats")
    print("Δ entropy (ensemble − single) by quartile:")
    for q_label in df["quartile"].dropna().cat.categories:
        sub = df[df["quartile"] == q_label]
        delta = sub["entropy_ensemble"].mean() - sub["entropy_single"].mean()
        print(f"  {q_label}: Δ = {delta:+.3f} nats (n={len(sub):,})")
    # Slope comparison
    x = df["sigma"].values
    for col, label in [("entropy_single", "Single"), ("entropy_ensemble", "Ensemble")]:
        y = df[col].values
        slope, intercept, r, p = regression_line(x, y)
        print(f"{label} regression on σ: slope={slope:.3f}, r={r:.3f}, p={p:.2e}")

    # JSD placeholder (requires MSA data — add in future)
    print("\nNote: JSD vs. MSA not computed in this version (requires MSA data).")

def main():
    df = load_all_results()
    out_path = os.path.join(FIGURES_DIR, "entropy_comparison.png")
    make_entropy_comparison_figure(df, out_path)
    print_summary_stats(df)

if __name__ == "__main__":
    main()
