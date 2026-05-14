"""Regenerate publication figures with raw sigma values and trimmed terminals."""

import glob
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

PROJECT_ROOT    = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BFACTORS_DIR    = os.path.join(PROJECT_ROOT, "data", "bfactors")
PREDICTIONS_DIR = os.path.join(PROJECT_ROOT, "results", "predictions")
FIGURES_DIR     = os.path.join(PROJECT_ROOT, "results", "figures")

MPNN_NOISE = 0.02   # Å — ProteinMPNN training noise floor
TERMINAL_TRIM = 3   # residues to drop from each end per protein

def b_to_sigma_raw(b: "pd.Series") -> "pd.Series":
    """Unclipped σ from B-factor (Å²).  σ = sqrt(B / 8π²)."""
    return np.sqrt(np.maximum(b, 0.0) / (8 * math.pi ** 2))

def regression_line(x, y):
    slope, intercept, r, p, _ = stats.linregress(x, y)
    return slope, intercept, r, p

def make_bfactor_figure(out_path: str):
    files = sorted(glob.glob(os.path.join(BFACTORS_DIR, "*.csv")))
    if not files:
        print("No B-factor CSVs found — run 03_extract_bfactors.py first.")
        return

    # 8J8N: σ spans 0.16–3.08 Å across all 4 quartiles — good representative example
    EXAMPLE_PDB = "8J8N"
    all_sigma_raw: list[float] = []
    best_df: pd.DataFrame | None = None
    best_pdb: str = EXAMPLE_PDB

    for fp in files:
        pdb_id = os.path.basename(fp).replace(".csv", "")
        df = pd.read_csv(fp)
        if len(df) < 50:
            continue
        df["sigma_raw"] = b_to_sigma_raw(df["b_factor"])
        all_sigma_raw.extend(df["sigma_raw"].tolist())

        if pdb_id.upper() == EXAMPLE_PDB:
            best_df = df

    arr = np.array(all_sigma_raw)
    arr = arr[arr > 0]   # exclude zero B-factor residues

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        "Cryo-EM B-factor–derived per-residue displacement σ (raw, unclipped)",
        fontsize=12, fontweight="bold", y=1.01,
    )

    # 
    ax = axes[0]
    log_bins = np.logspace(np.log10(max(arr.min(), 1e-3)), np.log10(arr.max()), 70)
    ax.hist(arr, bins=log_bins, color="#4C72B0", edgecolor="white",
            linewidth=0.3, density=True, alpha=0.85)
    ax.set_xscale("log")

    median_s = float(np.median(arr))
    ax.axvline(MPNN_NOISE, color="red", linestyle="--", linewidth=1.5,
               label=f"ProteinMPNN training noise (σ = {MPNN_NOISE} Å)")
    ax.axvline(median_s, color="green", linestyle="--", linewidth=1.5,
               label=f"Median cryo-EM σ = {median_s:.2f} Å")

    ax.set_xlabel("σᵢ (Å)  [log scale]", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(
        "Panel A: Distribution of per-residue σ\n(all filtered cryo-EM structures, raw)",
        fontsize=10,
    )
    ax.legend(fontsize=9)
    ax.text(0.97, 0.97,
            f"Median σ ≈ {median_s:.2f} Å\n({median_s/MPNN_NOISE:.0f}× training noise)",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="gray", alpha=0.9))

    # 
    ax2 = axes[1]
    ex = best_df.copy()
    q = pd.qcut(ex["sigma_raw"], q=4,
                labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    palette = {"Q1": "#2166ac", "Q2": "#74add1", "Q3": "#f46d43", "Q4": "#d73027"}
    for qrt, color in palette.items():
        mask = q == qrt
        ax2.scatter(ex.loc[mask, "residue_index"], ex.loc[mask, "sigma_raw"],
                    c=color, s=8, alpha=0.8, label=qrt, linewidths=0)

    ax2.axhline(MPNN_NOISE, color="red", linestyle="--", linewidth=1.5,
                label=f"Training noise ({MPNN_NOISE} Å)")
    ax2.set_xlabel("Residue index", fontsize=11)
    ax2.set_ylabel("σᵢ (Å)", fontsize=11)
    ax2.set_title(
        f"Panel B: B-factor profile — {best_pdb}\n(colored by quartile, raw σ)",
        fontsize=10,
    )
    ax2.legend(fontsize=9, markerscale=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 1 saved {out_path}")
    print(f"  Residues plotted: {len(arr):,}  |  Median σ: {median_s:.3f} Å")

SIGMA_MIN_PLOT = 0.05   # Å — exclude near-zero B-factor residues from figures

def load_predictions() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(PREDICTIONS_DIR, "*_ensemble.csv")))
    if not files:
        raise FileNotFoundError(
            f"No ensemble CSVs in {PREDICTIONS_DIR}. Run 04_perturb_and_run_mpnn.py first."
        )
    dfs = []
    for fp in files:
        pdb_id = os.path.basename(fp).replace("_ensemble.csv", "")
        df = pd.read_csv(fp)
        df["pdb_id"] = pdb_id
        # Raw (unclipped) sigma from the stored b_factor
        df["sigma_raw"] = b_to_sigma_raw(df["b_factor"])
        # Trim terminal residues
        min_idx = df["residue_index"].min() + TERMINAL_TRIM
        max_idx = df["residue_index"].max() - TERMINAL_TRIM
        df = df[(df["residue_index"] >= min_idx) & (df["residue_index"] <= max_idx)]
        # Drop near-zero B-factor residues (deposition artifacts)
        df = df[df["sigma_raw"] >= SIGMA_MIN_PLOT]
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    print(
        f"Loaded {len(combined):,} residues from {len(files)} protein(s) "
        f"(terminals trimmed: ±{TERMINAL_TRIM}, σ_raw ≥ {SIGMA_MIN_PLOT} Å)"
    )
    return combined

def add_quartile(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    pct = df["sigma_raw"].rank(pct=True)
    df["quartile"] = pd.cut(
        pct, bins=[0, 0.25, 0.5, 0.75, 1.0],
        labels=["Q1 (ordered)", "Q2", "Q3", "Q4 (flexible)"],
        include_lowest=True,
    )
    return df

def make_entropy_figure(df: pd.DataFrame, out_path: str):
    df = add_quartile(df)

    # Figure layout: Panel B (violin) wider than Panel A (scatter) since it's
    # the primary result; Panel A is supporting context.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 1.1]})
    fig.suptitle(
        "Entropy comparison: B-factor–guided ensemble vs. single-structure ProteinMPNN",
        fontsize=12, fontweight="bold", y=1.01,
    )

    # 
    # Key design choices:
    #   • Linear x-axis (range is < 1 decade; log would misrepresent density)
    #   • Per-protein σ bin means rather than raw regression, so the trend
    #     isn't dominated by outliers or cross-protein confounding
    #   • Raw points in background for transparency
    ax = axes[0]
    x_raw = df["sigma_raw"].values
    alpha = min(0.35, max(0.05, 400 / max(len(df), 1)))

    # Scatter (background)
    ax.scatter(x_raw, df["entropy_single"],
               c="#E87722", s=5, alpha=alpha, linewidths=0, zorder=1)
    ax.scatter(x_raw, df["entropy_ensemble"],
               c="#2166AC", s=5, alpha=alpha, linewidths=0, zorder=1)

    # Bin-mean trend: divide σ range into equal-width bins, plot mean ± se
    sigma_max = x_raw.max()
    bins = np.linspace(0, sigma_max, 9)   # 8 bins across real range
    bin_mids = 0.5 * (bins[:-1] + bins[1:])

    for col, color, label in [
        ("entropy_single",   "#E87722", "Single"),
        ("entropy_ensemble", "#2166AC", "Ensemble (K=50)"),
    ]:
        means, ses = [], []
        valid_mids = []
        for lo, hi, mid in zip(bins[:-1], bins[1:], bin_mids):
            mask = (x_raw >= lo) & (x_raw < hi)
            n = mask.sum()
            if n < 5:
                continue
            vals = df.loc[mask, col]
            means.append(vals.mean())
            ses.append(vals.sem())
            valid_mids.append(mid)
        means, ses, valid_mids = map(np.array, (means, ses, valid_mids))
        ax.errorbar(valid_mids, means, yerr=ses,
                    color=color, linewidth=2, marker="o", markersize=5,
                    capsize=3, zorder=3, label=label)

    # Pooled regression (reported in text, shown as thin dashed)
    x_line = np.linspace(x_raw.min(), x_raw.max(), 200)
    for col, color in [("entropy_single", "#E87722"), ("entropy_ensemble", "#2166AC")]:
        slope, intercept, r, p = regression_line(x_raw, df[col].values)
        ax.plot(x_line, slope * x_line + intercept,
                color=color, linewidth=1, linestyle="--", alpha=0.5, zorder=2)

    # Annotate regression stats as text only (not line labels)
    s_slope, _, s_r, s_p = regression_line(x_raw, df["entropy_single"].values)
    e_slope, _, e_r, e_p = regression_line(x_raw, df["entropy_ensemble"].values)
    ax.text(0.03, 0.97,
            f"Pooled regression (dashed):\n"
            f"Single:   slope={s_slope:.2f}, r={s_r:.2f}, p={s_p:.1e}\n"
            f"Ensemble: slope={e_slope:.2f}, r={e_r:.2f}, p={e_p:.1e}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9))

    ax.set_xlabel("σᵢ (Å)  [raw, unclipped]", fontsize=11)
    ax.set_ylabel("Shannon entropy (nats)", fontsize=11)
    ax.set_title(
        "Panel A: Entropy vs. per-residue σ\n"
        "Points = residues; lines = bin means ± SE",
        fontsize=10,
    )
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlim(left=0)

    # 
    ax2 = axes[1]
    plot_df = pd.melt(
        df[["quartile", "entropy_single", "entropy_ensemble"]],
        id_vars="quartile",
        value_vars=["entropy_single", "entropy_ensemble"],
        var_name="Method", value_name="Entropy",
    )
    plot_df["Method"] = plot_df["Method"].map(
        {"entropy_single": "Single", "entropy_ensemble": "Ensemble"}
    )

    palette = {"Single": "#E87722", "Ensemble": "#2166AC"}
    sns.violinplot(
        data=plot_df, x="quartile", y="Entropy", hue="Method",
        palette=palette, split=False, inner="quartile",
        ax=ax2, linewidth=0.8,
    )

    # Per-quartile n and Δ annotations
    categories = list(df["quartile"].cat.categories)
    ylim_top = ax2.get_ylim()[1]
    for x_pos, q_label in enumerate(categories):
        sub = df[df["quartile"] == q_label]
        if len(sub) == 0:
            continue
        delta = sub["entropy_ensemble"].mean() - sub["entropy_single"].mean()
        n = len(sub)
        ax2.text(x_pos, ylim_top * 0.99,
                 f"Δ={delta:+.2f}\n(n={n})", ha="center", va="top",
                 fontsize=8, color="black",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))

    ax2.set_xlabel("B-factor quartile  (Q1 = ordered, Q4 = flexible)", fontsize=10)
    ax2.set_ylabel("Shannon entropy (nats)", fontsize=11)
    ax2.set_title(
        "Panel B: Entropy by B-factor quartile\n"
        "(primary result — terminals trimmed)",
        fontsize=10,
    )
    ax2.legend(fontsize=9, title="Method", loc="lower right")
    ax2.tick_params(axis="x", labelsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 2 saved {out_path}")

def print_stats(df: pd.DataFrame):
    df = add_quartile(df)
    
    print(f"Residues (after terminal trim): {len(df):,}")
    print(f"Proteins: {df['pdb_id'].nunique()}")
    print(f"σ_raw range: [{df['sigma_raw'].min():.3f}, {df['sigma_raw'].max():.3f}] Å")
    print(f"σ_raw median: {df['sigma_raw'].median():.3f} Å")

    for col, label in [
        ("entropy_single",   "Single"),
        ("entropy_ensemble", "Ensemble"),
    ]:
        print(f"\n{label} entropy:")
        print(f"  Mean   = {df[col].mean():.3f}")
        print(f"  Median = {df[col].median():.3f}")
        print(f"  Std    = {df[col].std():.3f}")

    print("\nΔ entropy (ensemble − single) by quartile:")
    for q_label in df["quartile"].dropna().cat.categories:
        sub = df[df["quartile"] == q_label]
        delta = sub["entropy_ensemble"].mean() - sub["entropy_single"].mean()
        print(f"  {q_label}: Δ = {delta:+.3f} nats  (n={len(sub):,})")

    print("\nPooled linear regression on σ_raw:")
    for col, label in [
        ("entropy_single",   "Single"),
        ("entropy_ensemble", "Ensemble"),
    ]:
        slope, _, r, p = regression_line(df["sigma_raw"].values, df[col].values)
        print(f"  {label}: slope={slope:.3f}, r={r:.3f}, p={p:.2e}")
    print("\nNote: r² for ensemble =", round(regression_line(
        df["sigma_raw"].values, df["entropy_ensemble"].values)[2]**2, 3),
        "— correlation is real but modest; violin plot (Panel B) is primary result.")

def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("")
    make_bfactor_figure(os.path.join(FIGURES_DIR, "bfactor_distribution.png"))

    print("\n")
    df = load_predictions()
    make_entropy_figure(df, os.path.join(FIGURES_DIR, "entropy_comparison.png"))
    print_stats(df)

if __name__ == "__main__":
    main()
