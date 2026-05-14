"""Extract per-residue Cα B-factors and plot their distribution.

Output: data/bfactors/*.csv, results/figures/bfactor_distribution.png
"""

import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Bio.PDB import MMCIFParser
from tqdm import tqdm

DATA_DIR       = os.path.join(os.path.dirname(__file__), "..", "data")
PAIRS_TSV      = os.path.join(DATA_DIR, "pairs_filtered.tsv")
STRUCTURES_DIR = os.path.join(DATA_DIR, "structures")
BFACTORS_DIR   = os.path.join(DATA_DIR, "bfactors")
FIGURES_DIR    = os.path.join(os.path.dirname(__file__), "..", "results", "figures")

SIGMA_MIN = 0.02   # Å  — ProteinMPNN training noise floor
SIGMA_MAX = 1.5    # Å  — avoid degenerate perturbations

os.makedirs(BFACTORS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Extraction

def b_to_sigma(b: float) -> float:
    """Convert B-factor (Å²) to isotropic displacement σ (Å)."""
    return math.sqrt(max(b, 0.0) / (8 * math.pi ** 2))

def extract_bfactors(pdb_id: str, chain_id: str) -> pd.DataFrame | None:
    """
    Parse structure, return DataFrame with columns:
      residue_index, residue_name, b_factor, sigma
    """
    cif_path = os.path.join(STRUCTURES_DIR, f"{pdb_id.upper()}.cif")
    if not os.path.exists(cif_path):
        print(f"  WARN: {cif_path} not found, skipping {pdb_id}")
        return None

    parser = MMCIFParser(QUIET=True)
    try:
        structure = parser.get_structure(pdb_id, cif_path)
    except Exception as e:
        print(f"  WARN: could not parse {pdb_id}: {e}")
        return None

    model = structure[0]

    # Find the chain (try requested, then first available)
    target_chain = None
    for ch in model.get_chains():
        if ch.id == chain_id:
            target_chain = ch
            break
    if target_chain is None:
        chains = list(model.get_chains())
        if not chains:
            return None
        target_chain = chains[0]

    rows = []
    idx = 1
    for residue in target_chain.get_residues():
        if residue.id[0] != " ":   # skip HETATM / water
            continue
        if "CA" not in residue:
            continue
        bf = residue["CA"].get_bfactor()
        sigma = np.clip(b_to_sigma(bf), SIGMA_MIN, SIGMA_MAX)
        rows.append({
            "residue_index": idx,
            "residue_name": residue.get_resname(),
            "b_factor": bf,
            "sigma": sigma,
        })
        idx += 1

    if not rows:
        return None
    return pd.DataFrame(rows)

# Plotting

def make_bfactor_figure(all_sigmas: list[float], example_df: pd.DataFrame,
                         example_id: str, out_path: str):
    """
    Two-panel figure:
      Panel A — histogram of all per-residue σ values
      Panel B — σ profile for one representative protein
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        "Cryo-EM B-factor–derived per-residue displacement σ",
        fontsize=13, fontweight="bold", y=1.01
    )

    # ---- Panel A: global histogram ----------------------------------------
    ax = axes[0]
    arr = np.array(all_sigmas)
    ax.hist(arr, bins=80, color="#4C72B0", edgecolor="white", linewidth=0.3,
            density=True, alpha=0.85)
    median_sigma = float(np.median(arr))
    ax.axvline(SIGMA_MIN, color="red", linestyle="--", linewidth=1.5,
               label=f"ProteinMPNN training noise\n(σ = {SIGMA_MIN} Å)")
    ax.axvline(median_sigma, color="green", linestyle="--", linewidth=1.5,
               label=f"Median cryo-EM σ = {median_sigma:.2f} Å")
    ax.set_xlabel("σᵢ (Å)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Panel A: Distribution of per-residue σ\n(all filtered cryo-EM structures)",
                 fontsize=10)
    ax.legend(fontsize=9)
    ax.text(0.97, 0.97,
            f"Median σ ≈ {median_sigma:.2f} Å\n"
            f"({median_sigma / SIGMA_MIN:.0f}× training noise)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                                   ec="gray", alpha=0.9))

    # ---- Panel B: profile for representative protein ----------------------
    ax2 = axes[1]
    q = pd.qcut(example_df["sigma"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])
    palette = {"Q1": "#2166ac", "Q2": "#74add1", "Q3": "#f46d43", "Q4": "#d73027"}
    for quartile, color in palette.items():
        mask = q == quartile
        ax2.scatter(
            example_df.loc[mask, "residue_index"],
            example_df.loc[mask, "sigma"],
            c=color, s=8, alpha=0.8, label=quartile, linewidths=0
        )
    ax2.axhline(SIGMA_MIN, color="red", linestyle="--", linewidth=1.5,
                label=f"Training noise ({SIGMA_MIN} Å)")
    ax2.set_xlabel("Residue index", fontsize=11)
    ax2.set_ylabel("σᵢ (Å)", fontsize=11)
    ax2.set_title(f"Panel B: B-factor profile — {example_id}\n(colored by quartile)",
                  fontsize=10)
    ax2.legend(fontsize=9, markerscale=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved {out_path}")

# Main

def main():
    if not os.path.exists(PAIRS_TSV):
        print(f"ERROR: {PAIRS_TSV} not found. Run 01 and 02 first.")
        sys.exit(1)

    df_pairs = pd.read_csv(PAIRS_TSV, sep="\t")
    em_ids = df_pairs[["em_pdb_id", "em_chain"]].drop_duplicates()
    print(f"Processing {len(em_ids)} unique cryo-EM entries...")

    all_sigmas: list[float] = []
    example_df: pd.DataFrame | None = None
    example_id: str = ""
    best_range = 0.0   # pick the protein with widest sigma range as example

    for _, row in tqdm(em_ids.iterrows(), total=len(em_ids)):
        pdb_id = str(row["em_pdb_id"])
        chain_id = str(row["em_chain"])

        bf_df = extract_bfactors(pdb_id, chain_id)
        if bf_df is None:
            continue

        # Save per-protein CSV
        out_csv = os.path.join(BFACTORS_DIR, f"{pdb_id.upper()}.csv")
        bf_df.to_csv(out_csv, index=False)

        all_sigmas.extend(bf_df["sigma"].tolist())

        # Track best example (widest dynamic range)
        sigma_range = float(bf_df["sigma"].max() - bf_df["sigma"].min())
        if sigma_range > best_range and len(bf_df) >= 50:
            best_range = sigma_range
            example_df = bf_df
            example_id = pdb_id.upper()

    print(f"\nExtracted B-factors for {len(em_ids)} entries")
    print(f"  Total residues with valid σ: {len(all_sigmas):,}")

    if not all_sigmas:
        print("ERROR: No B-factors extracted.")
        sys.exit(1)

    arr = np.array(all_sigmas)
    print(f"\n  σ statistics:")
    print(f"Median: {np.median(arr):.3f} Å")
    print(f"Mean:   {np.mean(arr):.3f} Å")
    print(f"Std:    {np.std(arr):.3f} Å")
    print(f"Min:    {np.min(arr):.3f} Å")
    print(f"Max:    {np.max(arr):.3f} Å")
    print(f"Training-noise multiplier (median/0.02): {np.median(arr)/SIGMA_MIN:.1f}×")

    # Use first valid entry as fallback example
    if example_df is None:
        print("ERROR: Could not identify a representative protein for Panel B.")
        sys.exit(1)

    out_fig = os.path.join(FIGURES_DIR, "bfactor_distribution.png")
    make_bfactor_figure(all_sigmas, example_df, example_id, out_fig)

if __name__ == "__main__":
    main()
