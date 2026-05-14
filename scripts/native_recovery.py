"""Native sequence recovery and temperature sweep for processed EM structures."""

import glob
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT    = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR        = os.path.join(PROJECT_ROOT, "data")
STRUCTURES_DIR  = os.path.join(DATA_DIR, "structures")
BFACTORS_DIR    = os.path.join(DATA_DIR, "bfactors")
PREDICTIONS_DIR = os.path.join(PROJECT_ROOT, "results", "predictions")
RECOVERY_DIR    = os.path.join(PROJECT_ROOT, "results", "recovery")
FIGURES_DIR     = os.path.join(PROJECT_ROOT, "results", "figures")
MPNN_DIR        = os.path.join(PROJECT_ROOT, "ProteinMPNN")

TEMPERATURES   = [0.1, 0.5, 1.0]
TERMINAL_TRIM  = 3
SIGMA_MIN_PLOT = 0.05

# ProteinMPNN alphabet: indices 0-19 map to these amino acids
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"  # index 20 = mask/unknown
# Three-letter to one-letter map
THREE_TO_ONE = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C",
    "GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
    "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P",
    "SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
    "MSE":"M","SEC":"C","PYL":"K","UNK":"X",
}

os.makedirs(RECOVERY_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

def load_mpnn_model():
    if MPNN_DIR not in sys.path:
        sys.path.insert(0, MPNN_DIR)
    import torch
    from protein_mpnn_utils import ProteinMPNN

    device = torch.device("cpu")
    weights = os.path.join(MPNN_DIR, "vanilla_model_weights", "v_48_020.pt")
    ckpt = torch.load(weights, map_location=device)
    model = ProteinMPNN(
        num_letters=21, node_features=128, edge_features=128, hidden_dim=128,
        num_encoder_layers=3, num_decoder_layers=3,
        augment_eps=0.0, k_neighbors=ckpt.get("num_edges", 48)
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return torch, model, device

def run_unconditional(coords: np.ndarray, torch_mod, model, device) -> np.ndarray:
    """Return raw log-probs (L, 21) without temperature."""
    import torch
    L = coords.shape[0]
    X    = torch.tensor(coords[None], dtype=torch.float32, device=device)
    mask = torch.ones(1, L, dtype=torch.float32, device=device)
    ridx = torch.arange(1, L+1, dtype=torch.long, device=device).unsqueeze(0)
    cenc = torch.zeros(1, L, dtype=torch.long, device=device)
    with torch.no_grad():
        lp = model.unconditional_probs(X, mask, ridx, cenc)  # (1, L, 21)
    return np.array(lp[0].detach().tolist(), dtype=np.float64)  # (L, 21)

def probs_at_temperature(log_probs: np.ndarray, T: float) -> np.ndarray:
    """Apply temperature to log-probs and return softmax over 20 AA."""
    lp20 = log_probs[:, :20]            # (L, 20)
    scaled = lp20 / T
    scaled -= scaled.max(axis=-1, keepdims=True)  # numerical stability
    e = np.exp(scaled)
    return e / e.sum(axis=-1, keepdims=True)      # (L, 20)

def entropy(p: np.ndarray) -> np.ndarray:
    return -np.sum(p * np.log(p + 1e-8), axis=-1)

def extract_backbone(pdb_id: str, chain_id: str):
    from Bio.PDB import MMCIFParser
    cif = os.path.join(STRUCTURES_DIR, f"{pdb_id.upper()}.cif")
    if not os.path.exists(cif):
        return None, None, None
    parser = MMCIFParser(QUIET=True)
    try:
        structure = parser.get_structure(pdb_id, cif)
    except Exception:
        return None, None, None
    model_s = structure[0]
    ch = next((c for c in model_s.get_chains() if c.id == chain_id), None)
    if ch is None:
        chs = list(model_s.get_chains())
        ch = chs[0] if chs else None
    if ch is None:
        return None, None, None

    coords, res_idx, res_names = [], [], []
    i = 1
    for res in ch.get_residues():
        if res.id[0] != " ":
            i += 1
            continue
        if not all(a in res for a in ("N","CA","C","O")):
            i += 1
            continue
        coords.append([
            res["N"].get_vector().get_array(),
            res["CA"].get_vector().get_array(),
            res["C"].get_vector().get_array(),
            res["O"].get_vector().get_array(),
        ])
        res_idx.append(i)
        res_names.append(res.get_resname())
        i += 1

    if not coords:
        return None, None, None
    return np.array(coords, dtype=np.float32), res_idx, res_names

def process_one(pdb_id: str, chain_id: str, torch_mod, model, device) -> pd.DataFrame | None:
    out_csv = os.path.join(RECOVERY_DIR, f"{pdb_id.upper()}_recovery.csv")
    if os.path.exists(out_csv):
        return pd.read_csv(out_csv)

    coords, res_idx, res_names = extract_backbone(pdb_id, chain_id)
    if coords is None:
        return None

    # Load sigma
    bf_csv = os.path.join(BFACTORS_DIR, f"{pdb_id.upper()}.csv")
    if not os.path.exists(bf_csv):
        return None
    bf_df = pd.read_csv(bf_csv)
    sigma_map  = dict(zip(bf_df["residue_index"], bf_df["sigma"]))
    bfac_map   = dict(zip(bf_df["residue_index"], bf_df["b_factor"]))
    sigmas  = np.array([sigma_map.get(i, 0.02)  for i in res_idx])
    bfactors = np.array([bfac_map.get(i, 0.0)   for i in res_idx])

    log_probs = run_unconditional(coords, torch_mod, model, device)  # (L, 21)

    rows = []
    for j, (ridx, rname) in enumerate(zip(res_idx, res_names)):
        true_aa1 = THREE_TO_ONE.get(rname, "X")
        row = {
            "residue_index": ridx,
            "residue_name":  rname,
            "true_aa":       true_aa1,
            "sigma":         sigmas[j],
            "sigma_raw":     math.sqrt(max(bfactors[j], 0) / (8 * math.pi**2)),
            "b_factor":      bfactors[j],
        }
        for T in TEMPERATURES:
            p = probs_at_temperature(log_probs[j:j+1], T)[0]  # (20,)
            top1_idx = int(np.argmax(p))
            top1_aa  = AA_ALPHABET[top1_idx]
            col_sfx  = str(T).replace(".", "")
            row[f"top1_T{col_sfx}"]    = top1_aa
            row[f"correct_T{col_sfx}"] = int(top1_aa == true_aa1)
            row[f"entropy_T{col_sfx}"] = float(entropy(p[np.newaxis])[0])
            row[f"prob_T{col_sfx}"]    = float(p[top1_idx])
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df

def make_recovery_figure(all_df: pd.DataFrame):
    """Figure: native recovery rate by B-factor quartile at each temperature."""
    # Trim terminals and low-sigma
    all_df = all_df.copy()
    trimmed = []
    for pdb, sub in all_df.groupby("pdb_id"):
        lo = sub["residue_index"].min() + TERMINAL_TRIM
        hi = sub["residue_index"].max() - TERMINAL_TRIM
        trimmed.append(sub[(sub["residue_index"] >= lo) &
                           (sub["residue_index"] <= hi) &
                           (sub["sigma_raw"] >= SIGMA_MIN_PLOT)])
    df = pd.concat(trimmed, ignore_index=True)

    # Quartile by sigma_raw rank
    pct = df["sigma_raw"].rank(pct=True)
    df["quartile"] = pd.cut(pct, bins=[0,.25,.5,.75,1.0],
                             labels=["Q1","Q2","Q3","Q4"], include_lowest=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Native Sequence Recovery — ProteinMPNN (v_48_020)",
                 fontsize=12, fontweight="bold")

    temp_colors = {0.1: "#1f77b4", 0.5: "#ff7f0e", 1.0: "#2ca02c"}
    quartile_labels = ["Q1", "Q2", "Q3", "Q4"]
    q_xticklabels  = ["Q1 (ordered)", "Q2", "Q3", "Q4 (flexible)"]

    # 
    # Temperature does NOT affect top-1 recovery (argmax is temperature-
    # invariant); T=0.1 bars are shown as the representative prediction.
    ax = axes[0]
    rates, ses = [], []
    for q in quartile_labels:
        sub = df[df["quartile"] == q]["correct_T01"]
        # Per-protein mean SE across proteins (avoids residue-count inflation)
        per_prot = df[df["quartile"] == q].groupby("pdb_id")["correct_T01"].mean() * 100
        rates.append(per_prot.mean())
        ses.append(per_prot.sem())

    x = np.arange(len(quartile_labels))
    bars = ax.bar(x, rates, yerr=ses, color="#1f77b4", width=0.55,
                  edgecolor="white", capsize=4)
    for bar, r in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{r:.1f}%", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(q_xticklabels, fontsize=9)
    ax.set_xlabel("B-factor quartile  (Q1 = ordered, Q4 = flexible)", fontsize=11)
    ax.set_ylabel("Native recovery rate (%)", fontsize=11)
    ax.set_title(
        f"Panel A: Recovery by B-factor quartile (T=0.1)\n"
        f"(n={len(df):,} residues, {df['pdb_id'].nunique()} proteins; bars = mean ± SE across proteins)",
        fontsize=9,
    )
    ax.set_ylim(0, min(100, max(rates) * 1.25))
    ax.axhline(5.0, color="gray", linestyle=":", linewidth=1,
               label="Random baseline (5%)")
    ax.legend(fontsize=9)

    # 
    # Confirms temperature invariance: all three lines overlap perfectly,
    # demonstrating argmax is unaffected by softmax sharpness.
    ax2 = axes[1]
    x = np.arange(len(quartile_labels))
    width = 0.25
    for i, T in enumerate(TEMPERATURES):
        col = f"correct_T{str(T).replace('.','')}"
        r = [df[df["quartile"]==q].groupby("pdb_id")[col].mean().mean()*100
             for q in quartile_labels]
        ax2.bar(x + (i-1)*width, r, width=width,
                color=temp_colors[T], label=f"T={T}", edgecolor="white")

    ax2.set_xticks(x)
    ax2.set_xticklabels(q_xticklabels, fontsize=9)
    ax2.set_xlabel("B-factor quartile", fontsize=11)
    ax2.set_ylabel("Native recovery rate (%)", fontsize=11)
    ax2.set_title(
        "Panel B: All temperatures (sanity check)\n"
        "Bars overlap — argmax is temperature-invariant",
        fontsize=10,
    )
    ax2.legend(fontsize=9, title="Temperature")
    ax2.axhline(5.0, color="gray", linestyle=":", linewidth=1)

    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, "native_recovery.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")

def make_temperature_sweep_figure(all_df: pd.DataFrame):
    """Figure: entropy distributions at T=0.1, 0.5, 1.0."""
    trimmed = []
    for pdb, sub in all_df.groupby("pdb_id"):
        lo = sub["residue_index"].min() + TERMINAL_TRIM
        hi = sub["residue_index"].max() - TERMINAL_TRIM
        trimmed.append(sub[(sub["residue_index"] >= lo) &
                           (sub["residue_index"] <= hi) &
                           (sub["sigma_raw"] >= SIGMA_MIN_PLOT)])
    df = pd.concat(trimmed, ignore_index=True)

    # Melt to long form
    ent_cols = [f"entropy_T{str(T).replace('.','')}" for T in TEMPERATURES]
    plot_df = pd.melt(df, id_vars=["pdb_id","residue_index","sigma_raw","b_factor"],
                      value_vars=ent_cols, var_name="temperature", value_name="entropy")
    temp_label_map = {f"entropy_T{str(T).replace('.','')}" : f"T={T}" for T in TEMPERATURES}
    plot_df["temperature"] = plot_df["temperature"].map(temp_label_map)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Effect of sampling temperature on entropy",
                 fontsize=12, fontweight="bold")

    # Panel A: violin of entropy distributions
    ax = axes[0]
    palette = {f"T={T}": c for T, c in
               zip(TEMPERATURES, ["#1f77b4","#ff7f0e","#2ca02c"])}
    sns.violinplot(data=plot_df, x="temperature", y="entropy",
                   palette=palette, inner="quartile", ax=ax, linewidth=0.8)
    ax.set_xlabel("Sampling temperature", fontsize=11)
    ax.set_ylabel("Shannon entropy (nats)", fontsize=11)
    ax.set_title(f"Panel A: Entropy distribution by temperature\n"
                 f"(single structure; {len(df):,} residues)", fontsize=10)
    # Annotate zero-entropy fraction
    for i, T in enumerate(TEMPERATURES):
        col = f"entropy_T{str(T).replace('.','')}"
        zero_frac = (df[col] < 0.05).mean() * 100
        ax.text(i, ax.get_ylim()[1]*0.98,
                f"{zero_frac:.0f}%\nnear-zero", ha="center", va="top",
                fontsize=8, color="darkred")

    # Panel B: mean entropy vs sigma_raw binned, for each temperature
    ax2 = axes[1]
    bins = np.linspace(SIGMA_MIN_PLOT, df["sigma_raw"].max(), 9)
    bin_mids = 0.5 * (bins[:-1] + bins[1:])
    for T, color in zip(TEMPERATURES, ["#1f77b4","#ff7f0e","#2ca02c"]):
        col = f"entropy_T{str(T).replace('.','')}"
        means, ses, mids = [], [], []
        for lo, hi, mid in zip(bins[:-1], bins[1:], bin_mids):
            mask = (df["sigma_raw"] >= lo) & (df["sigma_raw"] < hi)
            if mask.sum() < 5:
                continue
            vals = df.loc[mask, col]
            means.append(vals.mean())
            ses.append(vals.sem())
            mids.append(mid)
        ax2.errorbar(mids, means, yerr=ses, color=color, linewidth=2,
                     marker="o", markersize=5, capsize=3, label=f"T={T}")
    ax2.set_xlabel("σᵢ (Å) — B-factor displacement", fontsize=11)
    ax2.set_ylabel("Mean Shannon entropy (nats)", fontsize=11)
    ax2.set_title("Panel B: Entropy vs. σ by temperature\n(bin means ± SE)", fontsize=10)
    ax2.legend(fontsize=10)
    ax2.set_xlim(left=0)

    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, "temperature_sweep.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")

def main():
    # Find all EM structures that have prediction CSVs (already MPNN-processed)
    pred_files = sorted(glob.glob(os.path.join(PREDICTIONS_DIR, "*_ensemble.csv")))
    if not pred_files:
        print("No predictions found. Run 04_perturb_and_run_mpnn.py first.")
        sys.exit(1)

    pdb_ids = [os.path.basename(f).replace("_ensemble.csv","") for f in pred_files]

    # Build chain lookup from pairs_filtered
    pairs_df = pd.read_csv(os.path.join(DATA_DIR, "pairs_filtered.tsv"), sep="\t")
    chain_map = dict(zip(pairs_df["em_pdb_id"].str.upper(),
                         pairs_df["em_chain"]))

    print(f"Loading ProteinMPNN...")
    torch_mod, model, device = load_mpnn_model()
    print(f"Model loaded\n")
    print(f"Running native recovery on {len(pdb_ids)} structures...")

    all_dfs = []
    for i, pdb_id in enumerate(pdb_ids):
        chain = chain_map.get(pdb_id.upper(), "A")
        df = process_one(pdb_id, chain, torch_mod, model, device)
        if df is None:
            continue
        df["pdb_id"] = pdb_id
        all_dfs.append(df)
        if (i+1) % 10 == 0:
            print(f"  {i+1}/{len(pdb_ids)} done...")

    if not all_dfs:
        print("No results produced.")
        sys.exit(1)

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"\nRecovery computed for {len(all_dfs)} proteins ({len(combined):,} residues)")

    # Summary
    
    for T in TEMPERATURES:
        col = f"correct_T{str(T).replace('.','')}"
        rate = combined[col].mean() * 100
        print(f"  T={T}: {rate:.1f}%")

    
    for T in TEMPERATURES:
        col = f"entropy_T{str(T).replace('.','')}"
        frac = (combined[col] < 0.05).mean() * 100
        print(f"  T={T}: {frac:.1f}%")

    make_recovery_figure(combined)
    make_temperature_sweep_figure(combined)

if __name__ == "__main__":
    main()
