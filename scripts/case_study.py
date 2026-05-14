"""Per-residue recovery case study for three hand-picked proteins."""

import math, os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.ndimage import uniform_filter1d

PROJECT_ROOT  = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BFACTORS_DIR  = os.path.join(PROJECT_ROOT, "data", "bfactors")
CIFS_DIR      = os.path.join(PROJECT_ROOT, "data", "structures")
MPNN_DIR      = os.path.join(PROJECT_ROOT, "ProteinMPNN")
FIGURES_DIR   = os.path.join(PROJECT_ROOT, "results", "figures")
PAIRS_PATH    = os.path.join(PROJECT_ROOT, "data", "pairs_filtered.tsv")

sys.path.insert(0, MPNN_DIR)

CASE_PDBS  = ["8J8N", "8C5C", "5OAM"]   # proteins to analyse
K              = 20     # perturbation copies
PERTURB_SCALE  = 0.20   # fraction of σ used as noise std — preserves relative
                         # structure (Q4 > Q1) without catastrophic geometry distortion
TEMPERATURE    = 0.1
TERMINAL_TRIM  = 3
WINDOW         = 11    # residues for rolling-mean smoothing

AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")   # ProteinMPNN canonical order

THREE_TO_ONE = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C",
    "GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
    "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P",
    "SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
}

def res3_to_1(r3):
    return THREE_TO_ONE.get(r3.upper(), "X")

def load_mpnn():
    import torch
    ckpt_path = os.path.join(MPNN_DIR, "vanilla_model_weights", "v_48_020.pt")
    ckpt      = torch.load(ckpt_path, map_location="cpu")
    cfg       = ckpt["model_state_dict"]
    num_edges = ckpt.get("num_edges", 48)

    from protein_mpnn_utils import ProteinMPNN
    model = ProteinMPNN(num_letters=21, node_features=128, edge_features=128,
                        hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                        vocab=21, k_neighbors=num_edges, augment_eps=0.0,
                        dropout=0.1)
    model.load_state_dict(cfg)
    model.eval()
    device = torch.device("cpu")
    model.to(device)
    return model, device

def run_mpnn(coords, model, device):
    """coords: (L,4,3) probs (L,20)"""
    import torch
    L = coords.shape[0]
    X    = torch.tensor(coords[None], dtype=torch.float32, device=device)
    mask = torch.ones(1, L, dtype=torch.float32, device=device)
    ridx = torch.arange(1, L+1, dtype=torch.long, device=device).unsqueeze(0)
    cenc = torch.zeros(1, L, dtype=torch.long, device=device)
    with torch.no_grad():
        lp = model.unconditional_probs(X, mask, ridx, cenc)  # (1,L,21)
    lp20 = lp[0, :, :20]
    probs = torch.softmax(lp20 / TEMPERATURE, dim=-1)
    return np.array(probs.detach().tolist(), dtype=np.float32)   # (L,20)

def extract_backbone(pdb_id, chain):
    from Bio.PDB.MMCIFParser import MMCIFParser
    cif = os.path.join(CIFS_DIR, f"{pdb_id.upper()}.cif")
    if not os.path.exists(cif):
        cif = os.path.join(CIFS_DIR, f"{pdb_id.lower()}.cif")
    if not os.path.exists(cif):
        return None, None, None
    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure(pdb_id, cif)
    model  = list(struct.get_models())[0]
    ch     = model[chain] if chain in model else list(model.get_chains())[0]

    BACKBONE = ["N", "CA", "C", "O"]
    coords_list, bfac_list, seq_list, idx_list = [], [], [], []
    for res in ch.get_residues():
        het = res.get_id()[0]
        if het.strip() not in ("", "H"):
            continue
        atoms = {a.get_name(): a for a in res.get_atoms()}
        if not all(a in atoms for a in BACKBONE):
            continue
        row = np.stack([atoms[a].get_vector().get_array() for a in BACKBONE])
        coords_list.append(row)
        bfac_list.append(atoms["CA"].get_bfactor())
        seq_list.append(res3_to_1(res.get_resname()))
        idx_list.append(res.get_id()[1])

    if len(coords_list) < 20:
        return None, None, None
    coords  = np.stack(coords_list)
    bfacs   = np.array(bfac_list)
    return coords, bfacs, seq_list, idx_list

def analyse_protein(pdb_id, chain, model, device):
    result = extract_backbone(pdb_id, chain)
    if result[0] is None:
        print(f"  skipping {pdb_id}: backbone extraction failed")
        return None
    coords, bfacs, true_seq, idx_list = result
    L = len(true_seq)

    sigma = np.sqrt(np.maximum(bfacs, 0) / (8 * math.pi**2))

    # 
    probs_single = run_mpnn(coords, model, device)   # (L,20)
    top1_single  = [AA_ORDER[np.argmax(probs_single[i])] for i in range(L)]

    # 
    rng = np.random.default_rng(42)
    avg_probs = probs_single.copy()
    for _ in range(K):
        # Scale σ down so structure is preserved but geometry stays interpretable
        noise    = rng.standard_normal(coords.shape) * (PERTURB_SCALE * sigma[:, None, None])
        coords_p = coords + noise
        avg_probs += run_mpnn(coords_p, model, device)
    avg_probs /= (K + 1)
    top1_ensemble = [AA_ORDER[np.argmax(avg_probs[i])] for i in range(L)]

    # top-3 recovery: true AA anywhere in top-3 predicted AAs
    def top3(probs_mat, i):
        top = np.argsort(probs_mat[i])[::-1][:3]
        return [AA_ORDER[j] for j in top]

    # log-likelihood: log P(true_aa | backbone), averaged or ensemble-averaged
    def log_ll(probs_mat, i, true_aa):
        aa_idx = AA_ORDER.index(true_aa) if true_aa in AA_ORDER else -1
        if aa_idx < 0:
            return np.nan
        return float(np.log(probs_mat[i, aa_idx] + 1e-9))

    df = pd.DataFrame({
        "residue_index":    idx_list,
        "true_aa":          true_seq,
        "sigma":            sigma,
        # top-1
        "correct_single":   [int(top1_single[i] == true_seq[i])   for i in range(L)],
        "correct_ensemble": [int(top1_ensemble[i] == true_seq[i]) for i in range(L)],
        # top-3
        "top3_single":      [int(true_seq[i] in top3(probs_single, i))  for i in range(L)],
        "top3_ensemble":    [int(true_seq[i] in top3(avg_probs,    i))  for i in range(L)],
        # log-likelihood of true AA
        "logll_single":     [log_ll(probs_single, i, true_seq[i]) for i in range(L)],
        "logll_ensemble":   [log_ll(avg_probs,    i, true_seq[i]) for i in range(L)],
    })
    # trim terminals
    df = df.iloc[TERMINAL_TRIM: L - TERMINAL_TRIM].reset_index(drop=True)
    print(f"  {pdb_id}: {len(df)} residues  "
          f"top1 S={df['correct_single'].mean()*100:.1f}%  E={df['correct_ensemble'].mean()*100:.1f}%  |  "
          f"top3 S={df['top3_single'].mean()*100:.1f}%  E={df['top3_ensemble'].mean()*100:.1f}%")
    return df

Q_COLORS = {"Q1": "#2166ac", "Q2": "#74add1", "Q3": "#f46d43", "Q4": "#d73027"}

def add_quartile(sigma):
    pct  = pd.Series(sigma).rank(pct=True)
    cats = pd.cut(pct, bins=[0,.25,.5,.75,1.], labels=["Q1","Q2","Q3","Q4"],
                  include_lowest=True)
    return cats.values

def smooth(arr, w):
    """Rolling mean with reflect padding."""
    return uniform_filter1d(arr.astype(float), size=w, mode="reflect")

def make_figure(results: dict, out_path: str):
    n   = len(results)
    fig, axes = plt.subplots(3, n, figsize=(5.5 * n, 10),
                             gridspec_kw={"height_ratios": [1, 1.3, 1.3]})
    fig.suptitle(
        "Per-residue case study: B-factor-guided ensemble preserves structured uncertainty",
        fontsize=12, fontweight="bold", y=1.01,
    )

    for col, (pdb_id, df) in enumerate(results.items()):
        x     = df["residue_index"].values
        sigma = df["sigma"].values
        quart = add_quartile(sigma)

        # 
        ax0 = axes[0, col]
        for q, color in Q_COLORS.items():
            mask = quart == q
            ax0.scatter(x[mask], sigma[mask], c=color, s=10, alpha=0.85,
                        linewidths=0, label=q)
        ax0.set_ylabel("σᵢ (Å)", fontsize=10)
        ax0.set_title(f"{pdb_id}\n({len(df)} residues)", fontsize=11, fontweight="bold")
        if col == 0:
            ax0.legend(fontsize=8, markerscale=1.5, loc="upper left",
                       title="Quartile", title_fontsize=8)
        ax0.set_xticklabels([])
        ax0.tick_params(bottom=False)

        def quartile_table(ax, single_vals, ens_vals, quart, fmt="{:.0f}%", scale=100):
            lines = []
            for q, color in Q_COLORS.items():
                mask = quart == q
                if not mask.any():
                    continue
                s_q = single_vals[mask].mean() * scale
                e_q = ens_vals[mask].mean() * scale
                lines.append((q, s_q, e_q))
            header = f"{'':4s}  {'S':>6s}  {'E':>6s}"
            rows   = [header] + [
                f"{q:<4s}  {fmt.format(s):>6s}  {fmt.format(e):>6s}"
                for q, s, e in lines
            ]
            ax.text(0.98, 0.97, "\n".join(rows),
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.5, family="monospace",
                    bbox=dict(boxstyle="round,pad=0.35", fc="white",
                              ec="gray", alpha=0.88))

        def quartile_strip(ax, x, quart):
            for q, color in Q_COLORS.items():
                mask = quart == q
                if mask.any():
                    ax.fill_between(x, -0.14, -0.04, where=mask, color=color,
                                    alpha=0.6, transform=ax.get_xaxis_transform())

        # 
        ax1 = axes[1, col]
        s3  = df["top3_single"].values.astype(float)
        e3  = df["top3_ensemble"].values.astype(float)
        rs3 = smooth(s3, WINDOW)
        re3 = smooth(e3, WINDOW)

        ax1.fill_between(x, rs3, re3, where=(re3 > rs3), alpha=0.18,
                         color="#2166AC", label="_nolegend_")
        ax1.plot(x, rs3, color="#E87722", linewidth=2.2, label="Single-structure")
        ax1.plot(x, re3, color="#2166AC", linewidth=2.2,
                 label=f"Ensemble (K={K}, α={PERTURB_SCALE}σ)")
        quartile_strip(ax1, x, quart)
        quartile_table(ax1, s3, e3, quart)

        ax1.set_xticklabels([])
        ax1.tick_params(bottom=False)
        ax1.set_ylabel("Top-3 recovery\n(rolling mean)", fontsize=10)
        ax1.set_ylim(-0.16, 1.05)
        ax1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax1.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        if col == 0:
            ax1.legend(fontsize=8.5, loc="lower left")

        # 
        ax2 = axes[2, col]
        ls  = df["logll_single"].values
        le  = df["logll_ensemble"].values
        rls = smooth(ls, WINDOW)
        rle = smooth(le, WINDOW)

        ax2.fill_between(x, rls, rle, where=(rle > rls), alpha=0.18,
                         color="#2166AC", label="_nolegend_")
        ax2.plot(x, rls, color="#E87722", linewidth=2.2, label="Single")
        ax2.plot(x, rle, color="#2166AC", linewidth=2.2, label="Ensemble")
        quartile_strip(ax2, x, quart)
        quartile_table(ax2, ls, le, quart, fmt="{:.2f}", scale=1)

        ax2.set_xlabel("Residue index", fontsize=10)
        ax2.set_ylabel("Log-likelihood of\ntrue AA (nats)", fontsize=10)
        if col == 0:
            ax2.legend(fontsize=8.5, loc="lower left")
        ax2.text(0.5, -0.11,
                 "← Q1 (ordered)  ·  Q2  ·  Q3  ·  Q4 (flexible) →",
                 transform=ax2.transAxes, ha="center", fontsize=7.5,
                 color="dimgray")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nCase-study figure saved {out_path}")

def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    pairs_df  = pd.read_csv(PAIRS_PATH, sep="\t")
    chain_map = dict(zip(pairs_df["em_pdb_id"].str.upper(),
                         pairs_df["em_chain"]))

    print("Loading ProteinMPNN...")
    model, device = load_mpnn()
    print("Model ready\n")

    results = {}
    for pdb_id in CASE_PDBS:
        chain = chain_map.get(pdb_id.upper(), "A")
        print(f"Analysing {pdb_id} (chain {chain}, K={K})...")
        df = analyse_protein(pdb_id, chain, model, device)
        if df is not None:
            results[pdb_id] = df

    if not results:
        print("No results — check CIF files exist.")
        sys.exit(1)

    out = os.path.join(FIGURES_DIR, "case_study_recovery.png")
    make_figure(results, out)

if __name__ == "__main__":
    main()
