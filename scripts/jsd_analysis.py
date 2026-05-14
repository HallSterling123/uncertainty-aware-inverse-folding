"""Compute Jensen-Shannon divergence between MPNN predictions and natural sequence variation."""

import glob
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from scipy.spatial.distance import jensenshannon

PROJECT_ROOT    = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR        = os.path.join(PROJECT_ROOT, "data")
STRUCTURES_DIR  = os.path.join(DATA_DIR, "structures")
BFACTORS_DIR    = os.path.join(DATA_DIR, "bfactors")
PREDICTIONS_DIR = os.path.join(PROJECT_ROOT, "results", "predictions")
JSD_DIR         = os.path.join(PROJECT_ROOT, "results", "jsd")
FIGURES_DIR     = os.path.join(PROJECT_ROOT, "results", "figures")
MPNN_DIR        = os.path.join(PROJECT_ROOT, "ProteinMPNN")

RCSB_SEARCH  = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_DATA    = "https://data.rcsb.org/rest/v1/core"
SEQ_ID_CUTOFF = 50   # % — broad net to get enough homologs
MAX_HOMOLOGS  = 100  # per structure
TEMPERATURE   = 0.1
TERMINAL_TRIM = 3
SIGMA_MIN     = 0.05
SLEEP         = 0.05

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"  # 20 standard AAs (no X for frequency)
AA_TO_IDX   = {aa: i for i, aa in enumerate(AA_ALPHABET)}
THREE_TO_ONE = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C",
    "GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
    "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P",
    "SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
    "MSE":"M","SEC":"C",
}

os.makedirs(JSD_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

def get_sequence_from_cif(pdb_id: str, chain_id: str) -> str | None:
    """Return the one-letter amino acid sequence for a chain from its .cif."""
    from Bio.PDB import MMCIFParser
    cif = os.path.join(STRUCTURES_DIR, f"{pdb_id.upper()}.cif")
    if not os.path.exists(cif):
        return None
    parser = MMCIFParser(QUIET=True)
    try:
        structure = parser.get_structure(pdb_id, cif)
    except Exception:
        return None
    model_s = structure[0]
    ch = next((c for c in model_s.get_chains() if c.id == chain_id), None)
    if ch is None:
        chains = list(model_s.get_chains())
        ch = chains[0] if chains else None
    if ch is None:
        return None
    seq = ""
    for res in ch.get_residues():
        if res.id[0] != " ":
            continue
        seq += THREE_TO_ONE.get(res.get_resname(), "X")
    return seq if seq else None

def search_homologs(pdb_id: str, chain_id: str, identity: int = SEQ_ID_CUTOFF) -> list[str]:
    """
    Use RCSB sequence similarity search to find PDB entries with ≥identity%
    sequence identity to the given chain. Returns list of PDB IDs.
    """
    # First get the sequence
    seq = get_sequence_from_cif(pdb_id, chain_id)
    if not seq or len(seq) < 20:
        return []

    query = {
        "query": {
            "type": "terminal",
            "service": "sequence",
            "parameters": {
                "evalue_cutoff": 1,
                "identity_cutoff": identity / 100.0,
                "sequence_type": "protein",
                "value": seq
            }
        },
        "return_type": "polymer_instance",
        "request_options": {"paginate": {"start": 0, "rows": MAX_HOMOLOGS}}
    }
    try:
        r = requests.post(RCSB_SEARCH, json=query, timeout=60)
        if not r.ok:
            return []
        data = r.json()
        # Each result is entity_id like "1ABC.A"
        results = []
        for hit in data.get("result_set", []):
            ident = hit.get("identifier", "")
            if "." in ident:
                pdb = ident.split(".")[0]
                if pdb.upper() != pdb_id.upper():
                    results.append(pdb)
        return list(set(results))
    except Exception:
        return []

def fetch_sequence_from_rcsb(pdb_id: str) -> list[str]:
    """Return list of polymer sequences for all entities in a PDB entry."""
    url = f"{RCSB_DATA}/entry/{pdb_id.upper()}"
    try:
        r = requests.get(url, timeout=30)
        if not r.ok:
            return []
        meta = r.json()
        entity_ids = meta.get("rcsb_entry_container_identifiers", {}).get(
            "polymer_entity_ids", [])
        seqs = []
        for eid in entity_ids[:2]:
            eurl = f"{RCSB_DATA}/polymer_entity/{pdb_id.upper()}/{eid}"
            er = requests.get(eurl, timeout=30)
            if er.ok:
                emeta = er.json()
                seq = emeta.get("entity_poly", {}).get("pdbx_seq_one_letter_code_can", "")
                if seq:
                    seqs.append(seq.replace("\n","").replace(" ",""))
        return seqs
    except Exception:
        return []

def build_frequency_profile(query_seq: str, homolog_seqs: list[str]) -> np.ndarray:
    """
    Build a (L, 20) amino acid frequency matrix from the query + homologs.
    Uses a simple gap-free pairwise approach: for each homolog, align to
    query using the first L characters (crude but fast for high-identity hits).
    Adds pseudocounts (Laplace smoothing) to handle unseen amino acids.

    Returns frequency matrix (L, 20), rows sum to 1.
    """
    L = len(query_seq)
    counts = np.ones((L, 20), dtype=np.float32)   # Laplace pseudocount = 1

    # Add query itself
    for pos, aa in enumerate(query_seq):
        idx = AA_TO_IDX.get(aa, -1)
        if idx >= 0:
            counts[pos, idx] += 1

    # Add homologs (truncate/pad to query length)
    for hseq in homolog_seqs:
        hseq_clean = hseq.replace("-", "").replace("X", "")
        # Simple overlap: use min(L, len(hseq_clean)) positions
        use_len = min(L, len(hseq_clean))
        for pos in range(use_len):
            idx = AA_TO_IDX.get(hseq_clean[pos], -1)
            if idx >= 0:
                counts[pos, idx] += 1

    # Normalise
    freq = counts / counts.sum(axis=-1, keepdims=True)
    return freq   # (L, 20)

def load_mpnn_and_backbone(pdb_id: str, chain_id: str):
    """Load raw backbone and run unconditional_probs; return log_probs (L, 21)."""
    sys.path.insert(0, MPNN_DIR) if MPNN_DIR not in sys.path else None
    import torch
    from protein_mpnn_utils import ProteinMPNN
    from Bio.PDB import MMCIFParser

    # Backbone
    cif = os.path.join(STRUCTURES_DIR, f"{pdb_id.upper()}.cif")
    if not os.path.exists(cif):
        return None, None
    parser = MMCIFParser(QUIET=True)
    try:
        structure = parser.get_structure(pdb_id, cif)
    except Exception:
        return None, None
    model_s = structure[0]
    ch = next((c for c in model_s.get_chains() if c.id == chain_id), None)
    if ch is None:
        chains = list(model_s.get_chains())
        ch = chains[0] if chains else None
    if ch is None:
        return None, None

    coords, res_names_bb = [], []
    for res in ch.get_residues():
        if res.id[0] != " ":
            continue
        if not all(a in res for a in ("N","CA","C","O")):
            continue
        coords.append([
            res["N"].get_vector().get_array(),
            res["CA"].get_vector().get_array(),
            res["C"].get_vector().get_array(),
            res["O"].get_vector().get_array(),
        ])
        res_names_bb.append(res.get_resname())
    if not coords:
        return None, None
    coords_arr = np.array(coords, dtype=np.float32)
    L = len(coords_arr)

    # Load model (cached global would be cleaner; kept simple here)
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

    X    = torch.tensor(coords_arr[None], dtype=torch.float32)
    mask = torch.ones(1, L, dtype=torch.float32)
    ridx = torch.arange(1, L+1, dtype=torch.long).unsqueeze(0)
    cenc = torch.zeros(1, L, dtype=torch.long)
    with torch.no_grad():
        lp = model.unconditional_probs(X, mask, ridx, cenc)
    lp_np = np.array(lp[0].detach().tolist(), dtype=np.float64)  # (L, 21)

    # Probs at T=0.1, 20 AAs only
    def to_probs(lp_row):
        lp20 = lp_row[:20] / TEMPERATURE
        lp20 -= lp20.max()
        e = np.exp(lp20)
        return e / e.sum()

    return np.array([to_probs(lp_np[j]) for j in range(L)]), res_names_bb

def compute_jsd_for_protein(pdb_id: str, chain_id: str,
                             ensemble_csv: str) -> pd.DataFrame | None:
    out_csv = os.path.join(JSD_DIR, f"{pdb_id.upper()}_jsd.csv")
    if os.path.exists(out_csv):
        return pd.read_csv(out_csv)

    print(f"  [{pdb_id}] Fetching homologs...")
    homolog_pdb_ids = search_homologs(pdb_id, chain_id)
    time.sleep(SLEEP)

    if len(homolog_pdb_ids) < 3:
        print(f"  [{pdb_id}] Too few homologs ({len(homolog_pdb_ids)}), skipping.")
        return None

    # Fetch homolog sequences
    homolog_seqs = []
    for hpdb in homolog_pdb_ids[:MAX_HOMOLOGS]:
        seqs = fetch_sequence_from_rcsb(hpdb)
        homolog_seqs.extend(seqs)
        time.sleep(SLEEP)

    print(f"  [{pdb_id}] {len(homolog_seqs)} homolog sequences for MSA profile")

    # Query sequence
    query_seq = get_sequence_from_cif(pdb_id, chain_id)
    if not query_seq:
        return None

    freq_profile = build_frequency_profile(query_seq, homolog_seqs)  # (L, 20)

    # Load MPNN probs for single structure
    single_probs, _ = load_mpnn_and_backbone(pdb_id, chain_id)
    if single_probs is None:
        return None
    L = min(len(single_probs), len(freq_profile), len(query_seq))

    # Load ensemble probs from CSV
    ens_df = pd.read_csv(ensemble_csv)

    # Load sigma
    bf_csv = os.path.join(BFACTORS_DIR, f"{pdb_id.upper()}.csv")
    bf_df = pd.read_csv(bf_csv) if os.path.exists(bf_csv) else pd.DataFrame()
    sigma_map = dict(zip(bf_df.get("residue_index",[]), bf_df.get("b_factor",[])))

    rows = []
    for j in range(L):
        msa_dist  = freq_profile[j]   # (20,) natural frequencies
        sing_dist = single_probs[j]   # (20,) MPNN single

        # For ensemble, we only have entropy not full probs — approximate using
        # the entropy to reconstruct a max-entropy distribution under constraint,
        # or just report single-structure JSD (ensemble JSD needs full probs)
        jsd_s = float(jensenshannon(sing_dist, msa_dist) ** 2)  # JSD² ∈ [0,1]

        bf_val = sigma_map.get(j+1, 0.0)
        rows.append({
            "residue_index": j+1,
            "residue_name":  query_seq[j],
            "jsd_single":    jsd_s,
            "b_factor":      bf_val,
            "sigma_raw":     math.sqrt(max(bf_val, 0) / (8 * math.pi**2)),
            "n_homologs":    len(homolog_seqs),
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df

def make_jsd_figure(all_df: pd.DataFrame):
    trimmed = []
    for pdb, sub in all_df.groupby("pdb_id"):
        lo = sub["residue_index"].min() + TERMINAL_TRIM
        hi = sub["residue_index"].max() - TERMINAL_TRIM
        trimmed.append(sub[(sub["residue_index"] >= lo) &
                           (sub["residue_index"] <= hi) &
                           (sub["sigma_raw"] >= SIGMA_MIN)])
    df = pd.concat(trimmed, ignore_index=True)

    pct = df["sigma_raw"].rank(pct=True)
    df["quartile"] = pd.cut(pct, bins=[0,.25,.5,.75,1.0],
                             labels=["Q1","Q2","Q3","Q4"], include_lowest=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("JSD: ProteinMPNN (single) vs. natural sequence variation",
                 fontsize=12, fontweight="bold")

    # Panel A: JSD scatter vs sigma
    ax = axes[0]
    ax.scatter(df["sigma_raw"], df["jsd_single"],
               c="#E87722", s=5, alpha=0.3, linewidths=0)
    from scipy import stats
    slope, intercept, r, p, _ = stats.linregress(df["sigma_raw"], df["jsd_single"])
    x_line = np.linspace(df["sigma_raw"].min(), df["sigma_raw"].max(), 200)
    ax.plot(x_line, slope*x_line+intercept, color="#E87722", linewidth=2)
    ax.set_xlabel("σᵢ (Å)", fontsize=11)
    ax.set_ylabel("JSD² (single vs. MSA)", fontsize=11)
    ax.set_title(f"Panel A: JSD vs. σ\nslope={slope:.3f}, r={r:.2f}, p={p:.1e}", fontsize=10)

    # Panel B: JSD by quartile
    ax2 = axes[1]
    quartile_labels = ["Q1","Q2","Q3","Q4"]
    means = [df[df["quartile"]==q]["jsd_single"].mean() for q in quartile_labels]
    ses   = [df[df["quartile"]==q]["jsd_single"].sem()  for q in quartile_labels]
    ax2.bar(quartile_labels, means, yerr=ses, color="#E87722",
            edgecolor="white", capsize=4)
    ax2.set_xlabel("B-factor quartile (Q1=ordered, Q4=flexible)", fontsize=10)
    ax2.set_ylabel("Mean JSD²", fontsize=11)
    ax2.set_title("Panel B: JSD by B-factor quartile\n(lower = better match to evolution)", fontsize=10)

    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, "jsd_comparison.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")

def main():
    pred_files = sorted(glob.glob(os.path.join(PREDICTIONS_DIR, "*_ensemble.csv")))
    if not pred_files:
        print("No predictions found. Run 04 first.")
        sys.exit(1)

    pairs_df = pd.read_csv(os.path.join(DATA_DIR,"pairs_filtered.tsv"), sep="\t")
    chain_map = dict(zip(pairs_df["em_pdb_id"].str.upper(), pairs_df["em_chain"]))

    all_dfs = []
    for fp in pred_files:
        pdb_id = os.path.basename(fp).replace("_ensemble.csv","")
        chain  = chain_map.get(pdb_id.upper(), "A")
        df = compute_jsd_for_protein(pdb_id, chain, fp)
        if df is None:
            continue
        df["pdb_id"] = pdb_id
        all_dfs.append(df)

    if not all_dfs:
        print("No JSD results produced.")
        sys.exit(1)

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"\nJSD computed for {combined['pdb_id'].nunique()} proteins")
    make_jsd_figure(combined)

    
    print(f"Mean JSD² (single vs MSA): {combined['jsd_single'].mean():.3f}")
    print(f"Median n_homologs used: {combined['n_homologs'].median():.0f}")

if __name__ == "__main__":
    main()
