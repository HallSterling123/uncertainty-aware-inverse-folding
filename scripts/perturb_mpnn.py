"""Run B-factor-guided backbone perturbation ensemble through ProteinMPNN.

Output: results/predictions/{pdb_id}_ensemble.csv, *_single.csv
"""

import glob
import json
import os
import sys
import argparse

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser

PROJECT_ROOT   = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR       = os.path.join(PROJECT_ROOT, "data")
PREDICTIONS_DIR = os.path.join(PROJECT_ROOT, "results", "predictions")
BFACTORS_DIR   = os.path.join(DATA_DIR, "bfactors")
STRUCTURES_DIR = os.path.join(DATA_DIR, "structures")
MPNN_DIR       = os.path.join(PROJECT_ROOT, "ProteinMPNN")

K = 50           # ensemble size
TEMPERATURE = 0.1  # ProteinMPNN sampling temperature

os.makedirs(PREDICTIONS_DIR, exist_ok=True)

# ProteinMPNN import

def load_proteinmpnn():
    """Import ProteinMPNN Python API from the cloned repo."""
    if not os.path.isdir(MPNN_DIR):
        print(
            f"ERROR: ProteinMPNN not found at {MPNN_DIR}\n"
            "Please run:\n"
            f"  cd {PROJECT_ROOT}\n"
            "  git clone https://github.com/dauparas/ProteinMPNN\n"
            "  pip install torch"
        )
        sys.exit(1)

    if MPNN_DIR not in sys.path:
        sys.path.insert(0, MPNN_DIR)

    try:
        import torch
        from protein_mpnn_utils import (
            ProteinMPNN,
            tied_featurize,
            parse_PDB,
        )
        return torch, ProteinMPNN, tied_featurize, parse_PDB
    except ImportError as e:
        print(f"ERROR importing ProteinMPNN: {e}")
        print("Make sure you have cloned ProteinMPNN and installed torch.")
        sys.exit(1)

# Backbone coordinate extraction

def extract_backbone_coords(pdb_id: str, chain_id: str) -> tuple[np.ndarray, list[int], list[str]] | None:
    """
    Returns:
      coords:          np.ndarray (L, 4, 3)  — N, Cα, C, O
      residue_indices: list[int]  (1-indexed)
      residue_names:   list[str]
    or None on failure.
    """
    cif_path = os.path.join(STRUCTURES_DIR, f"{pdb_id.upper()}.cif")
    if not os.path.exists(cif_path):
        print(f"ERROR: {cif_path} not found.")
        return None

    parser = MMCIFParser(QUIET=True)
    try:
        structure = parser.get_structure(pdb_id, cif_path)
    except Exception as e:
        print(f"ERROR parsing {pdb_id}: {e}")
        return None

    model = structure[0]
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

    rows_coords = []
    residue_indices = []
    residue_names = []
    idx = 1
    for residue in target_chain.get_residues():
        if residue.id[0] != " ":
            continue
        if not all(a in residue for a in ("N", "CA", "C", "O")):
            idx += 1
            continue
        atom_coords = np.array([
            residue["N"].get_vector().get_array(),
            residue["CA"].get_vector().get_array(),
            residue["C"].get_vector().get_array(),
            residue["O"].get_vector().get_array(),
        ])  # (4, 3)
        rows_coords.append(atom_coords)
        residue_indices.append(idx)
        residue_names.append(residue.get_resname())
        idx += 1

    if not rows_coords:
        return None

    coords = np.stack(rows_coords, axis=0)   # (L, 4, 3)
    return coords, residue_indices, residue_names

# ProteinMPNN forward pass helper

def run_mpnn_on_coords(
    coords: np.ndarray,
    torch_module,
    model,
    temperature: float = TEMPERATURE,
) -> np.ndarray:
    """
    Run ProteinMPNN on a single backbone (L, 4, 3) and return
    softmax probabilities of shape (L, 20).

    Uses model.unconditional_probs() — backbone-only, no sequence conditioning.
    """
    import torch

    L = coords.shape[0]
    device = next(model.parameters()).device

    # X: (B, L, 4, 3)
    X = torch.tensor(coords[None], dtype=torch.float32, device=device)
    # mask: all ones (no missing residues)
    mask = torch.ones(1, L, dtype=torch.float32, device=device)
    # residue_idx: sequential 1..L
    residue_idx = torch.arange(1, L + 1, dtype=torch.long, device=device).unsqueeze(0)
    # chain_encoding_all: single chain, all zeros
    chain_encoding_all = torch.zeros(1, L, dtype=torch.long, device=device)

    with torch.no_grad():
        # Returns log_probs (B, L, 21) — positions 0-19 are amino acids
        log_probs = model.unconditional_probs(X, mask, residue_idx, chain_encoding_all)

    # Take the 20 canonical amino-acid log-probs (exclude mask token at 20)
    lp20 = log_probs[0, :, :20]   # (L, 20)
    # Renormalize after dropping the mask token, then apply temperature
    probs = torch.softmax(lp20 / temperature, dim=-1)
    # Avoid torch→numpy bridge (broken with NumPy 2.x) by using tolist()
    return np.array(probs.cpu().detach().tolist(), dtype=np.float32)   # (L, 20)

# Shannon entropy

def entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy per position. p: (L, 20) (L,)"""
    return -np.sum(p * np.log(p + 1e-8), axis=-1)

# Main

def main():
    parser = argparse.ArgumentParser(description="Perturbation + ProteinMPNN ensemble")
    parser.add_argument(
        "--pair_index", type=int, default=0,
        help="Index of the pair in pairs_filtered.tsv to process (default: 0)"
    )
    parser.add_argument(
        "--num_pairs", type=int, default=1,
        help="Number of pairs to process starting from pair_index (default: 1)"
    )
    parser.add_argument(
        "--run_all", action="store_true",
        help="Process all unique EM structures in pairs_filtered.tsv (ignores pair_index/num_pairs)"
    )
    parser.add_argument(
        "--skip_existing", action="store_true", default=True,
        help="Skip EM structures that already have a prediction CSV (default: True)"
    )
    args = parser.parse_args()

    pairs_path = os.path.join(DATA_DIR, "pairs_filtered.tsv")
    if not os.path.exists(pairs_path):
        print(f"ERROR: {pairs_path} not found. Run phases 1 and 2 first.")
        sys.exit(1)

    df_pairs = pd.read_csv(pairs_path, sep="\t")
    if len(df_pairs) == 0:
        print("ERROR: pairs_filtered.tsv is empty.")
        sys.exit(1)

    if args.run_all:
        # Deduplicate: one row per unique EM structure (first occurrence)
        selected = df_pairs.drop_duplicates(subset=["em_pdb_id"]).reset_index(drop=True)
        if args.skip_existing:
            already_done = {
                os.path.basename(f).replace("_ensemble.csv", "").upper()
                for f in glob.glob(os.path.join(PREDICTIONS_DIR, "*_ensemble.csv"))
            }
            before = len(selected)
            selected = selected[~selected["em_pdb_id"].str.upper().isin(already_done)]
            print(f"Skipping {before - len(selected)} already-processed structures.")
        print(f"Processing {len(selected)} unique EM structure(s)...\n")
    else:
        start = args.pair_index
        end = min(start + args.num_pairs, len(df_pairs))
        selected = df_pairs.iloc[start:end]
        print(f"Processing {len(selected)} pair(s) (rows {start}–{end-1})...\n")

    # Load ProteinMPNN
    print("Loading ProteinMPNN...")
    torch, ProteinMPNN_cls, tied_featurize, parse_PDB = load_proteinmpnn()

    # Initialise model
    device = torch.device("cpu")
    model_weights_path = os.path.join(
        MPNN_DIR, "vanilla_model_weights", "v_48_020.pt"
    )
    if not os.path.exists(model_weights_path):
        # Try alternative weight paths
        alt_paths = [
            os.path.join(MPNN_DIR, "vanilla_model_weights", "v_48_002.pt"),
            os.path.join(MPNN_DIR, "vanilla_model_weights", "v_48_010.pt"),
        ]
        for p in alt_paths:
            if os.path.exists(p):
                model_weights_path = p
                break
        else:
            print(
                f"ERROR: ProteinMPNN weights not found. Expected at:\n"
                f"  {model_weights_path}\n"
                "Check ProteinMPNN installation."
            )
            sys.exit(1)

    checkpoint = torch.load(model_weights_path, map_location=device)
    num_edges = checkpoint.get("num_edges", 48)
    model = ProteinMPNN_cls(
        num_letters=21, node_features=128, edge_features=128,
        hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
        augment_eps=0.0, k_neighbors=num_edges
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(device)
    print(f"Model loaded from {model_weights_path}")

    for _, pair_row in selected.iterrows():
        em_pdb_id  = str(pair_row["em_pdb_id"])
        em_chain   = str(pair_row["em_chain"])
        xtal_pdb_id = str(pair_row["xtal_pdb_id"])

        print(f"\n{em_pdb_id} (cryo-EM) / {xtal_pdb_id} (X-ray)")

        # --- Load backbone coordinates ---
        result = extract_backbone_coords(em_pdb_id, em_chain)
        if result is None:
            print(f"  SKIP: could not extract backbone from {em_pdb_id}")
            continue
        coords, res_indices, res_names = result
        L = coords.shape[0]
        print(f"  Backbone: {L} residues")

        # --- Load sigma values ---
        bf_csv = os.path.join(BFACTORS_DIR, f"{em_pdb_id.upper()}.csv")
        if not os.path.exists(bf_csv):
            print(f"  SKIP: {bf_csv} not found. Run 03_extract_bfactors.py first.")
            continue
        bf_df = pd.read_csv(bf_csv)

        # Align sigmas to the residues we actually extracted
        sigma_map = dict(zip(bf_df["residue_index"], bf_df["sigma"]))
        bfactor_map = dict(zip(bf_df["residue_index"], bf_df["b_factor"]))
        sigmas = np.array([sigma_map.get(i, 0.02) for i in res_indices])
        bfactors_arr = np.array([bfactor_map.get(i, 0.0) for i in res_indices])
        print(f"  σ range: [{sigmas.min():.3f}, {sigmas.max():.3f}] Å")

        # --- Generate K perturbed backbones ---
        rng = np.random.default_rng(42)
        noise = rng.standard_normal((K, L, 1, 3)) * sigmas[None, :, None, None]
        perturbed_coords = coords[None] + noise   # (K, L, 4, 3)

        # --- Run ProteinMPNN: single (unperturbed) ---
        print(f"  Running single-structure forward pass...")
        p_single = run_mpnn_on_coords(coords, torch, model)   # (L, 20)

        # --- Run ProteinMPNN: K perturbed ---
        print(f"  Running ensemble ({K} perturbations)...")
        p_ensemble_list = []
        for k in range(K):
            if k % 10 == 0:
                print(f"perturbation {k+1}/{K}...")
            pk = run_mpnn_on_coords(perturbed_coords[k], torch, model)
            p_ensemble_list.append(pk)

        p_ensemble = np.mean(p_ensemble_list, axis=0)   # (L, 20)

        # --- Compute entropies ---
        ent_single   = entropy(p_single)      # (L,)
        ent_ensemble = entropy(p_ensemble)    # (L,)

        print(f"\n  Entropy summary:")
        print(f"Single   — mean: {ent_single.mean():.3f}, "
              f"std: {ent_single.std():.3f}")
        print(f"Ensemble — mean: {ent_ensemble.mean():.3f}, "
              f"std: {ent_ensemble.std():.3f}")

        # --- Save results ---
        result_df = pd.DataFrame({
            "residue_index":    res_indices,
            "residue_name":     res_names,
            "sigma":            sigmas,
            "b_factor":         bfactors_arr,
            "entropy_single":   ent_single,
            "entropy_ensemble": ent_ensemble,
        })

        single_path   = os.path.join(PREDICTIONS_DIR, f"{em_pdb_id.upper()}_single.csv")
        ensemble_path = os.path.join(PREDICTIONS_DIR, f"{em_pdb_id.upper()}_ensemble.csv")
        result_df.to_csv(single_path, index=False)
        result_df.to_csv(ensemble_path, index=False)

        print(f"\n  Saved {ensemble_path}")
        print(f"  Saved {single_path}")

if __name__ == "__main__":
    main()
