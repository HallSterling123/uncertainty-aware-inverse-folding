"""Download cryo-EM structures and filter by B-factor validity.

Input:  data/pairs.tsv
Output: data/pairs_filtered.tsv, data/structures/*.cif
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import requests
from Bio.PDB import MMCIFParser
from tqdm import tqdm

DATA_DIR       = os.path.join(os.path.dirname(__file__), "..", "data")
PAIRS_TSV      = os.path.join(DATA_DIR, "pairs.tsv")
OUT_TSV        = os.path.join(DATA_DIR, "pairs_filtered.tsv")
STRUCTURES_DIR = os.path.join(DATA_DIR, "structures")
FUNNEL_PATH    = os.path.join(DATA_DIR, "funnel_counts.json")

RCSB_CIF_URL = "https://files.rcsb.org/download/{pdb_id}.cif"

MIN_RESIDUES       = 30
MAX_ZERO_FRACTION  = 0.50
SLEEP_BETWEEN      = 0.1   # seconds between downloads

def download_cif(pdb_id: str) -> str | None:
    """Download .cif file if not already present. Returns local path or None."""
    os.makedirs(STRUCTURES_DIR, exist_ok=True)
    local_path = os.path.join(STRUCTURES_DIR, f"{pdb_id.upper()}.cif")
    if os.path.exists(local_path):
        return local_path
    url = RCSB_CIF_URL.format(pdb_id=pdb_id.upper())
    try:
        r = requests.get(url, timeout=120, stream=True)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        with open(local_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                f.write(chunk)
        return local_path
    except Exception as e:
        print(f"WARN: could not download {pdb_id}: {e}")
        return None

def extract_ca_bfactors(pdb_id: str, chain_id: str) -> np.ndarray | None:
    """
    Parse structure and return array of Cα B-factors for the given chain.
    Returns None if the structure cannot be parsed or the chain is absent.
    """
    cif_path = os.path.join(STRUCTURES_DIR, f"{pdb_id.upper()}.cif")
    if not os.path.exists(cif_path):
        return None
    parser = MMCIFParser(QUIET=True)
    try:
        structure = parser.get_structure(pdb_id, cif_path)
    except Exception as e:
        print(f"WARN: parse failed for {pdb_id}: {e}")
        return None

    # Try the given chain; fall back to first available chain
    model = structure[0]
    target_chain = None
    for ch in model.get_chains():
        if ch.id == chain_id:
            target_chain = ch
            break
    if target_chain is None:
        # Fall back to first chain
        chains = list(model.get_chains())
        if not chains:
            return None
        target_chain = chains[0]

    bfactors = []
    for residue in target_chain.get_residues():
        # Skip HETATM / water
        if residue.id[0] != " ":
            continue
        if "CA" in residue:
            bfactors.append(residue["CA"].get_bfactor())

    if not bfactors:
        return None
    return np.array(bfactors, dtype=float)

def is_valid_bfactor_profile(bfactors: np.ndarray) -> tuple[bool, str]:
    """
    Returns (True, "") if the B-factor array passes all validity checks,
    or (False, reason_string) otherwise.
    """
    n = len(bfactors)
    if n < MIN_RESIDUES:
        return False, f"too_short ({n} < {MIN_RESIDUES})"

    if np.var(bfactors) == 0.0:
        return False, "zero_variance"

    zero_frac = np.sum(bfactors == 0.0) / n
    if zero_frac > MAX_ZERO_FRACTION:
        return False, f"too_many_zeros ({zero_frac:.1%})"

    return True, ""

def main():
    if not os.path.exists(PAIRS_TSV):
        print(f"ERROR: {PAIRS_TSV} not found. Run 01_query_rcsb.py first.")
        sys.exit(1)

    df = pd.read_csv(PAIRS_TSV, sep="\t")
    print(f"Loaded {len(df)} pairs from {PAIRS_TSV}")

    # Load existing funnel counts if available
    funnel: dict = {}
    if os.path.exists(FUNNEL_PATH):
        with open(FUNNEL_PATH) as f:
            funnel = json.load(f)
    funnel["04_pairs_input_to_bfactor_filter"] = len(df)

    # Unique EM structures to download/check
    em_ids = df[["em_pdb_id", "em_chain"]].drop_duplicates()
    print(f"\nDownloading {len(em_ids)} unique cryo-EM structures...")

    download_results: dict[str, str | None] = {}
    for _, row in tqdm(em_ids.iterrows(), total=len(em_ids)):
        pdb_id = row["em_pdb_id"]
        path = download_cif(pdb_id)
        download_results[pdb_id] = path
        time.sleep(SLEEP_BETWEEN)

    n_downloaded = sum(1 for v in download_results.values() if v is not None)
    print(f"{n_downloaded}/{len(em_ids)} structures downloaded successfully")
    funnel["05_em_structures_downloaded"] = n_downloaded

    # Filter by B-factor validity
    print("\nChecking B-factor validity...")
    valid_em: set[str] = set()
    rejection_reasons: dict[str, str] = {}

    for _, row in tqdm(em_ids.iterrows(), total=len(em_ids)):
        pdb_id = str(row["em_pdb_id"])
        chain_id = str(row["em_chain"])
        if download_results.get(pdb_id) is None:
            rejection_reasons[pdb_id] = "download_failed"
            continue
        bfactors = extract_ca_bfactors(pdb_id, chain_id)
        if bfactors is None:
            rejection_reasons[pdb_id] = "parse_failed"
            continue
        ok, reason = is_valid_bfactor_profile(bfactors)
        if ok:
            valid_em.add(pdb_id)
        else:
            rejection_reasons[pdb_id] = reason

    print(f"\n    Rejection summary:")
    reason_counts: dict[str, int] = {}
    for reason in rejection_reasons.values():
        key = reason.split(" ")[0]  # normalise e.g. "too_short (12 < 30)"
        reason_counts[key] = reason_counts.get(key, 0) + 1
    for k, v in sorted(reason_counts.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")

    funnel["06_em_passed_bfactor_filter"] = len(valid_em)
    funnel["07_em_rejected_bfactor"] = len(rejection_reasons)

    # Keep only pairs whose EM entry passed
    df_filtered = df[df["em_pdb_id"].isin(valid_em)].copy()
    funnel["08_pairs_after_bfactor_filter"] = len(df_filtered)

    print(f"\nFiltered pairs: {len(df_filtered)} (from {len(df)})")

    # Save
    df_filtered.to_csv(OUT_TSV, sep="\t", index=False)
    print(f"Saved {OUT_TSV}")

    # Update funnel
    with open(FUNNEL_PATH, "w") as f:
        json.dump(funnel, f, indent=2)
    print(f"Funnel counts updated {FUNNEL_PATH}")

    # Print full funnel for Table 1
    
    for step, count in funnel.items():
        print(f"  {step}: {count}")

    if len(df_filtered) < 5:
        print(
            "\nWARNING: Fewer than 5 pairs passed all filters. "
            "Consider expanding the EM sample in 01_query_rcsb.py "
            "(increase MAX_EM_ENTRIES / em_sample size)."
        )

if __name__ == "__main__":
    main()
