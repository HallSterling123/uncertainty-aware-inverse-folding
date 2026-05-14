"""Query RCSB PDB for matched cryo-EM / X-ray crystal structure pairs.

Outputs: data/pairs.tsv, data/funnel_counts.json
"""

import json
import os
import sys
import time
from io import StringIO

import pandas as pd
import requests
from tqdm import tqdm

DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")
OUT_TSV    = os.path.join(DATA_DIR, "pairs.tsv")
FUNNEL_OUT = os.path.join(DATA_DIR, "funnel_counts.json")

RCSB_SEARCH  = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_DATA    = "https://data.rcsb.org/rest/v1/core"
RCSB_GRAPHQL = "https://data.rcsb.org/graphql"

# 95% sequence identity cluster file from RCSB CDN
CLUSTER_URL = "https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-95.txt"

XTAL_RES_CUTOFF = 2.5     # Å
PAGE_SIZE       = 10_000  # RCSB max per page
SLEEP           = 0.05    # seconds between paged requests

def post_search(query: dict, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            r = requests.post(RCSB_SEARCH, json=query, timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)

def search_all_pages(query: dict) -> list[str]:
    """
    Paginate through ALL results for a given search query.
    Returns list of PDB IDs.
    """
    ids = []
    start = 0
    while True:
        query["request_options"]["paginate"] = {"start": start, "rows": PAGE_SIZE}
        data = post_search(query)
        batch = [hit["identifier"] for hit in data.get("result_set", [])]
        ids.extend(batch)
        if len(batch) < PAGE_SIZE:
            break
        start += PAGE_SIZE
        time.sleep(SLEEP)
    return ids

def download_cluster_file() -> dict[str, int]:
    """
    Download the 95% sequence cluster file and parse it.
    Returns {pdb_entity_key: cluster_index}, where pdb_entity_key = "XXXX_N"
    (uppercase PDB ID + underscore + entity number, e.g. "6QZP_1").
    """
    print("Downloading 95% sequence cluster file from RCSB CDN...")
    r = requests.get(CLUSTER_URL, timeout=120)
    r.raise_for_status()
    lines = r.text.strip().splitlines()
    print(f"{len(lines):,} clusters loaded")

    entity_to_cluster: dict[str, int] = {}
    cluster_to_entities: dict[int, list[str]] = {}
    for cluster_idx, line in enumerate(lines):
        members = line.strip().split()
        cluster_to_entities[cluster_idx] = members
        for member in members:
            entity_to_cluster[member.upper()] = cluster_idx

    return entity_to_cluster, cluster_to_entities

def search_em_entries() -> list[str]:
    """Return all PDB IDs determined by Electron Microscopy."""
    print("Searching for all cryo-EM entries...")
    query = {
        "query": {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "exptl.method",
                "operator": "exact_match",
                "value": "ELECTRON MICROSCOPY"
            }
        },
        "return_type": "entry",
        "request_options": {}
    }
    ids = search_all_pages(query)
    print(f"{len(ids):,} cryo-EM entries found")
    return ids

def search_xray_entries_with_resolution(cutoff: float = XTAL_RES_CUTOFF) -> list[str]:
    """Return all PDB IDs: X-ray, resolution ≤ cutoff Å."""
    print(f"Searching for X-ray entries with resolution ≤ {cutoff} Å...")
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "exptl.method",
                        "operator": "exact_match",
                        "value": "X-RAY DIFFRACTION"
                    }
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": cutoff
                    }
                }
            ]
        },
        "return_type": "entry",
        "request_options": {}
    }
    ids = search_all_pages(query)
    print(f"{len(ids):,} X-ray entries (res ≤ {cutoff} Å)")
    return ids

def find_pairs_via_clusters(
    em_ids: list[str],
    xray_ids: list[str],
    entity_to_cluster: dict[str, int],
    cluster_to_entities: dict[int, list[str]],
) -> list[dict]:
    """
    For each cluster that contains ≥1 EM entry and ≥1 X-ray entry,
    emit (em_pdb_id, xtal_pdb_id) pairs.

    Cluster file format: PDBID_ENTITYNUM (entity 1 = first polymer entity).
    We use entity "1" as the representative; if not found, try "2".
    """
    print("Finding pairs via sequence cluster intersection...")

    em_set   = {x.upper() for x in em_ids}
    xray_set = {x.upper() for x in xray_ids}

    # Build: pdb_id cluster_index using entity 1 (fallback entity 2)
    def pdb_to_cluster(pdb_id: str) -> int | None:
        for eid in ("1", "2", "3"):
            key = f"{pdb_id.upper()}_{eid}"
            if key in entity_to_cluster:
                return entity_to_cluster[key]
        return None

    # Map cluster_id list of PDB IDs in that cluster
    cluster_to_pdbs: dict[int, set[str]] = {}
    for entity_key, cid in entity_to_cluster.items():
        pdb = entity_key.split("_")[0]
        cluster_to_pdbs.setdefault(cid, set()).add(pdb)

    raw_pairs: list[dict] = []
    for cid, pdbs in cluster_to_pdbs.items():
        em_members   = pdbs & em_set
        xray_members = pdbs & xray_set
        if not em_members or not xray_members:
            continue
        for em_pdb in em_members:
            for xtal_pdb in xray_members:
                if em_pdb == xtal_pdb:
                    continue
                raw_pairs.append({
                    "em_pdb_id":   em_pdb,
                    "xtal_pdb_id": xtal_pdb,
                    "cluster_id":  cid,
                })

    print(f"{len(raw_pairs):,} raw (em, xtal) pairs before deduplication")
    return raw_pairs

GRAPHQL_QUERY = """
query entryInfo($id: String!) {
  entry(entry_id: $id) {
    rcsb_entry_info {
      resolution_combined
      experimental_method
    }
    polymer_entities {
      rcsb_polymer_entity_container_identifiers {
        asym_ids
        entity_id
      }
    }
  }
}
"""

def fetch_entry_info(pdb_id: str) -> dict | None:
    """Fetch resolution and chain info for a single entry via GraphQL."""
    try:
        r = requests.post(
            RCSB_GRAPHQL,
            json={"query": GRAPHQL_QUERY, "variables": {"id": pdb_id.upper()}},
            timeout=30,
        )
        if not r.ok:
            return None
        data = r.json().get("data", {}).get("entry", None)
        return data
    except Exception:
        return None

def parse_entry_info(info: dict | None) -> tuple[float | None, str]:
    """Extract (resolution, first_chain_id) from GraphQL response."""
    if info is None:
        return None, "A"
    res = None
    try:
        res_combined = info["rcsb_entry_info"].get("resolution_combined", [None])
        if isinstance(res_combined, list) and res_combined:
            res = float(res_combined[0])
        elif res_combined:
            res = float(res_combined)
    except Exception:
        pass

    chain = "A"
    try:
        entities = info.get("polymer_entities", [])
        if entities:
            asym_ids = entities[0]["rcsb_polymer_entity_container_identifiers"].get("asym_ids", ["A"])
            if asym_ids:
                chain = asym_ids[0]
    except Exception:
        pass

    return res, chain

def enrich_pairs(raw_pairs: list[dict]) -> pd.DataFrame:
    """
    Add resolution + chain info by batch-fetching GraphQL metadata.
    Returns enriched DataFrame, filtering out pairs where resolution is None
    or X-ray resolution > cutoff.
    """
    print(f"Fetching metadata for {len(raw_pairs):,} candidate pairs...")

    # Unique PDB IDs to fetch
    all_pdbs = set()
    for p in raw_pairs:
        all_pdbs.add(p["em_pdb_id"])
        all_pdbs.add(p["xtal_pdb_id"])

    meta_cache: dict[str, tuple[float | None, str]] = {}
    for pdb_id in tqdm(all_pdbs, desc="Fetching metadata"):
        info = fetch_entry_info(pdb_id)
        meta_cache[pdb_id] = parse_entry_info(info)
        time.sleep(SLEEP)

    rows = []
    for p in raw_pairs:
        em_res, em_chain     = meta_cache.get(p["em_pdb_id"],   (None, "A"))
        xtal_res, xtal_chain = meta_cache.get(p["xtal_pdb_id"], (None, "A"))
        if xtal_res is None or xtal_res > XTAL_RES_CUTOFF:
            continue
        rows.append({
            "em_pdb_id":      p["em_pdb_id"],
            "em_chain":       em_chain,
            "xtal_pdb_id":    p["xtal_pdb_id"],
            "xtal_chain":     xtal_chain,
            "em_resolution":  em_res,
            "xtal_resolution": xtal_res,
            "seq_identity":   95,   # cluster threshold
            "cluster_id":     p["cluster_id"],
        })

    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates(subset=["em_pdb_id", "xtal_pdb_id"])
    return df

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    funnel: dict = {}

    # 1. Cluster file
    entity_to_cluster, cluster_to_entities = download_cluster_file()
    funnel["01_clusters_95pct"] = len(cluster_to_entities)

    # 2. EM entries
    em_ids = search_em_entries()
    funnel["02_total_em_entries"] = len(em_ids)

    # 3. X-ray entries
    xray_ids = search_xray_entries_with_resolution()
    funnel["03_xray_hi_res_entries"] = len(xray_ids)

    # 4. Intersect via clusters
    raw_pairs = find_pairs_via_clusters(
        em_ids, xray_ids, entity_to_cluster, cluster_to_entities
    )
    funnel["04_raw_pairs_cluster_match"] = len(raw_pairs)

    if not raw_pairs:
        print("WARNING: No cluster-matched pairs found. Check cluster file format.")
        # Save empty file and exit gracefully
        pd.DataFrame(columns=["em_pdb_id","em_chain","xtal_pdb_id","xtal_chain",
                               "em_resolution","xtal_resolution","seq_identity"]).to_csv(
            OUT_TSV, sep="\t", index=False)
        sys.exit(0)

    # Diversify: take at most MAX_PER_EM X-ray partners per EM entry,
    # then cap total for metadata enrichment speed.
    MAX_PER_EM = 3
    TOTAL_CAP  = 3000

    from collections import defaultdict
    import random
    random.seed(42)

    # Shuffle to avoid ordering bias, then group
    random.shuffle(raw_pairs)
    per_em: dict[str, list[dict]] = defaultdict(list)
    for p in raw_pairs:
        per_em[p["em_pdb_id"]].append(p)

    diverse: list[dict] = []
    for em_id, partners in per_em.items():
        diverse.extend(partners[:MAX_PER_EM])

    if len(diverse) > TOTAL_CAP:
        diverse = diverse[:TOTAL_CAP]

    print(f"Diversified to {len(diverse):,} pairs across "
          f"{len(per_em):,} unique EM structures (cap {MAX_PER_EM} per EM entry)")
    raw_pairs = diverse

    # 5. Enrich with resolution
    df = enrich_pairs(raw_pairs)
    funnel["05_pairs_after_resolution_filter"] = len(df)

    if len(df) == 0:
        print("WARNING: No pairs passed resolution filter. Check API or cutoff.")
        sys.exit(1)

    # Save
    col_order = ["em_pdb_id","em_chain","xtal_pdb_id","xtal_chain",
                 "em_resolution","xtal_resolution","seq_identity"]
    for c in col_order:
        if c not in df.columns:
            df[c] = ""
    df[col_order].to_csv(OUT_TSV, sep="\t", index=False)
    print(f"\nSaved {len(df):,} pairs {OUT_TSV}")

    # Save funnel
    with open(FUNNEL_OUT, "w") as f:
        json.dump(funnel, f, indent=2)
    print(f"Funnel counts {FUNNEL_OUT}")

    
    for k, v in funnel.items():
        print(f"  {k}: {v:,}")

if __name__ == "__main__":
    main()
