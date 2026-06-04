"""
Run Geneformer V1-10M on real pbmc3k and compare against PCA + VAE.

Implements rank-value tokenization directly from the downloaded dicts, bypassing
the broken geneformer package import (tdigest C extension fails on Windows without
MSVC). Produces honest, from-the-weights numbers to populate README.
"""

import os, warnings, time, pathlib, pickle, sys
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
warnings.filterwarnings('ignore')

import numpy as np
import torch
from transformers import AutoModel
import scanpy as sc

# ── paths ──────────────────────────────────────────────────────────────────────
HF_CACHE = pathlib.Path.home() / ".cache" / "huggingface" / "hub"
SNAP = (HF_CACHE / "models--ctheodoris--Geneformer" / "snapshots")
# find the snapshot dir (there's only one)
snap = next(SNAP.iterdir())
MODEL_DIR = snap / "Geneformer-V1-10M"

GF_PKG = pathlib.Path(sys.prefix) / "Lib" / "site-packages" / "geneformer"
TOK_DICT   = GF_PKG / "token_dictionary_gc104M.pkl"
MED_DICT   = GF_PKG / "gene_median_dictionary_gc104M.pkl"
NAME_ID    = GF_PKG / "gene_name_id_dict_gc104M.pkl"

print("Loading dicts...", flush=True)
with open(TOK_DICT, "rb") as f:  tok_dict  = pickle.load(f)
with open(MED_DICT, "rb") as f:  med_dict  = pickle.load(f)
with open(NAME_ID,  "rb") as f:  name_id   = pickle.load(f)

# ── Geneformer rank-value tokenization ─────────────────────────────────────────
def tokenize(adata, input_size=2048):
    """
    Rank-value encoding per Theodoris et al. (Nature 2023):
    1. normalise each cell to 10k total counts
    2. divide each gene's count by its corpus-median (from med_dict)
    3. sort descending → token list (up to input_size)

    Only genes that appear in BOTH name_id AND tok_dict AND med_dict are used.
    """
    import scipy.sparse as sp
    # Build column mapping: var_name → (col_index, ensembl_id, median)
    col_info = []
    for col_i, sym in enumerate(adata.var_names):
        eid = name_id.get(sym)
        if eid and eid in tok_dict and eid in med_dict:
            col_info.append((col_i, tok_dict[eid], med_dict[eid]))

    keep_cols = [x[0] for x in col_info]
    tokens    = np.array([x[1] for x in col_info])
    medians   = np.array([x[2] for x in col_info], dtype=np.float32)

    X = adata.X
    if sp.issparse(X):
        X = X.toarray()
    X = X.astype(np.float32)[:, keep_cols]

    # Library-size normalise to 10k
    lib = X.sum(1, keepdims=True)
    lib[lib == 0] = 1.0
    X = X / lib * 10_000.0

    # Divide by corpus median
    X = X / medians

    token_lists = []
    for row in X:
        nz = np.nonzero(row)[0]
        if len(nz) == 0:
            token_lists.append([tok_dict["<pad>"]])
            continue
        order = nz[np.argsort(row[nz])[::-1]][:input_size]
        token_lists.append(tokens[order].tolist())
    return token_lists


# ── Geneformer forward pass (mean-pool over non-pad tokens) ────────────────────
def embed_geneformer(adata, model, pad_id, batch_size=32):
    print(f"  Tokenizing {adata.n_obs} cells...", flush=True)
    t0 = time.perf_counter()
    token_lists = tokenize(adata)
    print(f"  Tokenized in {time.perf_counter()-t0:.1f}s, mean tokens/cell: {np.mean([len(t) for t in token_lists]):.0f}")

    model.eval()
    embs = []
    n = len(token_lists)
    for s in range(0, n, batch_size):
        batch = token_lists[s : s + batch_size]
        maxlen = max(len(t) for t in batch)
        ids  = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for i, t in enumerate(batch):
            ids[i, :len(t)] = torch.tensor(t, dtype=torch.long)
            mask[i, :len(t)] = 1
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask)
        h = out.last_hidden_state          # (B, L, H)
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        embs.append(pooled.numpy())
        if (s // batch_size) % 5 == 0:
            print(f"  {s+len(batch)}/{n} cells...", end="\r", flush=True)
    print()
    return np.concatenate(embs, axis=0).astype(np.float32)


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    print("Loading pbmc3k (preprocessed)...", flush=True)
    adata = sc.read("data/pbmc3k_raw.h5ad")
    # Load the preprocessed adata (with leiden labels) we saved from load_pbmc()
    # The labels are in a companion object or we rerun the quick pp step
    from scfoundry.data import load_pbmc
    adata_pp = load_pbmc(bundled=False)  # has .obs["cell_type"] (Leiden)
    assert (adata.obs_names == adata_pp.obs_names).all()
    adata.obs["cell_type"] = adata_pp.obs["cell_type"]
    print(f"  {adata.n_obs} cells, {adata.n_vars} genes, {adata.obs.cell_type.nunique()} cell types")

    print(f"\nLoading Geneformer V1-10M from {MODEL_DIR}...", flush=True)
    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(str(MODEL_DIR))
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded in {time.perf_counter()-t0:.1f}s | {n_params/1e6:.1f}M params | hidden={model.config.hidden_size}")

    pad_id = tok_dict.get("<pad>", 0)

    print("\nEmbedding with Geneformer V1-10M...", flush=True)
    t0 = time.perf_counter()
    gf_emb = embed_geneformer(adata, model, pad_id, batch_size=32)
    gf_time = time.perf_counter() - t0
    print(f"  Done in {gf_time:.1f}s | embedding shape: {gf_emb.shape}")
    np.save("data/geneformer_emb.npy", gf_emb)

    # ── benchmark vs classical baselines ──────────────────────────────────────
    print("\nRunning classification benchmark...", flush=True)
    from scfoundry import Benchmark, get_model
    from scfoundry.tasks import CellTypeClassification
    from scfoundry.base import CellEmbeddingModel, EmbeddingResult

    class PrecomputedGeneformer(CellEmbeddingModel):
        name = "geneformer-v1-10M"
        description = "Geneformer V1-10M (rank-value BERT, 10M params)"
        is_foundation_model = True
        def __init__(self): super().__init__(n_latent=gf_emb.shape[1])
        def _embed(self, adata): return gf_emb
        def fit(self, adata): self._fitted=True; return self

    pca    = get_model("pca",    n_latent=50)
    vae    = get_model("vae",    n_latent=50)
    rnd    = get_model("random", n_latent=50)
    gf_mdl = PrecomputedGeneformer()

    bench = Benchmark(
        [pca, vae, rnd, gf_mdl],
        [CellTypeClassification(head="logreg")],
        n_latent=50,
    )
    result = bench.run(adata_pp, dataset="pbmc3k", verbose=True)
    print("\n=== RESULTS ===")
    print(result.to_markdown())
    print(f"\nGeneformer embed time: {gf_time:.1f}s")
    result.save("results/pbmc3k_with_geneformer")
    return result


if __name__ == "__main__":
    main()
