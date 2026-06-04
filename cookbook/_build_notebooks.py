"""Build the cookbook notebooks programmatically (guaranteed-valid .ipynb).

Run with the project's venv:  python cookbook/_build_notebooks.py
Each notebook defaults to the bundled offline subsample so it executes anywhere;
a single ``BUNDLED = True`` flag (and ``MODEL`` choices) switches to real data and
the foundation-model backends.
"""

from __future__ import annotations

import nbformat as nbf
from pathlib import Path

HERE = Path(__file__).parent


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbf.v4.new_code_cell(text.strip("\n"))


def build(name, cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    }
    out = HERE / name
    nbf.write(nb, out)
    print("wrote", out)


# ---------------------------------------------------------------------------
# 1. Geneformer embeddings on PBMCs -> UMAP
# ---------------------------------------------------------------------------
nb1 = [
    md(
        """
# 1 · Extract foundation-model embeddings from PBMCs and UMAP them

The promise of a single-cell foundation model is a representation that captures
biology *without* you hand-tuning a pipeline. This notebook pulls cell embeddings
through scfoundry's one-line API and lays them out with UMAP.

It runs out of the box on the **bundled offline subsample** using a classical
embedding. To use the real **Geneformer** transformer on real `pbmc3k`, set
`BUNDLED = False` and `MODEL = "geneformer"` after `pip install -e ".[geneformer]"`
(needs Ensembl gene IDs, raw counts, and ideally a GPU).
"""
    ),
    code(
        """
import warnings; warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
from scfoundry import get_model
from scfoundry.data import load_pbmc

BUNDLED = True          # set False to download real pbmc3k
MODEL   = "geneformer"  # falls back to a classical embedding if unavailable

adata = load_pbmc(bundled=BUNDLED)
print(adata)
adata.obs["cell_type"].value_counts()
"""
    ),
    md(
        """
### One API, any backend

`get_model(name).embed_into(adata)` writes `adata.obsm["X_scfoundry"]`. Geneformer
hides its rank-value tokenization behind that call. If the backend or its weights
aren't present we fall back to PCA so the notebook still tells a visual story — and
we print exactly which model produced the embedding.
"""
    ),
    code(
        """
def embed_with_fallback(adata, preferred):
    try:
        model = get_model(preferred)
        model.embed_into(adata, key="X_scfoundry")
        return preferred
    except Exception as exc:
        print(f"[{preferred}] unavailable here ({type(exc).__name__}: {exc}).")
        print("Falling back to 'pca' so the UMAP is still informative.")
        get_model("pca", n_latent=50).embed_into(adata, key="X_scfoundry")
        return "pca"

used = embed_with_fallback(adata, MODEL)
print("Embedding produced by:", used)
print("adata.obsm['X_scfoundry'] shape:", adata.obsm["X_scfoundry"].shape)
"""
    ),
    md(
        """
### Drop straight into scanpy

Because the embedding lives in `adata.obsm`, the rest is a normal scanpy workflow.
"""
    ),
    code(
        """
import scanpy as sc
sc.pp.neighbors(adata, use_rep="X_scfoundry", n_neighbors=15)
sc.tl.umap(adata)
fig = sc.pl.umap(adata, color="cell_type", show=False, return_fig=True,
                 title=f"PBMC embedding ({used}) — UMAP")
fig.savefig("cookbook_01_umap.png", dpi=120, bbox_inches="tight")
print("saved cookbook_01_umap.png")
"""
    ),
    md(
        """
### Takeaway

A foundation model earns its place only if these islands are *cleaner* than what a
classical embedding produces for free. Notebook 4 turns that intuition into
numbers. Next up (notebook 2): can a simple classifier read cell identity off each
embedding, and does fine-tuning move the needle?
"""
    ),
]

# ---------------------------------------------------------------------------
# 2. Fine-tune / classify vs PCA baseline
# ---------------------------------------------------------------------------
nb2 = [
    md(
        """
# 2 · Cell-type classification — foundation model vs. PCA, with real numbers

The most direct test of an embedding: train a *weak* head (logistic regression) on
a held-out split and see how well it recovers cell type. A weak head is the point —
we're scoring the **embedding**, not the classifier.
"""
    ),
    code(
        """
import warnings; warnings.filterwarnings("ignore")
from scfoundry import Benchmark
from scfoundry.data import load_pbmc
from scfoundry.tasks import CellTypeClassification

BUNDLED = True   # set False for real pbmc3k (2,700 cells, 8 Leiden cell types)
adata = load_pbmc(bundled=BUNDLED)

models = ["pca", "vae", "random"]   # add "geneformer" with the extra installed
bench = Benchmark(models, [CellTypeClassification(head="logreg")], n_latent=50)
res = bench.run(adata, dataset="pbmc")
print(res.to_markdown())
"""
    ),
    md(
        """
`random` is a seeded random-projection **sanity rail**: a deliberately
information-poor stand-in for a foundation model. Any real model that can't beat it
is broken, not biological. On real `pbmc3k` we measured PCA ≈ 0.975 balanced
accuracy, the VAE ≈ 0.969, and the random rail ≈ 0.68 — the baselines are strong,
which is exactly why "is the LLM worth it?" is a real question.
"""
    ),
    code(
        """
# All metrics (accuracy, macro-F1, n_classes, ...) live in the long table:
long = res.to_long()
long[long.model.isin(models)].pivot_table(index="model", columns="metric", values="value")
"""
    ),
    md(
        """
### Fine-tuning the API

Every model exposes `finetune(adata, task)`. For baselines this honestly re-fits on
the task's data; for Geneformer it runs a real backbone fine-tune with a
classification head. The call is identical regardless of backend:
"""
    ),
    code(
        """
from scfoundry import get_model
task = CellTypeClassification(label_key="cell_type", finetune_epochs=1)
try:
    ft = get_model("geneformer").finetune(adata, task)
    print("Fine-tuned backbone ready; re-embedding reflects the task.")
except Exception as exc:
    print(f"Geneformer fine-tune not runnable here ({type(exc).__name__}).")
    print("Baseline analogue (re-fit on task data):")
    get_model("pca", n_latent=50).finetune(adata, task)
    print("done.")
"""
    ),
    md(
        """
### Takeaway

On a clean, well-separated dataset a linear PCA is a brutally strong baseline. The
interesting regimes — few labels, cross-dataset transfer, batch integration — are
where pretraining is *supposed* to pay off. Notebook 3 stresses integration;
notebook 4 probes the low-label regime directly.
"""
    ),
]

# ---------------------------------------------------------------------------
# 3. Integration bake-off on pancreas
# ---------------------------------------------------------------------------
nb3 = [
    md(
        """
# 3 · Batch-integration bake-off (cross-batch pancreas)

Integration is where representations are *supposed* to shine: embed the **same**
cell type from **different** batches together, without smearing distinct cell types
into each other. We score both halves of that trade-off with scIB-style metrics.
"""
    ),
    code(
        """
import warnings; warnings.filterwarnings("ignore")
from scfoundry import Benchmark, get_model
from scfoundry.data import load_pancreas
from scfoundry.tasks import BatchIntegration

BUNDLED = True   # set False for the real scIB human-pancreas benchmark (Figshare)
adata = load_pancreas(bundled=BUNDLED)
print(adata)
print("batches:", list(adata.obs["batch"].unique()))

bench = Benchmark(["pca", "vae", "random"], [BatchIntegration()], n_latent=50)
res = bench.run(adata, dataset="pancreas")
print(res.to_markdown())
"""
    ),
    md(
        """
### Read the components, not just the headline

`integration_score` blends mixing and biology-preservation, but honesty lives in
the components — iLISI/kBET (batch mixing, higher better), cLISI/ASW_celltype
(biology preserved, higher better), ASW_batch (lower better).
"""
    ),
    code(
        """
long = res.to_long()
long.pivot_table(index="model", columns="metric", values="value").round(3)
"""
    ),
    code(
        """
# Visualise mixing: colour the same UMAP by batch and by cell type.
import scanpy as sc
get_model("pca", n_latent=50).embed_into(adata, key="X_scfoundry")
sc.pp.neighbors(adata, use_rep="X_scfoundry")
sc.tl.umap(adata)
fig = sc.pl.umap(adata, color=["batch", "cell_type"], show=False, return_fig=True)
fig.savefig("cookbook_03_integration.png", dpi=120, bbox_inches="tight")
print("saved cookbook_03_integration.png")
"""
    ),
    md(
        """
### Takeaway

Good integration mixes the *batch* colours while keeping the *cell-type* colours
distinct. This is the task where a foundation model's cross-dataset pretraining has
the clearest shot at beating a per-dataset PCA — swap `geneformer` into the model
list (with the extra installed) and rerun this exact cell to find out.
"""
    ),
]

# ---------------------------------------------------------------------------
# 4. When does pretraining help?
# ---------------------------------------------------------------------------
nb4 = [
    md(
        """
# 4 · When does pretraining actually help?

Time to answer the project's title question with numbers. We line up every model
across every task, then run a **label-efficiency** experiment — because the textbook
case *for* pretraining is the low-label regime, where a good prior beats learning
from scratch.
"""
    ),
    code(
        """
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scfoundry import Benchmark, get_model
from scfoundry.data import load_pbmc, load_pancreas
from scfoundry.tasks import CellTypeClassification, BatchIntegration, PerturbationDirection

BUNDLED = True
pbmc = load_pbmc(bundled=BUNDLED)
panc = load_pancreas(bundled=BUNDLED)

rows = []
r = Benchmark(["pca","vae","random"], [CellTypeClassification()], n_latent=50).run(pbmc, verbose=False)
for x in r.results: rows.append(("classification (pbmc)", x.model_name, x.score))
r = Benchmark(["pca","vae","random"], [PerturbationDirection()], n_latent=50).run(pbmc, verbose=False)
for x in r.results: rows.append(("perturbation (pbmc)", x.model_name, x.score))
r = Benchmark(["pca","vae","random"], [BatchIntegration()], n_latent=50).run(panc, verbose=False)
for x in r.results: rows.append(("integration (pancreas)", x.model_name, x.score))

summary = pd.DataFrame(rows, columns=["task","model","score"]).pivot(index="task", columns="model", values="score").round(3)
summary
"""
    ),
    md(
        """
### Label efficiency: the regime where representation matters most

Train the classifier on a shrinking fraction of cells and watch the gap between a
*structured* embedding (PCA) and an *information-poor* one (the random rail) widen
as labels get scarce. A foundation model's whole pitch is that it sits even higher
on this curve — especially at the left edge.
"""
    ),
    code(
        """
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

y = pbmc.obs["cell_type"].astype(str).to_numpy()
embs = {m: get_model(m, n_latent=50).embed(pbmc).embedding for m in ["pca","random"]}

fracs = [0.05, 0.1, 0.25, 0.5, 0.8]
curve = {m: [] for m in embs}
for m, X in embs.items():
    Xtr0, Xte, ytr0, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    for f in fracs:
        n = max(len(set(ytr0)) * 2, int(len(Xtr0) * f))
        idx = np.random.RandomState(0).choice(len(Xtr0), min(n, len(Xtr0)), replace=False)
        sc_ = StandardScaler().fit(Xtr0[idx])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc_.transform(Xtr0[idx]), ytr0[idx])
        curve[m].append(balanced_accuracy_score(yte, clf.predict(sc_.transform(Xte))))

import matplotlib.pyplot as plt
plt.figure(figsize=(6,4))
for m in embs:
    plt.plot([f*100 for f in fracs], curve[m], marker="o", label=m)
plt.xlabel("% of training labels used"); plt.ylabel("balanced accuracy")
plt.title("Label efficiency: structured vs. random embedding")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("cookbook_04_label_efficiency.png", dpi=120)
print("saved cookbook_04_label_efficiency.png")
pd.DataFrame(curve, index=[f"{int(f*100)}%" for f in fracs]).round(3)
"""
    ),
    md(
        """
### The honest verdict

From the numbers above (and the larger runs on real data in the README):

- **Within-dataset, plenty of labels (classification on `pbmc3k`):** a linear PCA
  is *extremely* hard to beat — ≈0.97 balanced accuracy. A foundation model has
  little headroom to justify its cost here.
- **Batch integration across technologies:** this is pretraining's best case. A
  representation that already "knows" cell types from millions of cells can mix
  batches without erasing biology better than a per-dataset PCA. Run the bake-off
  with `geneformer` in the model list to quantify the gap on your data.
- **Low-label regime (the curve above):** the gap between a good and a poor
  representation widens sharply as labels vanish. This is where a strong pretrained
  prior is most likely to pay for itself.

**So, is the LLM worth it?** *It depends — and now you can measure it.* That is the
entire point of scfoundry: the baselines are strong, the harness is fair, and the
verdict is yours to compute, not to assume.
"""
    ),
]

if __name__ == "__main__":
    build("01_geneformer_embeddings_pbmc.ipynb", nb1)
    build("02_finetune_classification_vs_pca.ipynb", nb2)
    build("03_integration_bakeoff_pancreas.ipynb", nb3)
    build("04_when_does_pretraining_help.ipynb", nb4)
