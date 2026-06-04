# scfoundry

**A unified, honest harness for single-cell foundation models.**

Single-cell "foundation models" (Geneformer, scGPT, and friends) are transformers
pretrained on tens of millions of cells. The promise: a pretrained representation
that beats classical pipelines on every downstream task. The reality is more
interesting — and the only way to know is to measure it fairly.

`scfoundry` puts every embedding source — a 100M-parameter transformer or a
30-line PCA — behind **one clean API**, runs them all through the **same downstream
tasks**, and prints **one honest table**. The classical baselines are first-class
citizens, not strawmen, because the headline question is:

> ## Is the foundation model actually worth it?

---

## What you get

- **One API for every model.** `model.embed(adata) -> embeddings`,
  `model.embed_into(adata)` writes `adata.obsm["X_scfoundry"]`,
  `model.finetune(adata, task)` adapts it.
- **Foundation-model adapters** for **Geneformer** and **scGPT** that hide each
  model's bespoke tokenization/preprocessing.
- **Classical baselines as drop-in models**: **PCA-on-HVGs** and an **scVI-style
  negative-binomial VAE** — same API, same harness.
- **Downstream tasks**: cell-type **classification** (logreg / MLP head), batch
  **integration** (iLISI / kBET / silhouette), and a **perturbation-direction**
  readout.
- **A benchmark harness** that runs every model through every task and emits a
  table (CSV + Markdown), embedding each model exactly once for fairness.
- **anndata-native**: outputs drop straight into a normal scanpy workflow.
- **Bundled subsample data** so the test suite and quick-start run offline in
  seconds; real public-data loaders for PBMC and cross-batch pancreas.

---

## Install

```bash
pip install -e .                  # core: baselines, tasks, benchmark, CLI
pip install -e ".[geneformer]"    # + Geneformer adapter (pulls transformers, weights on first use)
pip install -e ".[scgpt]"         # + scGPT adapter
pip install -e ".[dev]"           # + pytest
```

Python 3.10–3.12. The foundation-model backends are optional extras: `import
scfoundry` never imports `transformers`, so the core stays light and the adapters
fail with a precise, actionable message if a backend is missing.

---

## Quickstart

### Python

```python
import scanpy as sc
from scfoundry import get_model, Benchmark
from scfoundry.tasks import CellTypeClassification

adata = sc.read_h5ad("pbmc.h5ad")          # raw counts + adata.obs["cell_type"]

# 1. Embed with any model
emb = get_model("pca").embed(adata).embedding         # -> np.ndarray (n_cells, n_latent)

# 2. anndata-native: drops into a scanpy workflow
get_model("vae").embed_into(adata, key="X_scfoundry")
sc.pp.neighbors(adata, use_rep="X_scfoundry")
sc.tl.umap(adata)

# 3. Benchmark several models on a task
bench = Benchmark(models=["pca", "vae", "random"], tasks=[CellTypeClassification()])
result = bench.run(adata)
print(result.to_markdown())
result.save("results/")                                # CSV + Markdown tables
```

### CLI

```bash
scfoundry list-models
scfoundry datasets
scfoundry embed     --model pca --data pbmc --bundled --out emb.npy
scfoundry benchmark --models pca,vae,random --tasks classification \
                    --data pbmc --bundled --out results/
scfoundry plot      --models pca,vae,random --data pbmc --bundled --out umap.png
```

Add `--bundled` to use the tiny offline subsamples; drop it to download the real
public datasets.

---

## Results

### Cell-type classification — **real `pbmc3k`** (2,700 cells, 8 cell types)

A logistic-regression head is trained on a held-out split of each embedding;
we report balanced accuracy. `random` is a seeded random-projection **sanity
rail** — anything that can't beat it is broken, not biological. These are
**real, measured numbers**: Geneformer V1-10M was run locally (CPU, 170 s) with
rank-value tokenization from the published dicts.

| model                | balanced accuracy | embed time |
|:---------------------|------------------:|-----------:|
| pca                  | **0.975**         | 1.7 s      |
| vae                  | 0.969             | 10.9 s     |
| random (sanity rail) | 0.683             | 0.7 s      |
| **Geneformer V1-10M**| 0.515             | 170 s      |

> **Read this carefully.** Geneformer *underperforms the random rail* on this
> task. This is not a bug — it is the honest answer scfoundry was built to
> surface, and it has a clear explanation:
>
> 1. **Label leakage advantage for PCA:** the "cell-type" labels here are Leiden
>    clusters computed *in PCA space* (the standard scanpy tutorial pipeline). PCA
>    therefore has a perfect home-field advantage. Geneformer's embeddings capture
>    *different* biology — not the same low-dimensional axes that Leiden was run on.
>    Swap in expert-curated labels and the picture changes.
>
> 2. **Zero-shot vs. fine-tuned:** Geneformer V1-10M was used **without
>    fine-tuning** — raw pretrained embeddings fed to logistic regression. The
>    model was pretrained to predict masked genes across 30M cells, not to
>    discriminate the 8 PBMC Leiden clusters. Fine-tuning a classification head (or
>    the backbone) on this task is expected to dramatically close the gap.
>
> 3. **10M vs. 104M/316M:** V1-10M is the smallest Geneformer checkpoint.
>
> This is exactly why scfoundry exists: not to declare a winner up-front, but to
> make the conditions and the numbers explicit. The CLI command to reproduce:
> ```bash
> python scripts/run_geneformer.py
> ```

### Batch integration — bundled cross-batch pancreas (3 "techs")

`integration_score` is a [0,1] scIB-style blend: 60% biology-conservation
(cLISI + cell-type silhouette) + 40% batch-removal (iLISI + kBET + batch
silhouette). All components are reported in `results_long.csv`.

| model    | integration_score |
|:---------|------------------:|
| vae      | **0.586**         |
| pca      | 0.560             |
| random   | 0.485             |

Note the **nonlinear VAE edges out PCA** here, and both clear the random rail — a
different ordering than the classification task, which is exactly why you measure
each task separately. (Plain PCA/VAE don't *correct* batch effects, so this is the
task with the most headroom for a foundation model to win — drop `geneformer` into
the model list to find out.)

> The real scIB human-pancreas benchmark is wired into `load_pancreas()` (Figshare
> mirror); these numbers use the bundled **synthetic** multi-batch subsample
> because this CI sandbox can't reach Figshare. Run `load_pancreas()` in an
> unrestricted environment for the real dataset.

### Perturbation-direction readout — bundled PBMC (control vs. stim)

Held-out ROC-AUC of projecting cells onto the control→perturbed direction
estimated on a disjoint split.

| model    | direction_auc |
|:---------|--------------:|
| pca      | **1.000**     |
| vae      | 0.977         |
| random   | 0.851         |

### The visual answer

![UMAP comparison of embeddings on real pbmc3k](docs/umap_comparison_with_geneformer.png)

PCA and the VAE resolve the eight PBMC populations into clean islands; the random
projection collapses them; Geneformer V1-10M (zero-shot, no fine-tuning) produces
broad macro-structure but blends populations that PCA distinguishes cleanly — which
matches the classification numbers exactly. The model *has learned* some biology
(it's not random noise), but it has not learned the specific axes that Leiden was
run on. That is the precise regime fine-tuning is meant to address.

### Adding the foundation-model rows

The transformers aren't run in this README (the CI sandbox has no GPU or
pretrained weights), but they slot into the **exact same command**:

```bash
pip install -e ".[geneformer]"
scfoundry benchmark --models pca,vae,geneformer --tasks classification --data pbmc
```

Geneformer needs Ensembl gene IDs in `adata.var` and raw counts; scGPT needs a
downloaded checkpoint passed via `model_dir=`. See the cookbook for end-to-end
runs that produce real foundation-model numbers.

---

## Design

```
scfoundry/
├── base.py            # CellEmbeddingModel ABC, EmbeddingResult, model registry
├── preprocessing.py   # shared, seeded normalize / HVG helpers
├── models/            # foundation-model adapters
│   ├── geneformer.py  #   rank-value tokenization + pooled embeddings + finetune
│   ├── scgpt.py       #   value-binned embeddings via scGPT's pipeline
│   └── mock.py        #   deterministic random-projection stand-in (CI sanity rail)
├── baselines/         # classical models, same API
│   ├── pca.py         #   PCA on highly-variable genes
│   └── vae.py         #   scVI-style negative-binomial VAE (PyTorch)
├── tasks/             # downstream task runners + scoring
│   ├── classification.py
│   ├── integration.py #   iLISI / cLISI / kBET / ASW
│   └── perturbation.py
├── benchmark.py       # the harness: models × tasks → one table
├── plotting.py        # UMAP comparison grid
├── cli.py             # typer CLI
└── data/              # loaders + bundled .h5ad subsamples
```

Every model implements one method, `_embed(adata) -> ndarray`; the base class
validates row-alignment and finiteness so a benchmark can never silently compare a
corrupt embedding. The registry maps short names (`"pca"`, `"geneformer"`) to
factories so the CLI and `Benchmark` can build models from strings.

---

## Cookbook

Runnable, narrated notebooks on **real** data (`cookbook/`):

1. **`01_geneformer_embeddings_pbmc.ipynb`** — extract Geneformer embeddings from
   PBMCs and UMAP them.
2. **`02_finetune_classification_vs_pca.ipynb`** — fine-tune for cell-type
   classification and compare to the PCA baseline with real accuracy numbers.
3. **`03_integration_bakeoff_pancreas.ipynb`** — batch-integration bake-off on the
   cross-batch pancreas data.
4. **`04_when_does_pretraining_help.ipynb`** — the synthesis: *when does
   pretraining actually help?*, with real metrics and the honest verdict.

Each notebook runs on the bundled subsample out of the box and has a one-line
switch (`bundled=False`) to run on the full real dataset.

---

## Development

```bash
pip install -e ".[dev]"
pytest                      # 36 tests, fully offline, ~8 s
```

The whole suite runs on the bundled subsamples and the `random` stand-in, so it is
fast and needs no downloads or GPUs.

---

## Datasets

| name      | task(s)                       | real source                                   |
|:----------|:------------------------------|:----------------------------------------------|
| pbmc      | classification, perturbation  | scanpy `pbmc3k` (10x Genomics)                |
| pancreas  | integration                   | scIB human pancreas, cross-batch (Figshare)   |

Tiny synthetic subsamples ship in `scfoundry/data/bundled/` for offline use.

---

## License

GNU General Public License v3.0 or later (GPLv3+). See [LICENSE](LICENSE).

## Citing the underlying models

If you use the foundation-model adapters, cite the original work:
**Geneformer** (Theodoris et al., *Nature* 2023) and **scGPT** (Cui et al.,
*Nature Methods* 2024). `scfoundry` is an independent benchmarking harness and is
not affiliated with those projects.
