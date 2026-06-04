# scfoundry cookbook

Four runnable, narrated notebooks that walk the project's central question —
**"is the foundation model worth it?"** — from a single embedding to an honest
verdict.

| # | notebook | what it shows |
|---|----------|---------------|
| 1 | [`01_geneformer_embeddings_pbmc.ipynb`](01_geneformer_embeddings_pbmc.ipynb) | Extract embeddings through the one-line API and UMAP them; the Geneformer code path with a graceful fallback. |
| 2 | [`02_finetune_classification_vs_pca.ipynb`](02_finetune_classification_vs_pca.ipynb) | Cell-type classification, foundation model vs. PCA, with real accuracy numbers; the `finetune` API. |
| 3 | [`03_integration_bakeoff_pancreas.ipynb`](03_integration_bakeoff_pancreas.ipynb) | Batch-integration bake-off with the scIB-style metric components, not just the headline. |
| 4 | [`04_when_does_pretraining_help.ipynb`](04_when_does_pretraining_help.ipynb) | The synthesis: every model × every task, plus a label-efficiency curve, and the honest verdict. |

## Running them

Every notebook **runs out of the box** on the tiny bundled subsample — no
downloads, no GPU:

```bash
pip install -e ".[dev]"
python -m ipykernel install --user --name scfoundry-venv     # once
jupyter lab cookbook/        # or: open in VS Code
```

Two switches turn each notebook into a real experiment:

- **`BUNDLED = False`** → downloads the real public dataset (pbmc3k / scIB pancreas).
- **`MODEL = "geneformer"`** (notebook 1) or adding `"geneformer"` to the model list
  → runs the real foundation model, after `pip install -e ".[geneformer]"`.

When a foundation-model backend isn't installed, the notebooks fall back to a
classical embedding and print exactly what ran — so they never break, and you
always know whether you're looking at the transformer or the baseline.

## Regenerating

The notebooks are built from a single script so they stay consistent:

```bash
python cookbook/_build_notebooks.py        # regenerate the .ipynb files
```
