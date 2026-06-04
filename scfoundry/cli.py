"""Command-line interface: ``scfoundry <command>``.

    scfoundry list-models
    scfoundry datasets
    scfoundry embed --model pca --data pbmc --bundled --out emb.npy
    scfoundry benchmark --models pca,vae,random --tasks classification,perturbation \
        --data pbmc --bundled --out results/
    scfoundry plot --models pca,vae,random --data pbmc --bundled --out umap.png

Designed so the whole harness is drivable without writing Python -- handy for
sweeps and for the cookbook's reproducibility commands.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .base import available_models, get_model

app = typer.Typer(
    add_completion=False,
    help="scfoundry: a unified, honest harness for single-cell foundation models.",
    no_args_is_help=True,
)
console = Console()


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _load_data(data: str, bundled: bool, n_cells: Optional[int]):
    """Resolve --data to an AnnData: a builtin name, or a path to an .h5ad."""
    from .data import load_pancreas, load_pbmc

    if data == "pbmc":
        return load_pbmc(bundled=bundled, n_cells=n_cells)
    if data == "pancreas":
        return load_pancreas(bundled=bundled, n_cells=n_cells)
    p = Path(data)
    if p.exists():
        import anndata as ad

        adata = ad.read_h5ad(p)
        if n_cells and adata.n_obs > n_cells:
            adata = adata[:n_cells].copy()
        return adata
    raise typer.BadParameter(
        f"--data must be 'pbmc', 'pancreas', or a path to an .h5ad (got {data!r})"
    )


def _build_tasks(names: list[str]):
    """Map task names to configured Task instances with conventional obs keys."""
    from .tasks import (
        BatchIntegration,
        CellTypeClassification,
        PerturbationDirection,
    )

    factory = {
        "classification": lambda: CellTypeClassification(label_key="cell_type"),
        "integration": lambda: BatchIntegration(
            batch_key="batch", label_key="cell_type"
        ),
        "perturbation": lambda: PerturbationDirection(condition_key="condition"),
    }
    tasks = []
    for n in names:
        n = n.strip()
        if n not in factory:
            raise typer.BadParameter(
                f"unknown task {n!r}; choose from {list(factory)}"
            )
        tasks.append(factory[n]())
    return tasks


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
@app.command()
def version():
    """Print the scfoundry version."""
    console.print(f"scfoundry {__version__}")


@app.command(name="list-models")
def list_models():
    """List every registered embedding model."""
    table = Table(title="scfoundry models")
    table.add_column("name", style="bold cyan")
    table.add_column("description")
    for name, desc in available_models().items():
        table.add_row(name, desc)
    console.print(table)


@app.command()
def datasets():
    """List the built-in datasets."""
    table = Table(title="scfoundry datasets")
    table.add_column("name", style="bold cyan")
    table.add_column("tasks")
    table.add_column("real source")
    table.add_row("pbmc", "classification, perturbation", "scanpy pbmc3k (10x)")
    table.add_row("pancreas", "integration", "scIB human pancreas (Figshare)")
    console.print(table)
    console.print("Add --bundled to use the tiny offline subsamples.")


@app.command()
def embed(
    model: str = typer.Option(..., help="registered model name, e.g. pca"),
    data: str = typer.Option("pbmc", help="pbmc | pancreas | path/to.h5ad"),
    bundled: bool = typer.Option(False, help="use the bundled offline subsample"),
    out: Path = typer.Option("embedding.npy", help="output .npy or .h5ad path"),
    key: str = typer.Option("X_scfoundry", help="obsm key when writing .h5ad"),
    n_latent: int = typer.Option(50),
    n_cells: Optional[int] = typer.Option(None, help="optional cell cap"),
):
    """Embed a dataset with one model; save .npy or write into adata.obsm."""
    import numpy as np

    adata = _load_data(data, bundled, n_cells)
    mdl = get_model(model, n_latent=n_latent)
    console.print(f"Embedding {adata.n_obs} cells x {adata.n_vars} genes with {model}...")
    result = mdl.embed(adata)
    if str(out).endswith(".h5ad"):
        adata.obsm[key] = result.embedding
        adata.write(out)
        console.print(f"Wrote adata.obsm[{key!r}] -> {out}")
    else:
        np.save(out, result.embedding)
        console.print(f"Saved embedding {result.embedding.shape} -> {out}")


@app.command()
def benchmark(
    models: str = typer.Option("pca,vae,random", help="comma-separated model names"),
    tasks: str = typer.Option(
        "classification", help="comma-separated: classification,integration,perturbation"
    ),
    data: str = typer.Option("pbmc", help="pbmc | pancreas | path/to.h5ad"),
    bundled: bool = typer.Option(False, help="use the bundled offline subsample"),
    out: Optional[Path] = typer.Option(None, help="directory to write result tables"),
    n_latent: int = typer.Option(50),
    n_cells: Optional[int] = typer.Option(None),
):
    """Run models x tasks and print (and optionally save) the results table."""
    from .benchmark import Benchmark

    adata = _load_data(data, bundled, n_cells)
    model_names = [m.strip() for m in models.split(",") if m.strip()]
    task_objs = _build_tasks(tasks.split(","))
    console.print(
        f"Benchmarking [{', '.join(model_names)}] x "
        f"[{', '.join(t.name for t in task_objs)}] on {data} "
        f"({adata.n_obs} cells)\n"
    )
    bench = Benchmark(models=model_names, tasks=task_objs, n_latent=n_latent)
    result = bench.run(adata, dataset=data)
    console.print("\n[bold]Results[/bold] (primary metric per task):")
    console.print(result.to_markdown())
    if result.errors:
        console.print(f"\n[yellow]{len(result.errors)} cell(s) skipped:[/yellow]")
        for e in result.errors:
            console.print(f"  - {e['model']} / {e['task']}: {e['error']}")
    if out is not None:
        path = result.save(out)
        console.print(f"\nSaved tables to {path}/")


@app.command()
def plot(
    models: str = typer.Option("pca,vae,random"),
    data: str = typer.Option("pbmc"),
    bundled: bool = typer.Option(False),
    color: str = typer.Option("cell_type"),
    out: Path = typer.Option("umap_comparison.png"),
    n_latent: int = typer.Option(50),
    n_cells: Optional[int] = typer.Option(None),
):
    """Render a side-by-side UMAP comparison of model embeddings."""
    from .plotting import compare_embeddings

    adata = _load_data(data, bundled, n_cells)
    model_names = [m.strip() for m in models.split(",") if m.strip()]
    console.print(f"Plotting UMAPs for {model_names} on {data}...")
    compare_embeddings(
        adata, model_names, color=color, out_path=out, n_latent=n_latent
    )
    console.print(f"Saved figure -> {out}")


if __name__ == "__main__":  # pragma: no cover
    app()
