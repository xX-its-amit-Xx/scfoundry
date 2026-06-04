"""A compact scVI-style variational autoencoder baseline.

This is a faithful-in-spirit (not line-for-line) reimplementation of the scVI
generative model: an encoder maps log-library-normalised counts to a Gaussian
latent ``z``; a decoder maps ``z`` back to the parameters of a negative-binomial
count distribution. We train with the ELBO (NB reconstruction + KL to N(0, I)).

It is intentionally small and CPU-friendly so it runs in CI on the bundled data,
yet it captures the thing that makes VAEs interesting as a baseline: a *nonlinear*
latent space with an explicit count likelihood, unlike PCA's linear Gaussian one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..base import CellEmbeddingModel
from ..preprocessing import select_hvgs, to_dense

if TYPE_CHECKING:  # pragma: no cover
    from anndata import AnnData


def _nb_nll(x, mu, theta, eps: float = 1e-8):
    """Negative-binomial negative log-likelihood (mean/dispersion form).

    ``mu`` is the mean, ``theta`` the inverse-dispersion. This is the same
    parameterisation scVI uses for its reconstruction term.
    """
    import torch

    log_theta_mu = torch.log(theta + mu + eps)
    return -(
        theta * (torch.log(theta + eps) - log_theta_mu)
        + x * (torch.log(mu + eps) - log_theta_mu)
        + torch.lgamma(x + theta)
        - torch.lgamma(theta)
        - torch.lgamma(x + 1)
    )


class VAEModel(CellEmbeddingModel):
    """Small negative-binomial VAE over highly-variable genes.

    Parameters mirror the knobs people actually tune: latent size, hidden width,
    epochs. Defaults are chosen so a few-thousand-cell dataset trains in seconds
    on CPU. Set ``epochs`` higher for real runs.
    """

    name = "vae"
    description = "scVI-style negative-binomial VAE (nonlinear baseline)"
    is_foundation_model = False

    def __init__(
        self,
        n_latent: int = 10,
        n_hvgs: int = 1000,
        n_hidden: int = 128,
        epochs: int = 60,
        lr: float = 1e-3,
        batch_size: int = 256,
        random_state: int = 0,
    ):
        super().__init__(n_latent=n_latent, random_state=random_state)
        self.n_hvgs = n_hvgs
        self.n_hidden = n_hidden
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self._hvg_idx: np.ndarray | None = None
        self._net = None  # built lazily once we know n_genes

    # -- network ---------------------------------------------------------------
    def _build(self, n_genes: int):
        import torch
        from torch import nn

        class _VAE(nn.Module):
            def __init__(self, n_in, n_hidden, n_latent):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(n_in, n_hidden),
                    nn.LayerNorm(n_hidden),
                    nn.ReLU(),
                    nn.Linear(n_hidden, n_hidden),
                    nn.LayerNorm(n_hidden),
                    nn.ReLU(),
                )
                self.mu = nn.Linear(n_hidden, n_latent)
                self.logvar = nn.Linear(n_hidden, n_latent)
                self.decoder = nn.Sequential(
                    nn.Linear(n_latent, n_hidden),
                    nn.LayerNorm(n_hidden),
                    nn.ReLU(),
                    nn.Linear(n_hidden, n_hidden),
                    nn.LayerNorm(n_hidden),
                    nn.ReLU(),
                )
                # Per-gene expression frequencies (softmax) scaled by library size.
                self.px_scale = nn.Linear(n_hidden, n_in)
                # Gene-specific inverse dispersion (theta), strictly positive.
                self.log_theta = nn.Parameter(torch.zeros(n_in))

            def encode(self, x):
                h = self.encoder(x)
                return self.mu(h), self.logvar(h)

            def decode(self, z, library):
                h = self.decoder(z)
                px = torch.softmax(self.px_scale(h), dim=-1)
                mu = px * library
                return mu, torch.exp(self.log_theta)

        return _VAE(n_genes, self.n_hidden, self.n_latent)

    # -- fit -------------------------------------------------------------------
    def fit(self, adata: "AnnData") -> "VAEModel":
        import torch

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self._hvg_idx = select_hvgs(adata, n_top=self.n_hvgs)
        counts = to_dense(adata.X)[:, self._hvg_idx]
        # Round in case the matrix is float counts; NB needs non-negative reals.
        counts = np.clip(np.rint(counts), 0, None).astype(np.float32)
        library = counts.sum(axis=1, keepdims=True)
        library[library == 0] = 1.0
        log_input = np.log1p(counts)  # encoder sees logged counts

        x = torch.from_numpy(counts)
        xin = torch.from_numpy(log_input)
        lib = torch.from_numpy(library)

        self._net = self._build(counts.shape[1])
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr)

        n = x.shape[0]
        bs = min(self.batch_size, n)
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for s in range(0, n, bs):
                idx = perm[s : s + bs]
                xb, xinb, libb = x[idx], xin[idx], lib[idx]
                mu_z, logvar_z = self._net.encode(xinb)
                std = torch.exp(0.5 * logvar_z)
                z = mu_z + std * torch.randn_like(std)
                mu_x, theta = self._net.decode(z, libb)
                recon = _nb_nll(xb, mu_x, theta).sum(-1).mean()
                kl = -0.5 * torch.sum(
                    1 + logvar_z - mu_z.pow(2) - logvar_z.exp(), dim=-1
                ).mean()
                loss = recon + kl
                opt.zero_grad()
                loss.backward()
                opt.step()
        self._fitted = True
        return self

    def _embed(self, adata: "AnnData") -> np.ndarray:
        import torch

        if not self._fitted or self._net is None:
            self.fit(adata)
        assert self._hvg_idx is not None and self._net is not None
        counts = to_dense(adata.X)[:, self._hvg_idx]
        counts = np.clip(np.rint(counts), 0, None).astype(np.float32)
        xin = torch.from_numpy(np.log1p(counts))
        self._net.eval()
        with torch.no_grad():
            mu_z, _ = self._net.encode(xin)
        return mu_z.cpu().numpy()
