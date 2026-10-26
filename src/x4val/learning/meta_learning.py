# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the Nvidia Source Code License-NC.
# To view a copy of this license, check out LICENSE.txt

"""Amortized meta-learning implementation of LearningAlgorithm.

Instead of pretrain-then-finetune, this learns an encoder that maps a set of
(scenario, metric) context pairs to a policy embedding, plus a predictor that
uses the policy embedding to predict metrics for new scenarios. At inference,
the context set comes from the current (paired) data.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from x4val.base import LearningAlgorithm, MetricPredictor
from x4val.cache import ModelCache, hash_training_inputs
from x4val.methods import control_variates


# ─── Internal data helpers ───────────────────────────────────────────────────


@dataclasses.dataclass
class _PolicyData:
    scenario_embs: np.ndarray  # (n, dim)
    metrics: np.ndarray  # (n,)


@dataclasses.dataclass
class _NormStats:
    X_mean: np.ndarray
    X_std: np.ndarray
    y_mean: float
    y_std: float

    @classmethod
    def from_data(cls, X: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> _NormStats:
        return cls(
            X_mean=X.mean(axis=0),
            X_std=X.std(axis=0) + eps,
            y_mean=float(y.mean()),
            y_std=float(y.std()) + eps,
        )

    def transform_X(self, X: np.ndarray) -> np.ndarray:
        return (X - self.X_mean) / self.X_std

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        return (y - self.y_mean) / self.y_std

    def inverse_y(self, y: np.ndarray) -> np.ndarray:
        return y * self.y_std + self.y_mean


# ─── Model components ───────────────────────────────────────────────────────


def _handle_3d_input(
    scenario_emb: torch.Tensor, policy_emb: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int] | None]:
    """Flatten 3D scenario embeddings for batch processing."""
    if scenario_emb.dim() == 3:
        batch, queries, dim = scenario_emb.shape
        scenario_emb = scenario_emb.view(batch * queries, dim)
        policy_emb = (
            policy_emb.unsqueeze(1).expand(-1, queries, -1).reshape(batch * queries, -1)
        )
        return scenario_emb, policy_emb, (batch, queries)
    return scenario_emb, policy_emb, None


def _restore_3d_output(
    pred: torch.Tensor, shape_info: tuple[int, int] | None
) -> torch.Tensor:
    if shape_info:
        batch, queries = shape_info
        return pred.view(batch, queries)
    return pred


class DeepSetEncoder(nn.Module):
    """DeepSets encoder: per-element MLP -> mean pool -> output MLP."""

    def __init__(
        self, scenario_dim: int, hidden_dim: int = 128, policy_emb_dim: int = 64
    ):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(scenario_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, policy_emb_dim),
        )
        self.policy_emb_dim = policy_emb_dim

    def forward(
        self,
        scenario_embs: torch.Tensor,
        metrics: torch.Tensor,
        mask: torch.Tensor | None = None,
    ):
        """
        Args:
            scenario_embs: (batch, context, dim)
            metrics: (batch, context)
            mask: (batch, context), 1=valid
        Returns:
            (batch, policy_emb_dim)
        """
        x = torch.cat([scenario_embs, metrics.unsqueeze(-1)], dim=-1)
        batch, ctx, _ = x.shape

        h = self.phi(x.view(batch * ctx, -1)).view(batch, ctx, -1)

        if mask is not None:
            h = h * mask.unsqueeze(-1)
            pooled = h.sum(dim=1) / (mask.sum(dim=1, keepdim=True) + 1e-8)
        else:
            pooled = h.mean(dim=1)

        return self.rho(pooled)


class AttentionSetEncoder(nn.Module):
    """Transformer-based encoder with learnable query for aggregation."""

    def __init__(
        self,
        scenario_dim: int,
        hidden_dim: int = 128,
        policy_emb_dim: int = 64,
        num_heads: int = 4,
    ):
        super().__init__()
        self.input_proj = nn.Linear(scenario_dim + 1, hidden_dim)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                hidden_dim, num_heads, hidden_dim * 2, 0.1, batch_first=True
            ),
            num_layers=2,
        )
        self.query = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.output_proj = nn.Linear(hidden_dim, policy_emb_dim)
        self.policy_emb_dim = policy_emb_dim

    def forward(
        self,
        scenario_embs: torch.Tensor,
        metrics: torch.Tensor,
        mask: torch.Tensor | None = None,
    ):
        batch = scenario_embs.shape[0]
        x = self.input_proj(torch.cat([scenario_embs, metrics.unsqueeze(-1)], dim=-1))
        x = torch.cat([self.query.expand(batch, -1, -1), x], dim=1)

        key_mask = None
        if mask is not None:
            key_mask = (
                torch.cat([torch.ones(batch, 1, device=mask.device), mask], dim=1) == 0
            )

        x = self.transformer(x, src_key_padding_mask=key_mask)
        return self.output_proj(x[:, 0])


class FiLMPredictor(nn.Module):
    """FiLM-conditioned predictor: policy embedding modulates hidden layers."""

    def __init__(
        self,
        scenario_dim: int,
        policy_emb_dim: int,
        hidden_dims: list[int] | None = None,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [256, 256]

        self.layers = nn.ModuleList()
        self.film_gens = nn.ModuleList()

        prev = scenario_dim
        for h in hidden_dims:
            self.layers.append(nn.Linear(prev, h))
            self.film_gens.append(nn.Linear(policy_emb_dim, h * 2))
            prev = h

        self.output = nn.Linear(hidden_dims[-1], 1)

    def forward(self, scenario_emb: torch.Tensor, policy_emb: torch.Tensor):
        scenario_emb, policy_emb, shape = _handle_3d_input(scenario_emb, policy_emb)

        x = scenario_emb
        for layer, film in zip(self.layers, self.film_gens):
            x = layer(x)
            gamma, beta = film(policy_emb).chunk(2, dim=-1)
            x = F.relu(gamma * x + beta)

        return _restore_3d_output(self.output(x).squeeze(-1), shape)


class ConcatPredictor(nn.Module):
    """Simple concat predictor: [scenario, policy] -> MLP -> metric."""

    def __init__(
        self,
        scenario_dim: int,
        policy_emb_dim: int,
        hidden_dims: list[int] | None = None,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [256, 256]

        layers: list[nn.Module] = []
        prev = scenario_dim + policy_emb_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, scenario_emb: torch.Tensor, policy_emb: torch.Tensor):
        scenario_emb, policy_emb, shape = _handle_3d_input(scenario_emb, policy_emb)
        x = torch.cat([scenario_emb, policy_emb], dim=-1)
        return _restore_3d_output(self.net(x).squeeze(-1), shape)


class SharedBackbonePredictor(nn.Module):
    """Shared backbone processes scenarios; only the head uses policy info."""

    def __init__(
        self,
        scenario_dim: int,
        policy_emb_dim: int,
        hidden_dims: list[int] | None = None,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [256, 256]

        backbone_layers: list[nn.Module] = []
        prev = scenario_dim
        for h in hidden_dims[:-1]:
            backbone_layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h

        self.backbone = (
            nn.Sequential(*backbone_layers) if backbone_layers else nn.Identity()
        )
        backbone_out = hidden_dims[-2] if len(hidden_dims) > 1 else scenario_dim

        self.head = nn.Sequential(
            nn.Linear(backbone_out + policy_emb_dim, hidden_dims[-1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[-1], 1),
        )

    def forward(self, scenario_emb: torch.Tensor, policy_emb: torch.Tensor):
        scenario_emb, policy_emb, shape = _handle_3d_input(scenario_emb, policy_emb)
        features = self.backbone(scenario_emb)
        pred = self.head(torch.cat([features, policy_emb], dim=-1)).squeeze(-1)
        return _restore_3d_output(pred, shape)


_ENCODERS = {
    "deepset": DeepSetEncoder,
    "attention": AttentionSetEncoder,
}

_PREDICTORS = {
    "film": FiLMPredictor,
    "concat": ConcatPredictor,
    "backbone": SharedBackbonePredictor,
}


class AmortizedMetaLearner(nn.Module):
    """Full meta-learner: set encoder + conditioned predictor."""

    def __init__(
        self,
        scenario_dim: int,
        encoder_type: str = "deepset",
        predictor_type: str = "film",
        hidden_dim: int = 128,
        policy_emb_dim: int = 64,
        predictor_hidden_dims: list[int] | None = None,
    ):
        super().__init__()
        if encoder_type not in _ENCODERS:
            raise ValueError(
                f"Unknown encoder_type '{encoder_type}', choose from {list(_ENCODERS)}"
            )
        if predictor_type not in _PREDICTORS:
            raise ValueError(
                f"Unknown predictor_type '{predictor_type}', "
                f"choose from {list(_PREDICTORS)}"
            )

        self.encoder = _ENCODERS[encoder_type](scenario_dim, hidden_dim, policy_emb_dim)
        self.predictor = _PREDICTORS[predictor_type](
            scenario_dim, policy_emb_dim, predictor_hidden_dims
        )
        self.scenario_dim = scenario_dim
        self.policy_emb_dim = policy_emb_dim

    def encode_policy(
        self,
        ctx_embs: torch.Tensor,
        ctx_metrics: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.encoder(ctx_embs, ctx_metrics, mask)

    def predict(
        self, query_embs: torch.Tensor, policy_emb: torch.Tensor
    ) -> torch.Tensor:
        return self.predictor(query_embs, policy_emb)

    def forward(self, ctx_embs, ctx_metrics, query_embs, ctx_mask=None):
        policy_emb = self.encode_policy(ctx_embs, ctx_metrics, ctx_mask)
        return self.predict(query_embs, policy_emb)


# ─── Task dataset for episodic training ──────────────────────────────────────


class _MetaLearningTaskDataset(Dataset):
    """Samples (context, query) episodes from a set of policies."""

    def __init__(
        self,
        policies: list[_PolicyData],
        context_size: int = 32,
        query_size: int = 32,
        num_tasks_per_epoch: int = 1000,
        balance_policies: str = "uniform",
    ):
        self.policies = [p for p in policies if len(p.metrics) >= 6]
        self.context_size = context_size
        self.query_size = query_size
        self.num_tasks = num_tasks_per_epoch

        if not self.policies:
            raise ValueError("No policies with enough samples (need >= 6)")

        sizes = np.array([len(p.metrics) for p in self.policies], dtype=float)
        if balance_policies == "uniform":
            self.probs = np.ones(len(self.policies)) / len(self.policies)
        elif balance_policies == "sqrt":
            self.probs = np.sqrt(sizes) / np.sqrt(sizes).sum()
        else:
            self.probs = sizes / sizes.sum()

    def __len__(self):
        return self.num_tasks

    def __getitem__(self, idx):
        policy = self.policies[np.random.choice(len(self.policies), p=self.probs)]
        n = len(policy.metrics)

        ctx_size = min(self.context_size, n - 1)
        q_size = min(self.query_size, n - ctx_size)

        perm = np.random.permutation(n)
        ctx_idx, q_idx = perm[:ctx_size], perm[ctx_size : ctx_size + q_size]

        return {
            "context_embs": torch.from_numpy(policy.scenario_embs[ctx_idx]).float(),
            "context_metrics": torch.from_numpy(policy.metrics[ctx_idx]).float(),
            "query_embs": torch.from_numpy(policy.scenario_embs[q_idx]).float(),
            "query_metrics": torch.from_numpy(policy.metrics[q_idx]).float(),
        }


def _collate(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Collate with padding for variable context/query sizes."""
    max_ctx = max(b["context_embs"].shape[0] for b in batch)
    max_q = max(b["query_embs"].shape[0] for b in batch)
    dim = batch[0]["context_embs"].shape[1]
    bs = len(batch)

    ctx_embs = torch.zeros(bs, max_ctx, dim)
    ctx_metrics = torch.zeros(bs, max_ctx)
    ctx_mask = torch.zeros(bs, max_ctx)
    q_embs = torch.zeros(bs, max_q, dim)
    q_metrics = torch.zeros(bs, max_q)
    q_mask = torch.zeros(bs, max_q)

    for i, b in enumerate(batch):
        c, q = b["context_embs"].shape[0], b["query_embs"].shape[0]
        ctx_embs[i, :c] = b["context_embs"]
        ctx_metrics[i, :c] = b["context_metrics"]
        ctx_mask[i, :c] = 1
        q_embs[i, :q] = b["query_embs"]
        q_metrics[i, :q] = b["query_metrics"]
        q_mask[i, :q] = 1

    return {
        "context_embs": ctx_embs,
        "context_metrics": ctx_metrics,
        "context_mask": ctx_mask,
        "query_embs": q_embs,
        "query_metrics": q_metrics,
        "query_mask": q_mask,
    }


# ─── Predictors ──────────────────────────────────────────────────────────────


class MetaLearningPredictor(MetricPredictor):
    """Wraps a trained AmortizedMetaLearner with a frozen policy embedding."""

    def __init__(
        self,
        model: AmortizedMetaLearner,
        policy_emb: torch.Tensor,
        norm: _NormStats,
        device: torch.device,
        batch_size: int = 256,
    ):
        self.model = model
        self.policy_emb = policy_emb  # (1, policy_emb_dim), on CPU
        self.norm = norm
        self.device = device
        self.batch_size = batch_size

    def _build_features(self, features: pd.DataFrame) -> np.ndarray:
        """Concatenate embeddings with extra feature columns.

        Note: assumes the first column in features is a np.ndarray feature,
        while the rest are scalar additional features.

        When extra feature columns contain NaN, they are filled with the
        training mean (which normalizes to 0).
        """
        embedding_key = features.columns[0]
        extra_keys = list(features.columns[1:])
        embs = np.stack(features[embedding_key].values).astype(np.float32)
        if not extra_keys:
            return embs

        n_extra = len(extra_keys)
        fill = self.norm.X_mean[-n_extra:]
        extra = features[extra_keys].to_numpy(dtype=np.float32)
        # Replace any NaN with training mean
        for j in range(n_extra):
            mask = np.isnan(extra[:, j])
            if mask.any():
                extra[mask, j] = fill[j]

        return np.concatenate([embs, extra], axis=1)

    def predict(
        self, features: pd.DataFrame, control_variates: pd.DataFrame
    ) -> pd.Series:
        if len(features) == 0:
            return pd.Series(dtype=float)

        X = self._build_features(features)
        X_norm = self.norm.transform_X(X)

        self.model.eval()
        self.model = self.model.to(self.device)
        policy_emb = self.policy_emb.to(self.device)

        all_preds: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(X_norm), self.batch_size):
                chunk = (
                    torch.from_numpy(X_norm[i : i + self.batch_size])
                    .float()
                    .to(self.device)
                )
                preds = self.model.predict(chunk.unsqueeze(0), policy_emb).squeeze(0)
                all_preds.append(preds.cpu().numpy())

        self.model = self.model.cpu()
        preds_norm = np.concatenate(all_preds)
        preds = self.norm.inverse_y(preds_norm)
        return pd.Series(data=preds, index=features.index)


class _OptimizedMetaLearningPredictor(MetricPredictor):
    """Linear combination of base meta-learner predictions + control variates."""

    def __init__(self, base: MetaLearningPredictor, weights: np.ndarray) -> None:
        self.base = base
        self.weights = weights

    def predict(
        self, features: pd.DataFrame, control_variates_df: pd.DataFrame
    ) -> pd.Series:
        pred = self.base.predict(features, control_variates_df)
        all_cv = pd.concat([control_variates_df, pred], axis=1)
        return pd.Series(data=all_cv.to_numpy() @ self.weights, index=features.index)


# ─── Learning algorithm ─────────────────────────────────────────────────────


class AmortizedMetaLearning(LearningAlgorithm):
    """Amortized meta-learning alternative to PretrainFinetune.

    Each auxiliary dataset is treated as a separate "past policy" for episodic
    meta-training.  The paired dataset (if present) becomes the context set
    used to encode the current policy at inference time.
    """

    def __init__(
        self,
        encoder_type: str = "deepset",
        predictor_type: str = "film",
        hidden_dim: int = 128,
        policy_emb_dim: int = 64,
        predictor_hidden_dims: list[int] | None = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        num_epochs: int = 100,
        batch_size: int = 16,
        context_size: int = 32,
        query_size: int = 32,
        tasks_per_epoch: int = 500,
        balance_policies: str = "uniform",
        device: torch.device = torch.device("cuda"),
        cache_dir: str | None = None,
    ):
        self.encoder_type = encoder_type
        self.predictor_type = predictor_type
        self.hidden_dim = hidden_dim
        self.policy_emb_dim = policy_emb_dim
        self.predictor_hidden_dims = predictor_hidden_dims
        self.lr = lr
        self.weight_decay = weight_decay
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.context_size = context_size
        self.query_size = query_size
        self.tasks_per_epoch = tasks_per_epoch
        self.balance_policies = balance_policies
        self.device = device
        self.cache = ModelCache(cache_dir) if cache_dir else None

    def get_config_dict(self) -> dict:
        """Return a JSON-serializable dict of hyperparameters that affect trained weights.

        Used to compute the cache key for the meta-trained model cache. Two training
        runs with identical config dicts and identical auxiliary datasets will produce
        the same meta-trained model, so they can safely share a cached checkpoint.
        """
        return {
            "type": "AmortizedMetaLearning",
            "encoder_type": self.encoder_type,
            "predictor_type": self.predictor_type,
            "hidden_dim": self.hidden_dim,
            "policy_emb_dim": self.policy_emb_dim,
            "predictor_hidden_dims": self.predictor_hidden_dims,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "context_size": self.context_size,
            "query_size": self.query_size,
            "tasks_per_epoch": self.tasks_per_epoch,
            "balance_policies": self.balance_policies,
        }

    # ── private helpers ──────────────────────────────────────────────────

    @staticmethod
    def _df_to_policy(
        df: pd.DataFrame,
        feature_keys: list[str],
        metric_key: str,
    ) -> _PolicyData:
        embs = np.stack(df[feature_keys[0]].values).astype(np.float32)
        if len(feature_keys) > 1:
            extras = df[feature_keys[1:]].values.astype(np.float32)
            embs = np.concatenate([embs, extras], axis=1)
        return _PolicyData(
            scenario_embs=embs,
            metrics=df[metric_key].values.astype(np.float32),
        )

    def _train_epoch(
        self,
        model: AmortizedMetaLearner,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        model.train()
        total_loss, n_samples = 0.0, 0

        for batch in loader:
            ctx_embs = batch["context_embs"].to(self.device)
            ctx_metrics = batch["context_metrics"].to(self.device)
            ctx_mask = batch["context_mask"].to(self.device)
            q_embs = batch["query_embs"].to(self.device)
            q_metrics = batch["query_metrics"].to(self.device)
            q_mask = batch["query_mask"].to(self.device)

            optimizer.zero_grad(set_to_none=True)
            preds = model(ctx_embs, ctx_metrics, q_embs, ctx_mask)
            loss = ((preds - q_metrics) ** 2 * q_mask).sum() / (q_mask.sum() + 1e-8)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * q_mask.sum().item()
            n_samples += q_mask.sum().item()

        return total_loss / max(n_samples, 1)

    def _encode_context(
        self,
        model: AmortizedMetaLearner,
        dataset: pd.DataFrame,
        feature_keys: list[str],
        metric_key: str,
        norm: _NormStats,
    ) -> torch.Tensor:
        """Encode paired dataset as the current-policy embedding."""
        embs = np.stack(dataset[feature_keys[0]].values).astype(np.float32)
        if len(feature_keys) > 1:
            extras = dataset[feature_keys[1:]].values.astype(np.float32)
            embs = np.concatenate([embs, extras], axis=1)
        ctx_embs = norm.transform_X(embs)
        ctx_metrics = norm.transform_y(dataset[metric_key].values.astype(np.float32))

        model.eval()
        model = model.to(self.device)
        with torch.no_grad():
            embs_t = torch.from_numpy(ctx_embs).float().unsqueeze(0).to(self.device)
            metrics_t = (
                torch.from_numpy(ctx_metrics).float().unsqueeze(0).to(self.device)
            )
            policy_emb = model.encode_policy(embs_t, metrics_t)
        model = model.cpu()
        return policy_emb.cpu()

    # ── checkpoint support ────────────────────────────────────────────────

    def _save_meta_ckpt(
        self, result: tuple[AmortizedMetaLearner, _NormStats], path: Path
    ) -> None:
        """Save a (model, norm) tuple for the meta-train cache."""
        model, norm = result
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "norm": dataclasses.asdict(norm),
                "model_config": {
                    "scenario_dim": model.scenario_dim,
                    "encoder_type": self.encoder_type,
                    "predictor_type": self.predictor_type,
                    "hidden_dim": self.hidden_dim,
                    "policy_emb_dim": self.policy_emb_dim,
                    "predictor_hidden_dims": self.predictor_hidden_dims,
                },
            },
            path,
        )

    def _load_meta_ckpt(
        self, path: Path
    ) -> tuple[AmortizedMetaLearner, _NormStats]:
        """Load a (model, norm) tuple from the meta-train cache."""
        ckpt = torch.load(path, weights_only=False)
        cfg = ckpt["model_config"]
        model = AmortizedMetaLearner(
            scenario_dim=cfg["scenario_dim"],
            encoder_type=cfg["encoder_type"],
            predictor_type=cfg["predictor_type"],
            hidden_dim=cfg["hidden_dim"],
            policy_emb_dim=cfg["policy_emb_dim"],
            predictor_hidden_dims=cfg["predictor_hidden_dims"],
        )
        model.load_state_dict(ckpt["model_state_dict"])
        norm = _NormStats(**ckpt["norm"])
        return model, norm

    # ── private training helpers ─────────────────────────────────────────

    def _meta_train(
        self,
        auxiliary_datasets: list[pd.DataFrame],
        metric_key: str,
        feature_keys: list[str],
    ) -> tuple[AmortizedMetaLearner, _NormStats]:
        """Run episodic meta-training on auxiliary datasets.

        Converts DataFrames to PolicyData, computes normalization, creates the
        model, and runs the full training loop. Returns (model, norm) on CPU.
        """
        # 1. Convert DataFrames -> PolicyData
        policies = [
            self._df_to_policy(df, feature_keys, metric_key)
            for df in auxiliary_datasets
        ]

        # 2. Compute normalization from auxiliary data
        all_embs = np.concatenate([p.scenario_embs for p in policies])
        all_metrics = np.concatenate([p.metrics for p in policies])
        norm = _NormStats.from_data(all_embs, all_metrics)

        norm_policies = [
            _PolicyData(
                scenario_embs=norm.transform_X(p.scenario_embs),
                metrics=norm.transform_y(p.metrics),
            )
            for p in policies
        ]

        # 3. Create model (scenario_dim inferred from data)
        scenario_dim = all_embs.shape[1]
        model = AmortizedMetaLearner(
            scenario_dim=scenario_dim,
            encoder_type=self.encoder_type,
            predictor_type=self.predictor_type,
            hidden_dim=self.hidden_dim,
            policy_emb_dim=self.policy_emb_dim,
            predictor_hidden_dims=self.predictor_hidden_dims,
        ).to(self.device)

        # 4. Episodic meta-training on auxiliary policies
        task_dataset = _MetaLearningTaskDataset(
            norm_policies,
            context_size=self.context_size,
            query_size=self.query_size,
            num_tasks_per_epoch=self.tasks_per_epoch,
            balance_policies=self.balance_policies,
        )
        loader = DataLoader(
            task_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=_collate,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        print(
            f"Meta-training: {len(norm_policies)} policies, "
            f"{self.num_epochs} epochs, scenario_dim={scenario_dim}"
        )
        pbar = tqdm(range(1, self.num_epochs + 1))
        for epoch in pbar:
            loss = self._train_epoch(model, loader, optimizer)
            pbar.set_postfix(loss=f"{loss:.4f}")

        model = model.cpu()
        return model, norm

    def _get_or_meta_train(
        self,
        auxiliary_datasets: list[pd.DataFrame],
        metric_key: str,
        feature_keys: list[str],
        random_seed: int,
    ) -> tuple[AmortizedMetaLearner, _NormStats]:
        """Load meta-trained (model, norm) from cache, or train and cache them.

        The cache key covers only auxiliary datasets and meta-learning
        hyperparams, so the same meta-trained model is shared across folds
        that use identical auxiliary data.
        """
        if self.cache is None:
            return self._meta_train(auxiliary_datasets, metric_key, feature_keys)

        cache_key = hash_training_inputs(
            algorithm_config=self.get_config_dict(),
            datasets=list(auxiliary_datasets),
            metric_key=metric_key,
            feature_keys=list(feature_keys),
            paired_unpaired_ratio=0.0,
            random_seed=random_seed,
        )
        result, _ = self.cache.get_or_train(
            cache_key,
            lambda: self._meta_train(auxiliary_datasets, metric_key, feature_keys),
            self._save_meta_ckpt,
            self._load_meta_ckpt,
        )
        return result

    # ── public interface ─────────────────────────────────────────────────

    def fit(
        self,
        dataset: pd.DataFrame | None,
        auxiliary_datasets: list[pd.DataFrame],
        metric_key: str,
        control_variate_keys: list[str],
        feature_keys: list[str],
        paired_unpaired_ratio: float,
        random_seed: int = 0,
    ) -> MetricPredictor:
        if not auxiliary_datasets:
            raise ValueError(
                "AmortizedMetaLearning requires at least one auxiliary dataset "
                "(past policy) for episodic meta-training."
            )

        model, norm = self._get_or_meta_train(
            auxiliary_datasets, metric_key, feature_keys, random_seed
        )

        # 5. Encode current-policy context
        if dataset is not None:
            policy_emb = self._encode_context(
                model, dataset, feature_keys, metric_key, norm
            )
        else:
            print("No paired dataset — using zero policy embedding.")
            policy_emb = torch.zeros(1, self.policy_emb_dim)

        base_predictor = MetaLearningPredictor(
            model,
            policy_emb,
            norm,
            self.device,
        )

        # 6. Optionally optimize linear combination with control variates
        if not control_variate_keys or dataset is None:
            return base_predictor

        print("Optimizing linear combination with control variates...")
        metric_np = dataset[metric_key].to_numpy()
        cv_np = dataset[control_variate_keys].to_numpy()
        pred_np = base_predictor.predict(
            dataset[feature_keys], dataset[control_variate_keys]
        ).to_numpy()
        all_cv_np = np.concatenate([cv_np, pred_np[:, None]], axis=1)
        beta = control_variates.optimize_beta(
            metric_np, all_cv_np, paired_unpaired_ratio
        )
        print(f"{beta=}")
        return _OptimizedMetaLearningPredictor(base_predictor, beta)
