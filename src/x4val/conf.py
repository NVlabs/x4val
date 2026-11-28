# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the NVIDIA Source Code License (1-way commercial).
# To view a copy of this license, check out LICENSE.txt

"""Structured config schemas for Hydra validation.

Registering these with ConfigStore ensures that unknown keys in YAML configs
raise errors at startup rather than silently passing through.  All default
values live here so that no companion YAML files are needed for the method
config groups.
"""

from dataclasses import dataclass, field
from typing import Any

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, II


# ── Loss schemas ──────────────────────────────────────────────────────────────


@dataclass
class X4ValLossConf:
    _target_: str = "x4val.learning.neural.X4ValLoss"


@dataclass
class MSELossConf:
    _target_: str = "x4val.learning.neural.MSELoss"


# ── Model constructor schema ─────────────────────────────────────────────────


@dataclass
class MLPConf:
    _target_: str = "x4val.learning.neural.MLP"
    _partial_: bool = True
    input_dim: int = II("feature_dim")  # interpolated using top-level feature dim
    hidden_dim: int = 512
    num_layers: int = 2


# ── DataLoader args ──────────────────────────────────────────────────────────


@dataclass
class DataLoaderConf:
    num_workers: int = 5
    batch_size: int = 128
    shuffle: bool = False


# ── Learning algorithm schemas ───────────────────────────────────────────────


@dataclass
class PretrainFinetuneConf:
    defaults: list[Any] = field(
        default_factory=lambda: [{"loss": "x4val"}, {"loss@pretrain_loss": "mse"}]
    )
    _target_: str = "x4val.learning.neural.PretrainFinetune"
    model_constructor: MLPConf = field(default_factory=MLPConf)
    loss: Any = MISSING  # Set by defaults list
    pretrain_loss: Any = MISSING  # Set by defaults list
    lr: float = 2e-3
    weight_decay: float = 1e-2
    pretrain_epochs: int = 20
    train_epochs: int = 15
    validation_fraction: float = 0.25
    early_stopping_patience: int = 3
    dl_kwargs: DataLoaderConf = field(default_factory=DataLoaderConf)
    cache_dir: str | None = ".cache/models/"
    device: str = "cuda"


@dataclass
class MetaLearningConf:
    _target_: str = "x4val.learning.meta_learning.AmortizedMetaLearning"
    encoder_type: str = "deepset"
    predictor_type: str = "film"
    hidden_dim: int = 128
    policy_emb_dim: int = 64
    predictor_hidden_dims: list[int] | None = None
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_epochs: int = 100
    batch_size: int = 16
    context_size: int = 32
    query_size: int = 32
    tasks_per_epoch: int = 500
    balance_policies: str = "uniform"
    cache_dir: str | None = ".cache/models/"
    device: str = "cuda"


# ── Method schemas ───────────────────────────────────────────────────────────


@dataclass
class SimpleMCConf:
    _target_: str = "x4val.methods.simple_mc.SimpleMC"


@dataclass
class ControlVariatesConf:
    _target_: str = "x4val.methods.control_variates.ControlVariates"
    optimize_weights: bool = False


@dataclass
class ControlVariatesWithMCFConf:
    defaults: list[Any] = field(
        default_factory=lambda: [{"learning_algorithm": "pretrain_finetune"}]
    )
    _target_: str = "x4val.methods.control_variates_with_mcf.ControlVariatesWithMCF"
    learning_algorithm: Any = MISSING
    mcf_train_fraction: float = 0.5  # fraction of paired data in main dataset used to train MCF (rest is used for estimation)
    auxiliary_metric_key: str | None = (
        None  # if set, model pretrains on this metric in the auxiliary data instead of the main metric
    )
    # optimize_beta can be none (beta=1), train (optimized on the same data used for training)
    # or test (optimized on held out data used for estimation)
    optimize_beta: str = "none"


@dataclass
class CPPIConf:
    defaults: list[Any] = field(
        default_factory=lambda: [{"learning_algorithm": "pretrain_finetune"}]
    )
    _target_: str = "x4val.methods.cppi.CPPI"
    learning_algorithm: Any = MISSING
    num_folds: int = 4


@dataclass
class X4ValMethodConf:
    defaults: list[Any] = field(
        default_factory=lambda: [{"learning_algorithm": "pretrain_finetune"}]
    )
    _target_: str = "x4val.methods.x4val.X4Val"
    learning_algorithm: Any = MISSING
    num_folds: int = 4
    # optimize_beta can be none (beta=1), train (optimized on the same data used for training)
    # or test (optimized on held out data used for estimation)
    optimize_beta: str = "none"


# ── Top-level config schema ──────────────────────────────────────────────────


@dataclass
class X4ValConfig:
    defaults: list[Any] = field(default_factory=lambda: [{"method": "simple_mc"}])
    data_dir: str = "data"
    dataset_parquet: str = MISSING
    limit_dataset: int | float | None = None
    auxiliary_dataset_parquets: list[str] = field(default_factory=list)
    limit_auxiliary_dataset: int | float | None = None
    auxiliary_scenario_parquet: str | None = None
    limit_auxiliary_scenarios: int | float | None = None
    auxiliary_datasets_in_dist: bool = True
    # If auxiliary_datasets_in_dist, then we assume that the scenarios and
    # control variate measurements in the auxiliary_dataset_parquets are
    # drawn from the same distribution as dataset_parquet, and can be used
    # as additional unpaired samples. If false, then only scenarios / control
    # variates from auxiliary_scenario_parquet are used.
    metric_key: str = MISSING
    control_variate_keys: list[str] = field(default_factory=list)
    feature_keys: list[str] = field(default_factory=list)
    feature_dim: int = MISSING
    random_seed: int = 42
    method: Any = MISSING  # Populated by defaults list


# ── Registration ─────────────────────────────────────────────────────────────


def register_configs() -> None:
    """Register all structured config schemas with Hydra's ConfigStore.

    Each schema is registered directly as its config-group option so that
    Hydra resolves ``method: simple_mc`` (etc.) from the store without
    needing companion YAML files.
    """
    cs = ConfigStore.instance()

    # Top-level
    cs.store(name="_base_config", node=X4ValConfig)

    # Methods
    cs.store(group="method", name="simple_mc", node=SimpleMCConf)
    cs.store(group="method", name="control_variates", node=ControlVariatesConf)
    cs.store(
        group="method",
        name="control_variates_with_mcf",
        node=ControlVariatesWithMCFConf,
    )
    cs.store(group="method", name="x4val", node=X4ValMethodConf)
    cs.store(group="method", name="cppi", node=CPPIConf)

    # Algos
    cs.store(
        group="method/learning_algorithm",
        name="pretrain_finetune",
        node=PretrainFinetuneConf,
    )
    cs.store(
        group="method/learning_algorithm",
        name="meta_learning",
        node=MetaLearningConf,
    )

    # Loss functions
    cs.store(group="method/learning_algorithm/loss", name="mse", node=MSELossConf)
    cs.store(
        group="method/learning_algorithm/loss",
        name="x4val",
        node=X4ValLossConf,
    )
