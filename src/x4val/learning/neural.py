# Copyright (c) 2026, NVIDIA Corporation. All rights reserved.
#
# This work is made available under the NVIDIA Source Code License (1-way commercial).
# To view a copy of this license, check out LICENSE.txt

import copy
from pathlib import Path
from typing import TypedDict, Callable

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from x4val.base import LearningAlgorithm, MetricPredictor
from x4val.cache import ModelCache, hash_training_inputs


class DataLoaderArgs(TypedDict):
    num_workers: int
    batch_size: int
    shuffle: bool


class DataFrameDataset(torch.utils.data.Dataset):
    def __init__(self, x: pd.DataFrame, y: pd.Series | None = None):
        self.x = x
        self.y = y

    def _build_feature_vec(self, index) -> torch.Tensor:
        row = self.x.iloc[index]
        feature = np.concatenate([np.atleast_1d(v) for v in row.values])
        return torch.tensor(feature, dtype=torch.float)

    def __getitem__(self, index) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x = self._build_feature_vec(index)
        if self.y is not None:
            return x, torch.tensor(self.y.iloc[index])

        return x

    def __len__(self):
        return len(self.x)


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int) -> None:
        super().__init__()
        assert num_layers >= 1
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_dim, 1))
        layers.append(nn.Flatten(0))
        self.model = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        y = self.model(inputs)
        return y


class NeuralNetworkPredictor(MetricPredictor):
    def __init__(
        self,
        model: nn.Module,
        output_scale: float,
        output_bias: float,
        dl_kwargs: DataLoaderArgs,
        device=torch.device("cuda"),
    ):
        self.model = model
        self.output_scale = output_scale
        self.output_bias = output_bias
        self.dl_kwargs = dl_kwargs
        self.device = device

    def predict(
        self, features: pd.DataFrame, control_variates: pd.DataFrame
    ) -> pd.Series:
        if len(features) == 0:
            return pd.Series(dtype=float)
        loader = torch.utils.data.DataLoader(
            DataFrameDataset(features), **(self.dl_kwargs | {"shuffle": False})
        )
        self.model = self.model.to(self.device)
        all_outputs = []
        for inputs in loader:
            inputs = inputs.to(self.device)
            all_outputs.append(
                self.model(inputs).detach().cpu().numpy() * self.output_scale
                + self.output_bias
            )
        self.model = self.model.cpu()
        predictions = np.concatenate(all_outputs, axis=0)
        return pd.Series(data=predictions, index=features.index)


class X4ValLoss(nn.Module):
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        paired_unpaired_ratio: float,
    ) -> torch.Tensor:
        deltas = predictions - targets
        delta_var = deltas.var()
        prediction_var = predictions.var()
        return delta_var + paired_unpaired_ratio * prediction_var


class MSELoss(nn.Module):
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        paired_unpaired_ratio: float,
    ) -> torch.Tensor:
        return (predictions - targets).pow(2).mean()


class PretrainFinetune(LearningAlgorithm):
    def __init__(
        self,
        model_constructor: Callable[[], nn.Module],
        loss: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
        pretrain_loss: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
        lr: float,
        weight_decay: float,
        pretrain_epochs: int = 5,
        train_epochs: int = 3,
        validation_fraction: float = 0.0,
        early_stopping_patience: int = 5,
        device: torch.device = torch.device("cuda"),
        dl_kwargs: DataLoaderArgs = DataLoaderArgs(
            num_workers=20, batch_size=64, shuffle=False
        ),
        cache_dir: str | None = None,
    ):
        self.model_constructor = model_constructor
        self.train_loss = loss
        self.pretrain_loss = pretrain_loss
        self.lr = lr
        self.weight_decay = weight_decay
        self.pretrain_epochs = pretrain_epochs
        self.train_epochs = train_epochs
        self.validation_fraction = validation_fraction
        self.early_stopping_patience = early_stopping_patience
        self.device = device
        self.dl_kwargs = dict(dl_kwargs)
        self.cache = ModelCache(cache_dir) if cache_dir else None

    def get_config_dict(self) -> dict:
        """Return a JSON-serializable dict of hyperparameters that affect trained weights.

        Used to compute cache keys for the pretrain and full-model caches. Two training
        runs with identical config dicts and identical input data will produce the same
        trained model, so they can safely share a cached checkpoint.

        Excluded intentionally:
        - `optimize_linear_weights`: linear weight optimization runs after cache load and
          is too cheap to cache; excluding it means toggling this flag never causes a miss.
        - `dl_kwargs.num_workers`: infrastructure param, does not affect weights.
        """
        if hasattr(self.model_constructor, "keywords"):
            model_cfg = {
                "fn": getattr(
                    self.model_constructor.func,
                    "__qualname__",
                    repr(self.model_constructor.func),
                ),
                **self.model_constructor.keywords,
            }
        else:
            model_cfg = {"repr": repr(self.model_constructor)}
        return {
            "type": "PretrainFinetune",
            "model_constructor": model_cfg,
            "train_loss": repr(self.train_loss),
            "pretrain_loss": repr(self.pretrain_loss),
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "pretrain_epochs": self.pretrain_epochs,
            "train_epochs": self.train_epochs,
            "validation_fraction": self.validation_fraction,
            "early_stopping_patience": self.early_stopping_patience,
            "batch_size": self.dl_kwargs["batch_size"],
        }

    def _compute_val_loss(
        self,
        model: nn.Module,
        val_df: pd.DataFrame,
        loss_fn: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
        feature_keys: list[str],
        metric_key: str,
        output_bias: float,
        output_scale: float,
        paired_unpaired_ratio: float,
    ) -> float:
        """Validation loss using the same loss_fn and paired_unpaired_ratio as training.

        Keeping the loss consistent with training ensures the early-stopping signal
        tracks the same objective that the optimizer is minimising.

        Note the total loss is computed as the average over batches. This may not
        be consistent e.g., for the X4Val loss which is a variance measurement over a batch.
        The average of the per-batch variances can underestimate the true variance.
        """
        val_dataset = DataFrameDataset(val_df[feature_keys], val_df[metric_key])
        val_loader = torch.utils.data.DataLoader(
            val_dataset, **(self.dl_kwargs | {"shuffle": False})
        )
        model.eval()
        total_loss = 0.0
        total_batches = 0
        with torch.no_grad():
            for feature_batch, metric_batch in val_loader:
                feature_batch = feature_batch.to(self.device)
                metric_batch = metric_batch.to(self.device)
                norm_metric_batch = (metric_batch - output_bias) / output_scale
                pred_batch = model(feature_batch)
                total_loss += loss_fn(
                    pred_batch, norm_metric_batch, paired_unpaired_ratio
                ).item()
                total_batches += 1
        model.train()
        return total_loss / max(total_batches, 1)

    def _train(
        self,
        model: nn.Module,
        dataset: pd.DataFrame,
        loss_fn: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
        metric_key: str,
        feature_keys: list[str],
        output_bias: float,
        output_scale: float,
        paired_unpaired_ratio: float,
        num_epochs: int,
        random_seed: int = 0,
    ) -> None:
        model = model.to(self.device)
        optim = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        # --- Validation split ---
        if self.validation_fraction > 0.0:
            n_val = max(1, int(len(dataset) * self.validation_fraction))
            n_train = len(dataset) - n_val
            if n_train < 1:
                raise ValueError(
                    f"validation_fraction={self.validation_fraction} leaves no training "
                    f"data (dataset has {len(dataset)} rows)."
                )
            perm = np.random.default_rng(random_seed).permutation(len(dataset))
            train_df = dataset.iloc[perm[:n_train]]
            val_df = dataset.iloc[perm[n_train:]]
        else:
            train_df = dataset
            val_df = None

        torch_dataset = DataFrameDataset(train_df[feature_keys], train_df[metric_key])
        dataloader = torch.utils.data.DataLoader(
            torch_dataset, **(self.dl_kwargs | {"shuffle": True})
        )

        # --- Best-model tracking ---
        best_val_loss = float("inf")
        best_state_dict = None
        epochs_without_improvement = 0

        # Epoch 0: compute validation loss before any training.
        # If even one epoch of training causes overfitting, the pre-train
        # state is preserved as the best.
        if val_df is not None:
            best_val_loss = self._compute_val_loss(
                model,
                val_df,
                loss_fn,
                feature_keys,
                metric_key,
                output_bias,
                output_scale,
                paired_unpaired_ratio,
            )
            best_state_dict = copy.deepcopy(model.state_dict())
            print(f"Epoch 0 (pre-train) val_loss={best_val_loss:.6f}")

        # --- Training loop ---
        for epoch in range(num_epochs):
            total_loss = 0
            total_examples = 0
            pbar = tqdm(dataloader)
            pbar.set_description(f"Epoch {epoch} / {num_epochs}")
            for feature_batch, metric_batch in pbar:
                feature_batch = feature_batch.to(self.device)
                metric_batch = metric_batch.to(self.device)
                norm_metric_batch = (metric_batch - output_bias) / output_scale
                optim.zero_grad()
                pred_batch = model(feature_batch)
                loss = loss_fn(pred_batch, norm_metric_batch, paired_unpaired_ratio)
                total_loss += loss.item()
                total_examples += 1
                pbar.set_postfix(loss=loss.item())
                loss.backward()
                optim.step()
            mean_loss = total_loss / total_examples
            print(f"{mean_loss}")

            if val_df is not None:
                val_loss = self._compute_val_loss(
                    model,
                    val_df,
                    loss_fn,
                    feature_keys,
                    metric_key,
                    output_bias,
                    output_scale,
                    paired_unpaired_ratio,
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state_dict = copy.deepcopy(model.state_dict())
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= self.early_stopping_patience:
                        print(
                            f"Early stopping at epoch {epoch + 1}: "
                            f"no improvement for {self.early_stopping_patience} epochs "
                            f"(best val_loss={best_val_loss:.6f})."
                        )
                        break

        # Restore best weights (no-op when validation_fraction == 0.0)
        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)

        model.to(torch.device("cpu"))

    def save_checkpoint(self, predictor: NeuralNetworkPredictor, path: Path) -> None:
        ckpt = {
            "model_state_dict": predictor.model.state_dict(),
            "output_bias": float(predictor.output_bias),
            "output_scale": float(predictor.output_scale),
        }
        torch.save(ckpt, path)

    def load_checkpoint(self, path: Path) -> NeuralNetworkPredictor:
        ckpt = torch.load(path, weights_only=False)
        model = self.model_constructor()
        model.load_state_dict(ckpt["model_state_dict"])

        return NeuralNetworkPredictor(
            model,
            ckpt["output_scale"],
            ckpt["output_bias"],
            self.dl_kwargs,
            self.device,
        )

    def _get_or_pretrain(
        self,
        model: nn.Module,
        concat_auxiliary_datasets: pd.DataFrame,
        metric_key: str,
        feature_keys: list[str],
        paired_unpaired_ratio: float,
        random_seed: int,
        bias: float,
        std: float,
    ) -> nn.Module:
        """Load pretrained weights from cache, or train and cache them if
        model cache is set up.

        The pretrain cache key covers only auxiliary datasets and pretrain
        hyperparams, so the same pretrained base is shared across folds that
        use identical auxiliary data.
        """
        pretrain_config = {
            k: v
            for k, v in self.get_config_dict().items()
            if k not in ("train_epochs", "train_loss")
        }
        pretrain_key = hash_training_inputs(
            algorithm_config=pretrain_config,
            datasets=[concat_auxiliary_datasets],
            metric_key=metric_key,
            feature_keys=list(feature_keys),
            paired_unpaired_ratio=0.0,
            random_seed=random_seed,
        )

        def pretrain() -> NeuralNetworkPredictor:
            print("Training on auxiliary datasets...")
            print(f"  model maps {feature_keys} to {metric_key}")
            self._train(
                model,
                concat_auxiliary_datasets,
                self.pretrain_loss,
                metric_key,
                feature_keys,
                bias,
                std,
                paired_unpaired_ratio,
                self.pretrain_epochs,
                random_seed,
            )
            return NeuralNetworkPredictor(model, std, bias, self.dl_kwargs, self.device)

        if self.cache is None:
            pretrained_predictor = pretrain()
        else:
            pretrained_predictor, _ = self.cache.get_or_train(
                pretrain_key,
                pretrain,
                self.save_checkpoint,
                self.load_checkpoint,
            )

        model.load_state_dict(pretrained_predictor.model.state_dict())
        return model

    def _get_or_train_full(
        self,
        dataset: pd.DataFrame | None,
        auxiliary_datasets: list[pd.DataFrame],
        metric_key: str,
        control_variate_keys: list[str],
        feature_keys: list[str],
        paired_unpaired_ratio: float,
        random_seed: int,
    ) -> NeuralNetworkPredictor:
        """Load fully-trained (pretrained+finetuned) predictor from cache, or train it.

        On a full cache miss, delegates pretrain loading/training to
        _get_or_pretrain() before running finetuning. Always saves and returns
        a NeuralNetworkPredictor.
        """
        # Compute normalization stats from auxiliary data when available so that
        # the stats are consistent with the pretrain cache key (which is keyed on
        # auxiliary_datasets only). If no auxiliary data is passed, then
        # the dataset is used for normalization stats. This is ok since in that case,
        # no pretrained model will be loaded.
        concat_auxiliary = (
            pd.concat(auxiliary_datasets, ignore_index=True)
            if auxiliary_datasets
            else None
        )
        if concat_auxiliary is not None:
            norm_source = concat_auxiliary
        elif dataset is not None:
            norm_source = dataset
        else:
            raise ValueError(
                "Need at least one of dataset or auxiliary_datasets to compute normalization stats."
            )
        bias = float(norm_source[metric_key].mean())
        std = float(norm_source[metric_key].std())

        all_datasets = list(auxiliary_datasets)
        if dataset is not None:
            all_datasets.append(dataset)

        full_key = hash_training_inputs(
            algorithm_config=self.get_config_dict(),
            datasets=all_datasets,
            metric_key=metric_key,
            feature_keys=list(feature_keys),
            paired_unpaired_ratio=paired_unpaired_ratio,
            random_seed=random_seed,
        )

        def train_full() -> NeuralNetworkPredictor:
            model = self.model_constructor()
            if concat_auxiliary is not None:
                print("Checking if pretrained model is cached, pretraining if not.")
                self._get_or_pretrain(
                    model,
                    concat_auxiliary,
                    metric_key,
                    feature_keys,
                    paired_unpaired_ratio,
                    random_seed,
                    bias,
                    std,
                )
            if dataset is None:
                print("No paired dataset, skipping finetuning.")
                return NeuralNetworkPredictor(
                    model, std, bias, self.dl_kwargs, self.device
                )
            print("Finetuning on dataset...")
            print(f"  model maps {feature_keys} to {metric_key}")
            self._train(
                model,
                dataset,
                self.train_loss,
                metric_key,
                feature_keys,
                bias,
                std,
                paired_unpaired_ratio,
                self.train_epochs,
                random_seed,
            )
            return NeuralNetworkPredictor(model, std, bias, self.dl_kwargs, self.device)

        if self.cache is None:
            predictor = train_full()
        else:
            print("Checking if finetuned model is cached, training if not.")
            predictor, _ = self.cache.get_or_train(
                full_key,
                train_full,
                self.save_checkpoint,
                self.load_checkpoint,
            )
        return predictor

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
        return self._get_or_train_full(
            dataset,
            auxiliary_datasets,
            metric_key,
            control_variate_keys,
            feature_keys,
            paired_unpaired_ratio,
            random_seed,
        )
