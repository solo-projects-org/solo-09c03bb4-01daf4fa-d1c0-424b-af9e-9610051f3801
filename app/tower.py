"""Fixed-initialisation float64 CPU dual towers and the stateful trainer.

The service keeps exactly two linear projections
``image_proj: F_img -> D`` and ``text_proj: F_txt -> D`` (no bias), both in
float64 on CPU.  Their initial matrices are *fixed constants* produced by a
deterministic seeded generator, so the full-batch reference and every run of
the API agree on the starting weights.

Each successful ``train_step`` computes loss + both parameter gradients with
the bounded chunked kernel and then applies one joint SGD update using that
exact gradient pair.  A rejected step (e.g. a sample without any positive)
never touches the weights.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .chunked_loss import ChunkedBidirLoss, build_positive_index_lists, tile_count
from .config import Settings, settings as default_settings


class TrainingStepError(Exception):
    """Base class for step rejections that leave weights untouched."""

    code = "TRAIN_STEP_ERROR"

    def __init__(self, message: str, details: list[dict] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or []

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": {"code": self.code, "message": self.message, "details": self.details},
        }


class MissingPositiveError(TrainingStepError):
    code = "MISSING_POSITIVE"


class FeatureDimError(TrainingStepError):
    code = "FEATURE_DIM_MISMATCH"


class NonFiniteFeatureError(TrainingStepError):
    code = "NON_FINITE_FEATURES"


class DualTower(nn.Module):
    """Two bias-free linear projections with deterministic fixed init."""

    def __init__(
        self,
        image_dim: int,
        text_dim: int,
        embed_dim: int,
        seed: int,
        init_scale: float,
    ) -> None:
        super().__init__()
        self.image_dim = image_dim
        self.text_dim = text_dim
        self.embed_dim = embed_dim
        self.init_seed = seed
        self.init_scale = init_scale

        self.image_proj = nn.Linear(
            image_dim, embed_dim, bias=False, dtype=torch.float64
        )
        self.text_proj = nn.Linear(
            text_dim, embed_dim, bias=False, dtype=torch.float64
        )
        self.reset_initial_weights()

    def _fixed_matrix(
        self, out_dim: int, in_dim: int, generator: torch.Generator
    ) -> torch.Tensor:
        return (
            torch.randn(
                out_dim, in_dim, generator=generator, dtype=torch.float64
            )
            * self.init_scale
        )

    def initial_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Regenerate the exact fixed initial matrices (independent of state)."""
        gen = torch.Generator(device="cpu").manual_seed(self.init_seed)
        w_img = self._fixed_matrix(self.embed_dim, self.image_dim, gen)
        w_txt = self._fixed_matrix(self.embed_dim, self.text_dim, gen)
        return w_img, w_txt

    def reset_initial_weights(self) -> None:
        """Restore both projections to the fixed initial values."""
        w_img, w_txt = self.initial_weights()
        with torch.no_grad():
            self.image_proj.weight.copy_(w_img)
            self.text_proj.weight.copy_(w_txt)
        self.image_proj.weight.grad = None
        self.text_proj.weight.grad = None


@dataclass
class StepOutcome:
    loss: float
    loss_image_to_text: float
    loss_text_to_image: float
    image_weight_grad: list[list[float]]
    text_weight_grad: list[list[float]]
    image_weight_after: list[list[float]]
    text_weight_after: list[list[float]]
    learning_rate: float
    sgd_applied: bool
    score_cap: int
    tile_count: int
    pair_count: int
    image_count: int
    text_count: int
    positive_pair_count: int
    step_index: int

    def to_response(self) -> dict[str, Any]:
        return {
            "ok": True,
            "step": self.step_index,
            "loss": self.loss,
            "loss_image_to_text": self.loss_image_to_text,
            "loss_text_to_image": self.loss_text_to_image,
            "score_cap": self.score_cap,
            "tile_count": self.tile_count,
            "pair_count": self.pair_count,
            "batch": {
                "image_count": self.image_count,
                "text_count": self.text_count,
                "positive_pair_count": self.positive_pair_count,
            },
            "learning_rate": self.learning_rate,
            "sgd_applied": self.sgd_applied,
            "image_tower": {
                "projection": "Linear(bias=False)",
                "weight_shape": list(self.image_weight_grad_shape),
                "weight_grad": self.image_weight_grad,
            },
            "text_tower": {
                "projection": "Linear(bias=False)",
                "weight_shape": list(self.text_weight_grad_shape),
                "weight_grad": self.text_weight_grad,
            },
            "weights_after_update": {
                "image_weight": self.image_weight_after,
                "text_weight": self.text_weight_after,
            },
        }

    # Filled by TrainingState before serialisation; shapes are parameter shape
    # (out_features x in_features), matching nn.Linear.weight.
    image_weight_grad_shape: tuple[int, int] = field(default=(0, 0), repr=False)
    text_weight_grad_shape: tuple[int, int] = field(default=(0, 0), repr=False)


class TrainingState:
    """Holds the live tower weights and serialises all training steps."""

    def __init__(self, config: Settings | None = None) -> None:
        self.config = config or default_settings
        self._lock = threading.RLock()
        self.tower = DualTower(
            image_dim=self.config.image_feature_dim,
            text_dim=self.config.text_feature_dim,
            embed_dim=self.config.embed_dim,
            seed=self.config.fixed_init_seed,
            init_scale=self.config.init_scale,
        )
        self.step_count = 0

    # -- introspection ----------------------------------------------------- #
    def config_dict(self) -> dict[str, Any]:
        return {
            "device": "cpu",
            "dtype": "float64",
            "image_feature_dim": self.config.image_feature_dim,
            "text_feature_dim": self.config.text_feature_dim,
            "embed_dim": self.config.embed_dim,
            "fixed_init_seed": self.config.fixed_init_seed,
            "init_scale": self.config.init_scale,
            "default_learning_rate": self.config.learning_rate,
            "default_score_cap": self.config.default_score_cap,
            "torch_version": torch.__version__,
        }

    def current_weights(self) -> dict[str, list[list[float]]]:
        with self._lock:
            return {
                "image_weight": self.tower.image_proj.weight.detach().tolist(),
                "text_weight": self.tower.text_proj.weight.detach().tolist(),
            }

    def initial_weights(self) -> dict[str, list[list[float]]]:
        w_img, w_txt = self.tower.initial_weights()
        return {"image_weight": w_img.tolist(), "text_weight": w_txt.tolist()}

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self.tower.reset_initial_weights()
            self.step_count = 0
            return {"ok": True, "step_count": 0, "weights": self.current_weights_locked()}

    def current_weights_locked(self) -> dict[str, list[list[float]]]:
        return {
            "image_weight": self.tower.image_proj.weight.detach().tolist(),
            "text_weight": self.tower.text_proj.weight.detach().tolist(),
        }

    # -- the single training step ----------------------------------------- #
    def train_step(
        self,
        image_features: Sequence[Sequence[float]],
        image_ids: Sequence[str],
        text_features: Sequence[Sequence[float]],
        text_ids: Sequence[str],
        score_cap: int,
        learning_rate: float | None,
    ) -> StepOutcome:
        # Serialise steps so the returned gradients always correspond to the
        # weights that were actually updated.
        with self._lock:
            m = len(image_features)
            n = len(text_features)

            # 1) Positivity / rollback check — happens BEFORE any weight or
            #    gradient state is touched.  Any sample without a same-number
            #    counterpart rejects the entire step.
            pos_txt, pos_img, missing = build_positive_index_lists(
                image_ids, text_ids
            )
            if missing:
                raise MissingPositiveError(
                    f"{len(missing)} sample(s) have no positive counterpart; "
                    "the whole step is rolled back and weights are unchanged",
                    details=missing,
                )
            positive_pair_count = sum(len(v) for v in pos_txt)
            assert sum(len(v) for v in pos_img) == positive_pair_count

            # 2) Feature tensors + dimension checks (float64, CPU).
            X = torch.tensor(image_features, dtype=torch.float64, device="cpu")
            Y = torch.tensor(text_features, dtype=torch.float64, device="cpu")
            if X.shape[1] != self.tower.image_dim:
                raise FeatureDimError(
                    f"image feature width is {X.shape[1]}, but this service's "
                    f"image projection expects {self.tower.image_dim} "
                    "(set IMAGE_FEATURE_DIM or restart with matching config)"
                )
            if Y.shape[1] != self.tower.text_dim:
                raise FeatureDimError(
                    f"text feature width is {Y.shape[1]}, but this service's "
                    f"text projection expects {self.tower.text_dim} "
                    "(set TEXT_FEATURE_DIM or restart with matching config)"
                )
            if not bool(torch.isfinite(X).all()) or not bool(torch.isfinite(Y).all()):
                raise NonFiniteFeatureError("feature vectors must contain only finite numbers")
            if score_cap < 1:
                raise TrainingStepError("score_cap must be >= 1")

            lr = float(
                self.config.learning_rate if learning_rate is None else learning_rate
            )

            # 3) Forward + backward through the bounded chunked kernel.
            #    Only the projection parameters carry grads; features are
            #    plain inputs.
            self.tower.zero_grad(set_to_none=True)
            P = F.linear(X, self.tower.image_proj.weight)
            Q = F.linear(Y, self.tower.text_proj.weight)
            loss_out, loss_i2t_out, loss_t2i_out = ChunkedBidirLoss.apply(
                P, Q, pos_txt, pos_img, m, n, int(score_cap)
            )
            loss_out.backward()

            grad_img = self.tower.image_proj.weight.grad
            grad_txt = self.tower.text_proj.weight.grad
            if grad_img is None or grad_txt is None:
                raise RuntimeError("projection gradients were not produced")

            loss_val = float(loss_out.detach().item())
            li2t = float(loss_i2t_out.detach().item())
            lt2i = float(loss_t2i_out.detach().item())
            gi_list = grad_img.detach().tolist()
            gt_list = grad_txt.detach().tolist()

            # 4) One joint SGD update with THIS gradient pair, both towers
            #    together.  The update is the only mutation of the weights and
            #    happens after all computation succeeded, so any failure above
            #    leaves the previous weights intact (whole-step rollback).
            sgd_applied = lr > 0.0
            if sgd_applied:
                with torch.no_grad():
                    self.tower.image_proj.weight.add_(grad_img, alpha=-lr)
                    self.tower.text_proj.weight.add_(grad_txt, alpha=-lr)
            image_after = self.tower.image_proj.weight.detach().tolist()
            text_after = self.tower.text_proj.weight.detach().tolist()

            # Gradients are consumed; clear them so the next step starts clean.
            self.tower.zero_grad(set_to_none=True)
            self.step_count += 1

            return StepOutcome(
                loss=loss_val,
                loss_image_to_text=li2t,
                loss_text_to_image=lt2i,
                image_weight_grad=gi_list,
                text_weight_grad=gt_list,
                image_weight_after=image_after,
                text_weight_after=text_after,
                learning_rate=lr,
                sgd_applied=sgd_applied,
                score_cap=int(score_cap),
                tile_count=tile_count(m, n, int(score_cap)),
                pair_count=m * n,
                image_count=m,
                text_count=n,
                positive_pair_count=positive_pair_count,
                step_index=self.step_count,
                image_weight_grad_shape=tuple(grad_img.shape),
                text_weight_grad_shape=tuple(grad_txt.shape),
            )

    # -- the non-mutating multi-scheme trial ------------------------------ #
    def trial_schemes(
        self,
        image_features: Sequence[Sequence[float]],
        image_ids: Sequence[Any],
        text_features: Sequence[Sequence[float]],
        text_ids: Sequence[Any],
        schemes: Sequence[dict[str, Any]],
        score_cap: int,
    ) -> dict[str, Any]:
        """Evaluate several description-number correction schemes.

        Every scheme renumbers the text rows it lists (0-based row numbers;
        rows absent from the map keep their recorded number), rebuilds the
        same-number positive sets from the *fully corrected* numbers and, if
        no sample is left without a counterpart, runs the existing chunked
        bidirectional loss + exact backward for that scheme.

        All schemes in one call are evaluated at the same current training
        weights under one lock acquisition.  Nothing is written back: the
        gradients are obtained with ``torch.autograd.grad`` (which never
        touches ``parameter.grad``), no SGD update runs and ``step_count``
        stays unchanged.  ``score_cap`` bounds each scheme's forward/backward
        exactly as in ``train_step``; ``score_cap=1`` is fully supported.
        """
        with self._lock:
            m = len(image_features)
            n = len(text_features)
            if score_cap < 1:
                raise TrainingStepError("score_cap must be >= 1")

            X = torch.tensor(image_features, dtype=torch.float64, device="cpu")
            Y = torch.tensor(text_features, dtype=torch.float64, device="cpu")
            if X.shape[1] != self.tower.image_dim:
                raise FeatureDimError(
                    f"image feature width is {X.shape[1]}, but this service's "
                    f"image projection expects {self.tower.image_dim} "
                    "(set IMAGE_FEATURE_DIM or restart with matching config)"
                )
            if Y.shape[1] != self.tower.text_dim:
                raise FeatureDimError(
                    f"text feature width is {Y.shape[1]}, but this service's "
                    f"text projection expects {self.tower.text_dim} "
                    "(set TEXT_FEATURE_DIM or restart with matching config)"
                )
            if not bool(torch.isfinite(X).all()) or not bool(torch.isfinite(Y).all()):
                raise NonFiniteFeatureError("feature vectors must contain only finite numbers")

            base_image_ids = [str(iid) for iid in image_ids]
            base_text_ids = [str(tid) for tid in text_ids]
            # An omitted/empty scheme list behaves like one empty scheme that
            # keeps every recorded number.
            effective_schemes: list[dict[str, Any]] = (
                [{"name": None, "text_id_by_row": {}}] if not schemes else list(schemes)
            )

            weights_used = {
                "image_weight": self.tower.image_proj.weight.detach().tolist(),
                "text_weight": self.tower.text_proj.weight.detach().tolist(),
            }
            w_img = self.tower.image_proj.weight
            w_txt = self.tower.text_proj.weight

            scheme_results: list[dict[str, Any]] = []
            scored_pair_total = 0
            scored_backward_total = 0
            scored_dot_total = 0
            trainable_count = 0

            for index, scheme in enumerate(effective_schemes):
                name = scheme.get("name") or f"scheme-{index}"
                row_map: dict[int, str] = {
                    int(row): str(corrected)
                    for row, corrected in scheme.get("text_id_by_row", {}).items()
                }
                corrected_text_ids = [
                    row_map.get(row, base_text_ids[row]) for row in range(n)
                ]
                corrections = [
                    {
                        "text_row": row,
                        "original_artifact_id": base_text_ids[row],
                        "corrected_artifact_id": corrected_text_ids[row],
                        "changed": corrected_text_ids[row] != base_text_ids[row],
                    }
                    for row in sorted(row_map)
                ]

                pos_txt, pos_img, missing = build_positive_index_lists(
                    base_image_ids, corrected_text_ids
                )
                common = {
                    "index": index,
                    "name": name,
                    "corrections": corrections,
                    "corrected_text_ids": corrected_text_ids,
                }

                if missing:
                    scheme_results.append(
                        {
                            **common,
                            "trainable": False,
                            "reason": "MISSING_POSITIVE",
                            "error": {
                                "code": "MISSING_POSITIVE",
                                "message": (
                                    f"{len(missing)} sample(s) have no positive "
                                    "counterpart under this correction scheme"
                                ),
                                "missing_pairs": {
                                    "image": [d for d in missing if d["side"] == "image"],
                                    "text": [d for d in missing if d["side"] == "text"],
                                },
                            },
                            "positive_pair_count": None,
                            "loss": None,
                            "loss_image_to_text": None,
                            "loss_text_to_image": None,
                            "image_tower": None,
                            "text_tower": None,
                            "score_cap": int(score_cap),
                            "tile_count": 0,
                            "pair_count": m * n,
                            "scored_forward_pair_count": 0,
                            "scored_backward_pair_count": 0,
                            "scored_dot_product_count": 0,
                        }
                    )
                    continue

                positive_pair_count = sum(len(v) for v in pos_txt)
                P = F.linear(X, w_img)
                Q = F.linear(Y, w_txt)
                loss_out, loss_i2t_out, loss_t2i_out = ChunkedBidirLoss.apply(
                    P, Q, pos_txt, pos_img, m, n, int(score_cap)
                )
                # autograd.grad returns the parameter gradients without
                # populating (or accumulating into) ``weight.grad``.
                grad_img, grad_txt = torch.autograd.grad(
                    loss_out, (w_img, w_txt), allow_unused=False
                )
                # The two auxiliary side means are independent outputs; their
                # gradients are not requested, so detach for reporting only.
                loss_val = float(loss_out.detach().item())
                li2t = float(loss_i2t_out.detach().item())
                lt2i = float(loss_t2i_out.detach().item())
                gi_list = grad_img.detach().tolist()
                gt_list = grad_txt.detach().tolist()

                tiles = tile_count(m, n, int(score_cap))
                # Actual pairwise dot-product scores computed for this
                # scheme: the forward pass materialises each of the M*N pair
                # scores exactly once (the tiling is a partition, so the cap
                # only changes tile shape, never the count).  The exact
                # bounded backward replays the same M*N scores; that extra
                # work is reported separately below.
                scheme_forward_pairs = m * n
                scheme_backward_pairs = m * n
                scheme_total_dots = scheme_forward_pairs + scheme_backward_pairs
                scored_pair_total += scheme_forward_pairs
                scored_backward_total += scheme_backward_pairs
                scored_dot_total += scheme_total_dots
                trainable_count += 1

                scheme_results.append(
                    {
                        **common,
                        "trainable": True,
                        "reason": None,
                        "error": None,
                        "positive_pair_count": positive_pair_count,
                        "loss": loss_val,
                        "loss_image_to_text": li2t,
                        "loss_text_to_image": lt2i,
                        "image_tower": {
                            "projection": "Linear(bias=False)",
                            "weight_shape": list(grad_img.shape),
                            "weight_grad": gi_list,
                        },
                        "text_tower": {
                            "projection": "Linear(bias=False)",
                            "weight_shape": list(grad_txt.shape),
                            "weight_grad": gt_list,
                        },
                        "score_cap": int(score_cap),
                        "tile_count": tiles,
                        "pair_count": m * n,
                        "scored_forward_pair_count": scheme_forward_pairs,
                        "scored_backward_pair_count": scheme_backward_pairs,
                        "scored_dot_product_count": scheme_total_dots,
                    }
                )

            # Trial is a pure probe at the current weights: neither weights,
            # parameter grads nor the step counter were modified above.
            return {
                "ok": True,
                "step_count": self.step_count,
                "training_state_unchanged": True,
                "weights_used": weights_used,
                "score_cap": int(score_cap),
                "scheme_count": len(effective_schemes),
                "trainable_scheme_count": trainable_count,
                "skipped_scheme_count": len(effective_schemes) - trainable_count,
                "batch": {
                    "image_count": m,
                    "text_count": n,
                    "pair_count": m * n,
                },
                # Actual pairwise dot-product scores computed, summed over the
                # trainable schemes only (skipped schemes compute nothing):
                # each scheme counts its forward pass (M*N pairs) plus the
                # exact backward replay of the same M*N pairs.
                "scored_forward_pair_count": scored_pair_total,
                "scored_backward_pair_count": scored_backward_total,
                "scored_dot_product_count": scored_dot_total,
                "schemes": scheme_results,
            }

            return StepOutcome(
                loss=loss_val,
                loss_image_to_text=li2t,
                loss_text_to_image=lt2i,
                image_weight_grad=gi_list,
                text_weight_grad=gt_list,
                image_weight_after=image_after,
                text_weight_after=text_after,
                learning_rate=lr,
                sgd_applied=sgd_applied,
                score_cap=int(score_cap),
                tile_count=tile_count(m, n, int(score_cap)),
                pair_count=m * n,
                image_count=m,
                text_count=n,
                positive_pair_count=positive_pair_count,
                step_index=self.step_count,
                image_weight_grad_shape=tuple(grad_img.shape),
                text_weight_grad_shape=tuple(grad_txt.shape),
            )
