"""Pydantic schemas for the single-step training and batch-trial APIs."""

from __future__ import annotations

from typing import Optional, Union

from pydantic import BaseModel, Field, model_validator

from .config import settings

# Artifact numbers may be strings ("ART-A") or numeric (1001); the kernel
# normalises them with str() so "1001" and 1001 refer to the same artifact.
ArtifactId = Union[str, int]


def _check_rows_and_widths(
    image_features: list[list[float]],
    image_ids: list[ArtifactId],
    text_features: list[list[float]],
    text_ids: list[ArtifactId],
) -> None:
    """Shared shape validation for step and trial payloads."""
    if len(image_features) != len(image_ids):
        raise ValueError(
            f"image_features has {len(image_features)} rows but "
            f"image_ids has {len(image_ids)} entries"
        )
    if len(text_features) != len(text_ids):
        raise ValueError(
            f"text_features has {len(text_features)} rows but "
            f"text_ids has {len(text_ids)} entries"
        )

    img_width = len(image_features[0])
    if img_width == 0:
        raise ValueError("image feature vectors must be non-empty")
    for k, row in enumerate(image_features):
        if len(row) != img_width:
            raise ValueError(
                f"image_features row {k} has width {len(row)}, expected {img_width}"
            )

    txt_width = len(text_features[0])
    if txt_width == 0:
        raise ValueError("text feature vectors must be non-empty")
    for k, row in enumerate(text_features):
        if len(row) != txt_width:
            raise ValueError(
                f"text_features row {k} has width {len(row)}, expected {txt_width}"
            )


class TrainStepRequest(BaseModel):
    """One training step batch.

    ``image_features[k]`` is the feature vector of the k-th photo (or image
    item) and ``image_ids[k]`` its artifact number; several rows may share the
    same artifact number (multiple photos).  Text side is analogous and may
    contain several descriptions per artifact.  Every same-number
    image/text pair is a positive.
    """

    image_features: list[list[float]] = Field(
        ..., min_length=1, description="M image feature vectors"
    )
    image_ids: list[ArtifactId] = Field(..., min_length=1, description="Artifact number per image row")
    text_features: list[list[float]] = Field(
        ..., min_length=1, description="N text feature vectors"
    )
    text_ids: list[ArtifactId] = Field(..., min_length=1, description="Artifact number per text row")

    score_cap: int = Field(
        default=settings.default_score_cap,
        ge=1,
        description="Max number of pairwise scores kept live at once; >= 1. "
        "Smaller than a row width is allowed.",
    )
    learning_rate: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="SGD learning rate for this step; defaults to LEARNING_RATE. "
        "0 computes and returns gradients without changing weights.",
    )

    @model_validator(mode="after")
    def _validate(self) -> "TrainStepRequest":
        _check_rows_and_widths(
            self.image_features, self.image_ids, self.text_features, self.text_ids
        )
        return self


class TrialScheme(BaseModel):
    """One proofreading correction scheme for the description side.

    ``text_id_by_row`` maps a **0-based description row number** to the
    corrected artifact number for that row.  Rows not listed keep their
    original number, so ``{}`` is the empty scheme that evaluates the batch
    exactly as recorded.  Only the description/text side is renumbered.
    """

    name: Optional[str] = Field(
        default=None,
        description="Optional scheme label; generated as scheme-<index> if absent.",
    )
    text_id_by_row: dict[int, ArtifactId] = Field(
        default_factory=dict,
        description="0-based text row -> corrected artifact number.",
    )


class BatchTrialRequest(BaseModel):
    """Non-mutating trial of several correction schemes on one batch.

    The two towers are evaluated at the *current* training weights, shared by
    every scheme in this request.  No SGD update is applied and the step
    counter does not advance.
    """

    image_features: list[list[float]] = Field(
        ..., min_length=1, description="M image feature vectors"
    )
    image_ids: list[ArtifactId] = Field(..., min_length=1, description="Artifact number per image row")
    text_features: list[list[float]] = Field(
        ..., min_length=1, description="N text feature vectors"
    )
    text_ids: list[ArtifactId] = Field(..., min_length=1, description="Artifact number per text row")
    schemes: list[TrialScheme] = Field(
        default_factory=list,
        description="Correction schemes.  Omitted/[] behaves like one empty "
        "scheme that keeps all original numbers.",
    )
    score_cap: int = Field(
        default=settings.default_score_cap,
        ge=1,
        description="Max number of pairwise scores kept live at once; >= 1. "
        "Smaller than a row width is allowed.",
    )

    @model_validator(mode="after")
    def _validate(self) -> "BatchTrialRequest":
        _check_rows_and_widths(
            self.image_features, self.image_ids, self.text_features, self.text_ids
        )
        for scheme_index, scheme in enumerate(self.schemes):
            for row in scheme.text_id_by_row:
                if row < 0 or row >= len(self.text_ids):
                    label = scheme.name or f"scheme-{scheme_index}"
                    raise ValueError(
                        f"scheme {label!r} references text row {row}, but the "
                        f"batch has {len(self.text_ids)} text rows "
                        f"(valid 0..{len(self.text_ids) - 1})"
                    )
        return self
