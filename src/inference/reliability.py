"""Optional validation thresholds for the read-only TF-IDF serving bundle."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

LOG = logging.getLogger("uvicorn.error.newsbench")
SIDECAR = "reliability.json"
CHECKSUM = SIDECAR + ".sha256"
ALPHA = 0.1
TARGET_FPR = 0.05
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Reliability(BaseModel):
    """Per-article triage signals from the calibrated class probabilities."""

    prediction_set: list[str]
    set_size: int = Field(ge=0, le=4)
    needs_review: bool
    ood_score: float = Field(ge=0, le=1, description="Maximum calibrated probability")
    ood_flag: bool


class Thresholds(BaseModel):
    """Versioned offline artifact. The serving image needs no evaluation dependencies."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)
    schema_version: Literal[1]
    model: Literal["baseline"]
    bundle_manifest_sha256: Digest
    validation_sha256: Digest
    probabilities_sha256: Digest
    n_validation: int = Field(gt=0)
    conformal_method: Literal["lac"]
    alpha: float = Field(ge=ALPHA, le=ALPHA)
    lac_quantile: float = Field(ge=0, le=1)
    ood_method: Literal["msp"]
    target_fpr: float = Field(ge=TARGET_FPR, le=TARGET_FPR)
    ood_threshold: float = Field(ge=0.25, le=1)

    def signals(self, probabilities: dict[str, float]) -> Reliability:
        """Preserve manifest order, including ties at the LAC boundary."""
        labels = [k for k, p in probabilities.items() if 1.0 - p <= self.lac_quantile]
        score = max(probabilities.values())
        return Reliability(
            prediction_set=labels,
            set_size=len(labels),
            needs_review=len(labels) != 1,
            ood_score=score,
            ood_flag=score < self.ood_threshold,
        )


def manifest_digest(raw: bytes) -> str:
    """Bind thresholds to the verified graph, tokenizer, temperature and data across OSes."""
    canonical = json.dumps(json.loads(raw), sort_keys=True).encode()
    return hashlib.sha256(canonical).hexdigest()


def load_sidecar(bundle: Path, manifest: bytes) -> Thresholds | None:
    """Verify exactly the bytes parsed. A sidecar failure disables only the extra fields."""
    try:
        raw = (bundle / SIDECAR).read_bytes()
        expected = (bundle / CHECKSUM).read_bytes().strip()
        if hashlib.sha256(raw).hexdigest().encode("ascii") != expected:
            raise ValueError("checksum mismatch")
        thresholds = Thresholds.model_validate_json(raw)
        if thresholds.bundle_manifest_sha256 != manifest_digest(manifest):
            raise ValueError("bundle manifest mismatch")
        return thresholds
    except FileNotFoundError:
        LOG.warning("Reliability sidecar or checksum missing. Returning null reliability.")
    except (OSError, ValueError) as exc:
        LOG.warning(
            "Reliability sidecar verification failed (%s). Returning null reliability.", exc
        )
    return None
