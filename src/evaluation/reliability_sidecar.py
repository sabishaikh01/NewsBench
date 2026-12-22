"""Generate serving thresholds using only the saved TF-IDF validation predictions."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.special import softmax

from src.evaluation import conformal, ood
from src.inference.predictor import LABELS, Manifest
from src.inference.reliability import (
    ALPHA,
    CHECKSUM,
    SIDECAR,
    TARGET_FPR,
    Thresholds,
    manifest_digest,
)
from src.utils.config import digest, read_json

LOG = logging.getLogger(__name__)


def _replace(path: Path, data: bytes) -> None:
    """Publish atomically and allow the unprivileged serving container to read the file."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        handle.write(data)
    try:
        temp.chmod(0o644)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def generate(bundle: Path, baseline: Path, processed: Path) -> Thresholds:
    """Validate the export's provenance without loading a model or reading test arrays."""
    raw = (bundle / "manifest.json").read_bytes()
    manifest = Manifest.model_validate_json(raw)
    if manifest.graph != "model.linear.onnx":
        raise ValueError("Reliability requires the TF-IDF baseline bundle")
    manifest.verify_files(bundle)
    source = json.loads(raw)
    stats = read_json(baseline / "stats.json")
    calibration = read_json(baseline / "calibration.json")
    if not source["source_model"] == stats["version"] == digest(baseline / "pipeline.joblib"):
        raise ValueError("Bundle and baseline model hashes differ")
    if calibration["fitted_on"] != "val" or calibration["temperature"] != manifest.temperature:
        raise ValueError("Bundle does not match the stored validation temperature")

    data_manifest = processed / "manifest.json"
    if not source["data_version"] == stats["dataset"] == digest(data_manifest):
        raise ValueError("Bundle and validation dataset versions differ")
    data = read_json(data_manifest)
    val = data["splits"]["val"]
    parquet = processed / "val.parquet"
    if data["inputs"]["classes"] != LABELS or digest(parquet) != val["sha256"]:
        raise ValueError("Validation class order or checksum mismatch")
    labels = pd.read_parquet(parquet, columns=["label"])["label"].to_numpy()
    with np.load(baseline / "predictions.npz", allow_pickle=False) as arrays:
        logits = np.asarray(arrays["val_logits"], dtype=np.float64)
        if (
            logits.shape != (val["rows"], len(LABELS))
            or not np.isfinite(logits).all()
            or not np.array_equal(arrays["val_labels"], labels)
        ):
            raise ValueError("Invalid or misaligned validation predictions")

    # Match conformal_run's saved-temperature reconstruction. No temperature fitting.
    probabilities = np.asarray(softmax(logits / manifest.temperature, axis=1), dtype="<f8")
    # threshold() flags high values. Negate MSP so the API can use a strict lower cutoff.
    cutoff = -ood.threshold(-probabilities.max(axis=1), TARGET_FPR)
    thresholds = Thresholds(
        schema_version=1,
        model="baseline",
        bundle_manifest_sha256=manifest_digest(raw),
        validation_sha256=val["sha256"],
        probabilities_sha256=hashlib.sha256(probabilities.tobytes(order="C")).hexdigest(),
        n_validation=len(labels),
        conformal_method="lac",
        alpha=ALPHA,
        lac_quantile=conformal.calibrate(probabilities, labels, "lac", ALPHA),
        ood_method="msp",
        target_fpr=TARGET_FPR,
        ood_threshold=cutoff,
    )
    # Single-line JSON without a newline keeps the detached digest stable across checkouts.
    payload = json.dumps(thresholds.model_dump(), sort_keys=True, allow_nan=False).encode()
    checksum = hashlib.sha256(payload).hexdigest()
    _replace(bundle / SIDECAR, payload)
    _replace(bundle / CHECKSUM, checksum.encode("ascii"))
    LOG.info("Wrote %s from %d validation rows, sha256=%s", bundle / SIDECAR, len(labels), checksum)
    return thresholds
