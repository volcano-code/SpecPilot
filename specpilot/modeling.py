"""Observed-action lookup and lightweight ridge predictors.

Both estimators see the same six causal state features and the same complete
training rounds. Validation reports prediction errors for actions that actually
ran; it does not invent labels for other actions or claim counterfactual regret.
NumPy is needed only by ``fit_ridge``. Loaded predictors use the standard library.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import tempfile
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

from .binding import binding_from_rounds, validate_binding
from .policy import Observation, Prediction
from .rounds import RoundRecord, finite_number, integer, load_rounds, strict_json_loads

MODEL_FORMAT = "specpilot.predictor"
MODEL_VERSION = 2
FEATURE_VERSION = "round-state-v1"
FEATURE_NAMES = (
    "log2_batch_size", "log2_padded_batch_size", "log2_1p_context_mean",
    "log2_1p_context_max", "log2_1p_recent_accept", "recent_accept_missing",
)
_N_FEATURES = len(FEATURE_NAMES)
_UNSUPPORTED = Prediction(0.0, 0.0, 0, 1.0, False)


def _features(obs: Observation) -> list[float]:
    # An explicit missing bit and separate domains distinguish None from zero.
    return [
        math.log2(obs.batch_size), math.log2(obs.padded_batch_size),
        math.log2(1.0 + obs.context_mean), math.log2(1.0 + obs.context_max),
        0.0 if obs.recent_accept is None else math.log2(1.0 + obs.recent_accept),
        float(obs.recent_accept is None),
    ]


def _observation(row: RoundRecord) -> Observation:
    return Observation(row.batch_size, row.padded_batch_size, row.context_mean,
                       row.context_max, row.recent_accept, row.step, 0)


def _cell_key(obs: Observation) -> list[int | None]:
    values = _features(obs)
    return [obs.batch_size, obs.padded_batch_size, math.floor(values[2]),
            math.floor(values[3]), None if obs.recent_accept is None else math.floor(values[4] * 2)]


def _domains(rows: list[RoundRecord]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int, int, bool], list[list[float]]] = defaultdict(list)
    for row in rows:
        grouped[(row.step, row.batch_size, row.padded_batch_size,
                 row.recent_accept is None)].append(_features(_observation(row)))
    return [
        {"step": step, "batch_size": batch, "padded_batch_size": padded,
         "history_missing": missing, "count": len(values),
         "feature_min": [min(column) for column in zip(*values)],
         "feature_max": [max(column) for column in zip(*values)]}
        for (step, batch, padded, missing), values in sorted(grouped.items())
    ]


def _source(rows: list[RoundRecord]) -> str:
    sources = {row.source for row in rows}
    return next(iter(sources)) if len(sources) == 1 else "mixed"


def _prepare(path: str | Path, allow_fixture: bool, kind: str) -> tuple[dict[str, Any], list[RoundRecord]]:
    raw_sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    rows = load_rounds(path, allow_fixture=allow_fixture)
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != raw_sha256:
        raise ValueError("Training rounds changed while being read")
    train = [row for row in rows if row.split == "train" and row.complete_round]
    if not train:
        raise ValueError("at least one complete train round is required")
    canonical = "\n".join(json.dumps(row.to_dict(), sort_keys=True, allow_nan=False) for row in rows)
    artifact: dict[str, Any] = {
        "schema_version": 1, "format": MODEL_FORMAT, "model_version": MODEL_VERSION,
        "kind": kind, "feature_version": FEATURE_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "environment_binding": binding_from_rounds(path, rows, rows_sha256=raw_sha256),
        "training": {
            "source": _source(rows),
            "contains_fixture_data": any(row.source == "fixture" for row in rows),
            "performance_claims_allowed": False,
            "evidence_scope": "prediction_errors_for_executed_actions_only",
            "recent_accept_unit": "prior_mean_accepted_draft_tokens_per_request",
            "feature_history_verified": False,
            "data_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
            "row_counts": {split: sum(row.split == split for row in rows) for split in ("train", "val", "test")},
            "complete_train_rounds": len(train),
            "excluded_incomplete_rounds": sum(not row.complete_round for row in rows),
        },
        "fit_config": {"domain_margin_log2": 0.15},
        "steps": sorted({row.step for row in train}), "domains": _domains(train),
        "model": {}, "metrics": {},
    }
    return artifact, rows


class _BasePredictor:
    def __init__(self, artifact: dict[str, Any]) -> None:
        self._artifact = artifact

    @property
    def metadata(self) -> dict[str, Any]:
        return deepcopy({key: value for key, value in self._artifact.items() if key != "model"})

    @property
    def contains_fixture_data(self) -> bool:
        return self._artifact["training"]["contains_fixture_data"]

    @property
    def steps(self) -> tuple[int, ...]:
        return tuple(self._artifact["steps"])

    def _domain(self, obs: Observation, step: int) -> tuple[int, bool]:
        values = _features(obs)
        margin = self._artifact["fit_config"]["domain_margin_log2"]
        for domain in self._artifact["domains"]:
            if (domain["step"] == step and domain["batch_size"] == obs.batch_size
                    and domain["padded_batch_size"] == obs.padded_batch_size
                    and domain["history_missing"] == (obs.recent_accept is None)):
                inside = all(low - margin <= value <= high + margin
                             for low, value, high in zip(domain["feature_min"], values, domain["feature_max"]))
                return domain["count"], inside
        return 0, False


class TablePredictor(_BasePredictor):
    def predict(self, observation: Observation, step: int) -> Prediction:
        if not isinstance(observation, Observation):
            raise TypeError("predict requires an Observation")
        integer(step, "step", minimum=1)
        support, inside = self._domain(observation, step)
        if not support:
            return _UNSUPPORTED
        features, key = _features(observation), _cell_key(observation)
        candidates = [cell for cell in self._artifact["model"]["cells"]
                      if cell["step"] == step and cell["key"][:2] == key[:2]
                      and (cell["key"][4] is None) == (key[4] is None)]
        if not candidates:
            return _UNSUPPORTED

        def distance(cell: dict[str, Any]) -> float:
            return math.sqrt(sum((features[index] - cell["features"][index]) ** 2 for index in (2, 3, 4)))

        exact = [cell for cell in candidates if cell["key"] == key]
        chosen = exact or sorted(candidates, key=distance)[:self._artifact["fit_config"]["neighbors"]]
        nearest = min(distance(cell) for cell in chosen)
        weights = [cell["count"] / (0.05 + distance(cell)) ** 2 for cell in chosen]
        total = sum(weights)
        round_ms = sum(weight * cell["round_ms"] for weight, cell in zip(weights, chosen)) / total
        tokens = sum(weight * cell["committed_tokens"] for weight, cell in zip(weights, chosen)) / total
        dispersion = max(max(cell["round_cv"], cell["token_cv"]) for cell in chosen)
        return Prediction(round_ms, tokens, sum(cell["count"] for cell in chosen),
                          dispersion + 0.25 * nearest,
                          inside and nearest <= self._artifact["fit_config"]["max_lookup_distance"])


class RidgePredictor(_BasePredictor):
    def predict(self, observation: Observation, step: int) -> Prediction:
        if not isinstance(observation, Observation):
            raise TypeError("predict requires an Observation")
        integer(step, "step", minimum=1)
        count, inside = self._domain(observation, step)
        fit = next((value for value in self._artifact["model"]["fits"] if value["step"] == step), None)
        if fit is None or count == 0:
            return _UNSUPPORTED
        features = [1.0] + [(value - mean) / scale for value, mean, scale in
                            zip(_features(observation), fit["feature_mean"], fit["feature_scale"])]
        try:
            ms = math.exp(math.fsum(x * y for x, y in zip(features, fit["round_coefficients"])))
            tokens = math.exp(math.fsum(x * y for x, y in zip(features, fit["token_coefficients"])))
            return Prediction(ms, tokens, count, fit["uncertainty"], inside)
        except (OverflowError, ValueError):
            return _UNSUPPORTED


def _prediction_metrics(predictor: _BasePredictor, rows: Iterable[RoundRecord]) -> dict[str, Any]:
    rows = list(rows)
    errors: list[tuple[float, float, float]] = []
    outside = 0
    for row in rows:
        result = predictor.predict(_observation(row), row.step)
        if result.support == 0 or result.round_ms <= 0 or result.committed_tokens <= 0:
            continue
        outside += int(not result.in_distribution)
        errors.append((abs(result.round_ms - row.round_ms),
                       abs(result.committed_tokens - row.committed_tokens),
                       abs(result.round_ms / result.committed_tokens - row.round_ms / row.committed_tokens)))
    return {
        "observed_rounds": len(rows), "predicted_rounds": len(errors),
        "unsupported_rounds": len(rows) - len(errors), "out_of_domain_rounds": outside,
        "round_ms_mae": statistics.fmean(error[0] for error in errors) if errors else None,
        "committed_tokens_mae": statistics.fmean(error[1] for error in errors) if errors else None,
        "ms_per_committed_token_mae": statistics.fmean(error[2] for error in errors) if errors else None,
    }


def _save(artifact: dict[str, Any], rows: list[RoundRecord], output_path: str | Path) -> dict[str, Any]:
    predictor = TablePredictor(artifact) if artifact["kind"] == "table" else RidgePredictor(artifact)
    artifact["metrics"] = {
        split: _prediction_metrics(predictor, (row for row in rows if row.split == split and row.complete_round))
        for split in ("train", "val", "test")
    }
    _validate_artifact(artifact)
    payload = json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n"
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         prefix=f".{destination.name}.", delete=False) as stream:
            temporary = stream.name
            stream.write(payload)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return artifact


def fit_table(rounds_path: str | Path, output_path: str | Path, *, allow_fixture: bool = False) -> dict[str, Any]:
    artifact, rows = _prepare(rounds_path, allow_fixture, "table")
    artifact["fit_config"].update(neighbors=4, max_lookup_distance=1.5)
    grouped: dict[tuple[Any, ...], list[RoundRecord]] = defaultdict(list)
    for row in rows:
        if row.split == "train" and row.complete_round:
            grouped[(row.step, *_cell_key(_observation(row)))].append(row)
    cells: list[dict[str, Any]] = []
    for key, group in sorted(grouped.items(), key=lambda item: repr(item[0])):
        ms = [row.round_ms for row in group]
        tokens = [float(row.committed_tokens) for row in group]
        mean_ms, mean_tokens = statistics.fmean(ms), statistics.fmean(tokens)
        cells.append({
            "step": key[0], "key": list(key[1:]), "count": len(group),
            "features": [statistics.fmean(column) for column in zip(*[_features(_observation(row)) for row in group])],
            "round_ms": mean_ms, "committed_tokens": mean_tokens,
            "round_cv": statistics.pstdev(ms) / mean_ms,
            "token_cv": statistics.pstdev(tokens) / mean_tokens,
        })
    artifact["model"] = {"cells": cells}
    return _save(artifact, rows, output_path)


def fit_ridge(rounds_path: str | Path, output_path: str | Path, *, allow_fixture: bool = False) -> dict[str, Any]:
    artifact, rows = _prepare(rounds_path, allow_fixture, "ridge")
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("fit_ridge requires numpy; loaded predictors do not") from exc
    alpha = 1.0
    artifact["fit_config"].update(alpha=alpha, uncertainty_method="ridge_loo_log_error_proxy")
    fits = []
    for step in artifact["steps"]:
        group = [row for row in rows if row.split == "train" and row.complete_round and row.step == step]
        raw = np.asarray([_features(_observation(row)) for row in group], dtype=float)
        mean, scale = raw.mean(axis=0), raw.std(axis=0)
        scale[scale < 1e-9] = 1.0
        design = np.column_stack([np.ones(len(group)), (raw - mean) / scale])
        targets = np.log(np.asarray([[row.round_ms, row.committed_tokens] for row in group], dtype=float))
        regularizer = np.eye(_N_FEATURES + 1) * alpha
        regularizer[0, 0] = 0.0
        normal = design.T @ design + regularizer
        coefficients = np.linalg.solve(normal, design.T @ targets)
        leverage = np.sum(design * np.linalg.solve(normal, design.T).T, axis=1)
        # LOO residuals are an empirical caution signal, not calibrated coverage.
        residuals = (design @ coefficients - targets) / np.maximum(1.0 - leverage[:, None], 0.05)
        uncertainty = math.expm1(min(float(np.sqrt(np.mean(residuals ** 2, axis=0)).max()), 20.0))
        fits.append({
            "step": step, "count": len(group), "feature_mean": mean.tolist(),
            "feature_scale": scale.tolist(), "round_coefficients": coefficients[:, 0].tolist(),
            "token_coefficients": coefficients[:, 1].tolist(), "uncertainty": uncertainty,
        })
    artifact["model"] = {"fits": fits}
    return _save(artifact, rows, output_path)


def _fields(value: Any, expected: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"invalid {name} fields")
    return value


def _vector(value: Any, name: str, length: int, *, positive: bool = False) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} must have {length} coefficients")
    for number in value:
        finite_number(number, name, minimum=-float.fromhex("0x1.fffffffffffffp+1023"))
        if positive and number <= 0:
            raise ValueError(f"{name} entries must be positive")
    return value


def _finite_tree(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("model contains a non-finite number")
    if isinstance(value, dict):
        for item in value.values():
            _finite_tree(item)
    elif isinstance(value, list):
        for item in value:
            _finite_tree(item)


def _validate_artifact(value: Any) -> None:
    version = value.get("model_version") if isinstance(value, dict) else None
    fields = {"schema_version", "format", "model_version", "kind", "feature_version",
              "feature_names", "training", "fit_config", "steps", "domains", "model", "metrics"}
    if version == MODEL_VERSION:
        fields.add("environment_binding")
    _fields(value, fields, "model")
    _finite_tree(value)
    if integer(value["schema_version"], "schema_version") != 1 or value["format"] != MODEL_FORMAT:
        raise ValueError("unsupported predictor format/schema")
    # Version 1 can still support old offline analysis. Deployment requires the
    # version-2 audited environment binding and cannot silently upgrade it.
    if integer(value["model_version"], "model_version") not in (1, MODEL_VERSION):
        raise ValueError("unsupported model_version")
    if value["feature_version"] != FEATURE_VERSION or value["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("unsupported feature version or feature order")
    if value["kind"] not in ("table", "ridge"):
        raise ValueError("unsupported predictor kind")
    train = _fields(value["training"], {"source", "contains_fixture_data", "performance_claims_allowed",
                    "evidence_scope", "recent_accept_unit", "feature_history_verified", "data_sha256",
                    "row_counts", "complete_train_rounds", "excluded_incomplete_rounds"}, "training metadata")
    if train["source"] not in ("engine", "fixture", "mixed"):
        raise ValueError("invalid training source")
    if not isinstance(train["contains_fixture_data"], bool) or train["contains_fixture_data"] != (train["source"] != "engine"):
        raise ValueError("inconsistent fixture provenance")
    if version == MODEL_VERSION:
        validate_binding(value["environment_binding"], train["source"])
    if train["performance_claims_allowed"] is not False or train["feature_history_verified"] is not False:
        raise ValueError("offline fitting cannot certify performance or feature causality")
    if train["evidence_scope"] != "prediction_errors_for_executed_actions_only":
        raise ValueError("unsupported evidence scope")
    if train["recent_accept_unit"] != "prior_mean_accepted_draft_tokens_per_request":
        raise ValueError("unsupported recent_accept units")
    digest = train["data_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid training data digest")
    counts = _fields(train["row_counts"], {"train", "val", "test"}, "split counts")
    for split, count in counts.items():
        integer(count, f"{split} count")
    complete_count = integer(train["complete_train_rounds"], "complete_train_rounds", minimum=1)
    if complete_count > counts["train"]:
        raise ValueError("training count exceeds train split")
    excluded = integer(train["excluded_incomplete_rounds"], "excluded_incomplete_rounds")
    if not counts["train"] - complete_count <= excluded <= sum(counts.values()) - complete_count:
        raise ValueError("incomplete round count is inconsistent with split counts")
    if version == MODEL_VERSION and value["environment_binding"]["status"] == "bound":
        if (excluded != 0 or value["environment_binding"]["merge_evidence"]["complete_rows"]
                != sum(counts.values())):
            raise ValueError("environment binding row counts differ from training metadata")
    steps = value["steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError("model steps must be a nonempty list")
    for step in steps:
        integer(step, "step", minimum=1)
    if sorted(set(steps)) != steps:
        raise ValueError("model steps must be sorted and unique")
    expected_config = {"domain_margin_log2", "neighbors", "max_lookup_distance"} if value["kind"] == "table" else {"domain_margin_log2", "alpha", "uncertainty_method"}
    config = _fields(value["fit_config"], expected_config, "fit configuration")
    if finite_number(config["domain_margin_log2"], "domain margin") > 1:
        raise ValueError("domain margin exceeds supported range")
    if value["kind"] == "table":
        if integer(config["neighbors"], "neighbors", minimum=1) > 128:
            raise ValueError("too many lookup neighbors")
        finite_number(config["max_lookup_distance"], "max_lookup_distance")
    elif finite_number(config["alpha"], "alpha") <= 0 or config["uncertainty_method"] != "ridge_loo_log_error_proxy":
        raise ValueError("invalid ridge fit configuration")
    if not isinstance(value["domains"], list) or not value["domains"]:
        raise ValueError("model has no observed domains")
    domain_ids = set()
    domain_counts: dict[int, int] = defaultdict(int)
    domains_by_id = {}
    for domain in value["domains"]:
        _fields(domain, {"step", "batch_size", "padded_batch_size", "history_missing", "count",
                         "feature_min", "feature_max"}, "domain")
        if integer(domain["step"], "domain step", minimum=1) not in steps:
            raise ValueError("domain step is absent from model steps")
        batch = integer(domain["batch_size"], "domain batch", minimum=1)
        integer(domain["padded_batch_size"], "domain padded batch", minimum=batch)
        if not isinstance(domain["history_missing"], bool):
            raise ValueError("history_missing must be boolean")
        domain_id = (domain["step"], batch, domain["padded_batch_size"], domain["history_missing"])
        if domain_id in domain_ids:
            raise ValueError("duplicate model domain")
        domain_ids.add(domain_id)
        domains_by_id[domain_id] = domain
        domain_counts[domain["step"]] += integer(domain["count"], "domain count", minimum=1)
        low = _vector(domain["feature_min"], "feature_min", _N_FEATURES)
        high = _vector(domain["feature_max"], "feature_max", _N_FEATURES)
        if any(a > b for a, b in zip(low, high)):
            raise ValueError("reversed model domain bounds")
        if any(number < 0 for number in low + high) or low[2] > low[3] or high[2] > high[3]:
            raise ValueError("invalid state feature domain")
        for index, expected in ((0, math.log2(batch)), (1, math.log2(domain["padded_batch_size"])),
                                (5, float(domain["history_missing"]))):
            if low[index] != expected or high[index] != expected:
                raise ValueError("domain categorical features do not match their metadata")
        if domain["history_missing"] and (low[4] != 0 or high[4] != 0):
            raise ValueError("missing acceptance history must use the explicit missing domain")
    if sum(domain_counts.values()) != complete_count or set(domain_counts) != set(steps):
        raise ValueError("observed domain counts do not match training metadata")
    seen_steps, model_count = set(), 0
    if value["kind"] == "table":
        model = _fields(value["model"], {"cells"}, "lookup model")
        if not isinstance(model["cells"], list) or not model["cells"]:
            raise ValueError("lookup model has no cells")
        keys = set()
        cell_domain_counts: dict[tuple[Any, ...], int] = defaultdict(int)
        for cell in model["cells"]:
            _fields(cell, {"step", "key", "count", "features", "round_ms", "committed_tokens",
                           "round_cv", "token_cv"}, "lookup cell")
            step = integer(cell["step"], "cell step", minimum=1)
            seen_steps.add(step)
            key = cell["key"]
            if not isinstance(key, list) or len(key) != 5:
                raise ValueError("invalid lookup key")
            for index in range(4):
                integer(key[index], "lookup key", minimum=1 if index < 2 else 0)
            if key[1] < key[0]:
                raise ValueError("lookup padding is smaller than batch")
            if key[4] is not None:
                integer(key[4], "acceptance bucket")
            identity = (step, *key)
            if identity in keys:
                raise ValueError("duplicate lookup cell")
            keys.add(identity)
            domain_id = (step, key[0], key[1], key[4] is None)
            if domain_id not in domain_ids:
                raise ValueError("lookup cell has no matching observed domain")
            count = integer(cell["count"], "cell count", minimum=1)
            model_count += count
            cell_domain_counts[domain_id] += count
            features = _vector(cell["features"], "cell features", _N_FEATURES)
            domain = domains_by_id[domain_id]
            if any(not low - 1e-10 <= feature <= high + 1e-10 for low, feature, high in
                   zip(domain["feature_min"], features, domain["feature_max"])):
                raise ValueError("lookup centroid is outside its observed domain")
            if any(not bucket - 1e-10 <= features[index] < bucket + 1 + 1e-10
                   for index, bucket in ((2, key[2]), (3, key[3]))):
                raise ValueError("lookup centroid does not match its context bucket")
            if key[4] is not None and not key[4] - 1e-10 <= features[4] * 2 < key[4] + 1 + 1e-10:
                raise ValueError("lookup centroid does not match its acceptance bucket")
            for name in ("round_ms", "committed_tokens"):
                if finite_number(cell[name], name) <= 0:
                    raise ValueError("lookup predictions must be positive")
            for name in ("round_cv", "token_cv"):
                finite_number(cell[name], name)
        if any(cell_domain_counts[domain_id] != domain["count"] for domain_id, domain in domains_by_id.items()):
            raise ValueError("lookup counts differ from their observed domains")
    else:
        model = _fields(value["model"], {"fits"}, "ridge model")
        if not isinstance(model["fits"], list) or not model["fits"]:
            raise ValueError("ridge model has no action fits")
        for fit in model["fits"]:
            _fields(fit, {"step", "count", "feature_mean", "feature_scale", "round_coefficients",
                          "token_coefficients", "uncertainty"}, "ridge fit")
            step = integer(fit["step"], "fit step", minimum=1)
            if step in seen_steps:
                raise ValueError("duplicate ridge action fit")
            seen_steps.add(step)
            count = integer(fit["count"], "fit count", minimum=1)
            if count != domain_counts.get(step):
                raise ValueError("ridge action count differs from observed data")
            model_count += count
            _vector(fit["feature_mean"], "feature_mean", _N_FEATURES)
            _vector(fit["feature_scale"], "feature_scale", _N_FEATURES, positive=True)
            _vector(fit["round_coefficients"], "round coefficients", _N_FEATURES + 1)
            _vector(fit["token_coefficients"], "token coefficients", _N_FEATURES + 1)
            finite_number(fit["uncertainty"], "uncertainty")
    if seen_steps != set(steps) or model_count != complete_count:
        raise ValueError("model actions/counts differ from the training observations")
    metrics = _fields(value["metrics"], {"train", "val", "test"}, "metrics")
    metric_fields = {"observed_rounds", "predicted_rounds", "unsupported_rounds", "out_of_domain_rounds",
                     "round_ms_mae", "committed_tokens_mae", "ms_per_committed_token_mae"}
    total_observed = 0
    for split, raw_metric in metrics.items():
        metric = _fields(raw_metric, metric_fields, f"{split} metrics")
        observed = integer(metric["observed_rounds"], "observed_rounds")
        predicted = integer(metric["predicted_rounds"], "predicted_rounds")
        unsupported = integer(metric["unsupported_rounds"], "unsupported_rounds")
        outside = integer(metric["out_of_domain_rounds"], "out_of_domain_rounds")
        if predicted + unsupported != observed or outside > predicted or observed > counts[split]:
            raise ValueError("prediction metric counts are inconsistent")
        if split == "train" and observed != complete_count:
            raise ValueError("train metric count differs from complete train rounds")
        total_observed += observed
        for name in ("round_ms_mae", "committed_tokens_mae", "ms_per_committed_token_mae"):
            if predicted == 0:
                if metric[name] is not None:
                    raise ValueError("empty prediction metrics must be null")
            else:
                finite_number(metric[name], name)
    if total_observed + excluded != sum(counts.values()):
        raise ValueError("complete metric counts and incomplete count do not cover the data")


def load_predictor(path: str | Path) -> TablePredictor | RidgePredictor:
    artifact = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    _validate_artifact(artifact)
    return TablePredictor(artifact) if artifact["kind"] == "table" else RidgePredictor(artifact)
