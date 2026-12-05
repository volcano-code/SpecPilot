"""Reproducible prompt preparation with group splits and actual token counts.

This module does not download models, accept model licenses, or use character
counts as model tokens. Formal preparation requires a locally available,
content-pinned target tokenizer. Fixture tokenization is deliberately separate.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import re
import tempfile
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from .io import read_json, reject_constant, write_json
from .trace import prompt_id

DATASET_VERSION = 1
SPLITS = ("train", "val", "test")
MAX_SOURCE_BYTES = 64 * 1024 * 1024
MAX_SOURCE_RECORDS = 100_000
_HEX40 = re.compile(r"[0-9a-f]{40}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")


def _digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _positive(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


def _revision(value: Any, name: str) -> str:
    if not isinstance(value, str) or not (_HEX40.fullmatch(value) or _HEX64.fullmatch(value)):
        raise ValueError(f"{name} must be an immutable full 40/64-character lowercase commit hash")
    return value


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA256")
    return value


def _object(value: Any, fields: set[str], name: str) -> dict:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{name} fields must be exactly {sorted(fields)}")
    return value


def _load_config(path: str | Path, *, allow_fixture: bool) -> tuple[dict, Path]:
    path = Path(path).resolve()
    config = read_json(path)
    _object(config, {"schema_version", "name", "seed", "sources", "models", "tokenizer",
                     "budgets", "split_ratios", "grouping", "length_bucket_edges",
                     "minimum_per_split"}, "dataset config")
    if config["schema_version"] != DATASET_VERSION:
        raise ValueError("Unsupported dataset schema_version")
    _text(config["name"], "name")
    if isinstance(config["seed"], bool) or not isinstance(config["seed"], int):
        raise ValueError("seed must be an integer")
    _positive(config["minimum_per_split"], "minimum_per_split")
    sources = config["sources"]
    if not isinstance(sources, list) or not sources:
        raise ValueError("sources must be a nonempty list")
    names = set()
    for source in sources:
        _object(source, {"id", "path", "url", "revision", "sha256", "license", "text_field",
                         "id_field", "group_field", "fixture"}, "source")
        name = _text(source["id"], "source.id")
        if name in names:
            raise ValueError("Duplicate source id")
        names.add(name)
        _text(source["path"], "source.path")
        _text(source["url"], "source.url")
        _text(source["license"], "source.license")
        _text(source["text_field"], "source.text_field")
        _revision(source["revision"], "source.revision")
        _sha(source["sha256"], "source.sha256")
        for field in ("id_field", "group_field"):
            if source[field] is not None:
                _text(source[field], f"source.{field}")
        if not isinstance(source["fixture"], bool):
            raise ValueError("source.fixture must be boolean")
        if source["fixture"] and not allow_fixture:
            raise ValueError("Fixture source requires --allow-fixture")
    _object(config["models"], {"target", "draft"}, "models")
    for model in config["models"].values():
        _object(model, {"id", "revision"}, "model")
        _text(model["id"], "model.id")
        _revision(model["revision"], "model.revision")
    tok = config["tokenizer"]
    _object(tok, {"backend", "path", "model_id", "revision", "files", "add_special_tokens",
                  "mode", "transformers_version", "tokenizers_version"}, "tokenizer")
    if tok["backend"] not in {"transformers", "fixture_lexical"}:
        raise ValueError("tokenizer.backend must be transformers or fixture_lexical")
    if tok["backend"] == "fixture_lexical" and not allow_fixture:
        raise ValueError("Fixture tokenizer requires --allow-fixture")
    _text(tok["path"], "tokenizer.path")
    if tok["model_id"] != config["models"]["target"]["id"] or tok["revision"] != config["models"]["target"]["revision"]:
        raise ValueError("Tokenizer must be pinned to the exact target model/revision")
    if tok["mode"] != "raw_completions" or tok["add_special_tokens"] is not True:
        raise ValueError("Supported protocol is raw /v1/completions with add_special_tokens=true")
    for name in ("transformers_version", "tokenizers_version"):
        if tok["backend"] == "transformers":
            if not isinstance(tok[name], str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,2}", tok[name]):
                raise ValueError(f"tokenizer.{name} must pin an exact release version")
        elif tok[name] is not None:
            raise ValueError("Fixture tokenizer has no Transformers/tokenizers version")
    if not isinstance(tok["files"], dict):
        raise ValueError("tokenizer.files must be an object")
    if tok["backend"] == "transformers" and not {"tokenizer.json", "tokenizer_config.json"}.issubset(tok["files"]):
        raise ValueError("Pin tokenizer.json and tokenizer_config.json at minimum")
    for name, pin in tok["files"].items():
        if Path(name).name != name or name.startswith(".") or not name.endswith(".json"):
            raise ValueError("Tokenizer file names must be plain JSON filenames")
        if not isinstance(pin, dict) or not pin or set(pin) - {"sha256", "git_blob_sha1"}:
            raise ValueError("Tokenizer files require sha256 and/or git_blob_sha1 pins")
        if "sha256" in pin:
            _sha(pin["sha256"], "tokenizer file SHA256")
        if "git_blob_sha1" in pin and (not isinstance(pin["git_blob_sha1"], str) or not _HEX40.fullmatch(pin["git_blob_sha1"])):
            raise ValueError("Tokenizer git_blob_sha1 must be a full 40-character hash")
    budgets = _object(config["budgets"], {"context_length", "max_input_tokens", "max_output_tokens"}, "budgets")
    for name, value in budgets.items():
        _positive(value, f"budgets.{name}")
    if budgets["max_input_tokens"] + budgets["max_output_tokens"] > budgets["context_length"]:
        raise ValueError("Input plus output token budget exceeds context_length")
    ratios = _object(config["split_ratios"], set(SPLITS), "split_ratios")
    for value in ratios.values():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Each split ratio must be finite and positive")
    if not math.isclose(sum(ratios.values()), 1.0, abs_tol=1e-12):
        raise ValueError("Split ratios must sum to one")
    grouping = _object(config["grouping"], {"near_duplicate_jaccard", "shingle_size", "numeric_templates"}, "grouping")
    threshold = grouping["near_duplicate_jaccard"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not .5 <= threshold <= 1:
        raise ValueError("near_duplicate_jaccard must be in [0.5,1]")
    if _positive(grouping["shingle_size"], "shingle_size") > 8:
        raise ValueError("shingle_size must be <= 8")
    if grouping["numeric_templates"] is not True:
        raise ValueError("numeric_templates must remain enabled")
    edges = config["length_bucket_edges"]
    if not isinstance(edges, list) or not edges:
        raise ValueError("length_bucket_edges must be a nonempty list")
    for edge in edges:
        _positive(edge, "bucket edge")
    if edges != sorted(set(edges)) or edges[-1] != budgets["max_input_tokens"]:
        raise ValueError("Bucket edges must increase and end at max_input_tokens")
    return config, path.parent


def normalized_prompt(text: str) -> str:
    """NFKC, case and whitespace normalization; original prompt is retained."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _template_tokens(text: str) -> tuple[str, ...]:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"\d+(?:[.,]\d+)*", " NUM ", text)
    return tuple(re.findall(r"\w+", text, flags=re.UNICODE))


def group_prompts(records: list[dict], *, threshold: float = .8, shingle_size: int = 3) -> tuple[list[dict], dict]:
    """Connected components of declared families, exact and token-shingle peers.

    This is a deterministic lexical guard, not a semantic decontamination claim.
    Transitive components are assigned together, even if endpoint similarity is
    below threshold. Shingle candidates are complete for nonzero Jaccard.
    """
    if not .5 <= threshold <= 1 or isinstance(shingle_size, bool) or not isinstance(shingle_size, int) or shingle_size < 1:
        raise ValueError("Invalid grouping threshold or shingle size")
    rows = sorted((dict(row) for row in records), key=lambda row: row["record_id"])
    if len({row["record_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate source record id")
    parents = list(range(len(rows)))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(a: int, b: int) -> None:
        a, b = root(a), root(b)
        parents[max(a, b)] = min(a, b)

    exact, templates, families = {}, {}, {}
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    shingle_sets = []
    links = Counter()
    for i, row in enumerate(rows):
        normalized = normalized_prompt(row["prompt"])
        row["normalized_prompt_sha256"] = prompt_id(normalized)
        tokens = _template_tokens(row["prompt"])
        for registry, key, label in (
            (exact, normalized, "normalized_exact"),
            (templates, tokens, "numeric_template"),
            (families, row.get("declared_group"), "declared_family"),
        ):
            if key is None:
                continue
            if key in registry:
                union(i, registry[key])
                links[label] += 1
            else:
                registry[key] = i
        shingles = {tokens[j:j + shingle_size] for j in range(max(1, len(tokens) - shingle_size + 1))}
        candidates = {j for shingle in shingles for j in index.get(shingle, [])}
        for j in sorted(candidates):
            other = shingle_sets[j]
            if min(len(shingles), len(other)) < threshold * max(len(shingles), len(other)):
                continue
            common = len(shingles & other)
            if common / len(shingles | other) >= threshold:
                union(i, j)
                links["near_duplicate"] += 1
        shingle_sets.append(shingles)
        for shingle in shingles:
            index[shingle].append(i)
    members: dict[int, list[str]] = defaultdict(list)
    for i, row in enumerate(rows):
        members[root(i)].append(row["record_id"])
    identifiers = {key: _digest(_canonical(value)) for key, value in members.items()}
    for i, row in enumerate(rows):
        row["group_id"] = identifiers[root(i)]
    stats = {"records": len(rows), "groups": len(members),
             "largest_group": max((len(value) for value in members.values()), default=0),
             "links": dict(sorted(links.items())), "semantic_deduplication_verified": False}
    return rows, stats


def _read_sources(config: dict, base: Path) -> tuple[list[dict], list[dict]]:
    records, source_manifest = [], []
    for source in sorted(config["sources"], key=lambda item: item["id"]):
        path = (base / source["path"]).resolve()
        if not path.is_file() or path.stat().st_size > MAX_SOURCE_BYTES:
            raise ValueError(f"Missing or oversized source file: {path}")
        blob = path.read_bytes()
        if _digest(blob) != source["sha256"]:
            raise ValueError(f"Source hash mismatch: {source['id']}")
        count = 0
        # JSON Lines uses LF record separators. U+2028/U+2029/NEL may legally
        # occur inside a JSON string and must never split a prompt record.
        for line_number, line in enumerate(blob.decode("utf-8").split("\n"), 1):
            if not line.strip():
                continue
            row = json.loads(line, parse_constant=reject_constant)
            if not isinstance(row, dict):
                raise ValueError(f"Source {source['id']} row {line_number} must be an object")
            text = _text(row.get(source["text_field"]), "source prompt")
            original_id = row.get(source["id_field"]) if source["id_field"] else str(line_number)
            if isinstance(original_id, bool) or not isinstance(original_id, (str, int)) or not str(original_id):
                raise ValueError("Source id field must be a string or integer")
            declared = row.get(source["group_field"]) if source["group_field"] else None
            if source["group_field"] and (isinstance(declared, bool) or not isinstance(declared, (str, int)) or not str(declared)):
                raise ValueError("Configured group_field must be populated on every row")
            records.append({"record_id": source["id"] + ":" + str(original_id), "prompt": text,
                            "source": source["id"], "original_id": str(original_id),
                            "source_line": line_number, "prompt_id": prompt_id(text),
                            "declared_group": str(declared) if declared is not None else None})
            count += 1
            if len(records) > MAX_SOURCE_RECORDS:
                raise ValueError("Source record bound exceeded; shard explicitly")
        if count == 0:
            raise ValueError("Source has no prompt records")
        source_manifest.append({key: source[key] for key in source if key != "path"} |
                               {"bytes": len(blob), "records": count})
    return records, source_manifest


def _load_tokenizer(config: dict, base: Path) -> tuple[Callable[[str], list[int]], dict]:
    tok = config["tokenizer"]
    if tok["backend"] == "fixture_lexical":
        return (lambda text: list(range(len(re.findall(r"\w+|[^\w\s]", text)) + 1))), {
            "backend": "fixture_lexical", "model_id": tok["model_id"], "revision": tok["revision"],
            "mode": tok["mode"], "add_special_tokens": True, "files": {},
            "transformers_version": None, "tokenizers_version": None,
            "measurement_scope": "software_fixture_only_not_model_tokens"}
    directory = (base / tok["path"]).resolve()
    if not directory.is_dir():
        raise ValueError(f"Target tokenizer directory unavailable: {directory}; supply authorized local tokenizer assets")
    # Copy only pinned assets to an isolated directory: AutoTokenizer must never
    # read unpinned tokenizer metadata, Python files, or a mutable hub cache.
    blobs, manifest = {}, {}
    for name, pin in sorted(tok["files"].items()):
        path = directory / name
        if not path.is_file() or path.stat().st_size > MAX_SOURCE_BYTES:
            raise ValueError(f"Missing or oversized pinned tokenizer asset: {name}")
        blob = path.read_bytes()
        actual_sha = _digest(blob)
        actual_git = hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest()
        if ("sha256" in pin and actual_sha != pin["sha256"]) or ("git_blob_sha1" in pin and actual_git != pin["git_blob_sha1"]):
            raise ValueError(f"Tokenizer asset hash mismatch: {name}")
        blobs[name] = blob
        manifest[name] = {"sha256": actual_sha, "git_blob_sha1": actual_git, "bytes": len(blob)}
    for package in ("transformers", "tokenizers"):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ValueError(f"Install pinned {package}=={tok[package + '_version']} for formal dataset preparation") from exc
        if version != tok[package + "_version"]:
            raise ValueError(f"{package} version mismatch: expected {tok[package + '_version']}, found {version}")
    from transformers import AutoTokenizer
    with tempfile.TemporaryDirectory(prefix="specpilot-tokenizer-") as temporary:
        for name, blob in blobs.items():
            (Path(temporary) / name).write_bytes(blob)
        tokenizer = AutoTokenizer.from_pretrained(temporary, local_files_only=True, trust_remote_code=False, use_fast=True)
        # A fast tokenizer retains its model in memory after the isolated files
        # disappear; reject a slow tokenizer that might lazily read extra files.
        if not tokenizer.is_fast:
            raise ValueError("Formal preparation requires the pinned fast tokenizer")

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=True, truncation=False)

    return encode, {"backend": "transformers", "model_id": tok["model_id"], "revision": tok["revision"],
                    "mode": tok["mode"], "add_special_tokens": True, "files": manifest,
                    "transformers_version": tok["transformers_version"], "tokenizers_version": tok["tokenizers_version"],
                    "measurement_scope": "local_target_tokenizer_raw_completion_ids"}


def length_bucket(tokens: int, edges: list[int]) -> str:
    lower = 1
    for upper in edges:
        if lower <= tokens <= upper:
            return f"{lower}-{upper}"
        lower = upper + 1
    raise ValueError("Token count is outside configured length buckets")


def _split(group_id: str, seed: int, ratios: dict) -> str:
    score = int.from_bytes(hashlib.sha256(f"{seed}:{group_id}".encode()).digest(), "big") / 2**256
    if score < ratios["train"]:
        return "train"
    return "val" if score < ratios["train"] + ratios["val"] else "test"


def prepare_dataset(config_path: str | Path, output_dir: str | Path, *, allow_fixture: bool = False) -> dict:
    """Prepare immutable split JSONLs from local, hash-checked source assets.

    All grouping occurs before length filtering or split assignment. The entire
    bundle is checked in a sibling staging directory before publication, so a
    failed self-check leaves no apparently successful output. Existing outputs
    and output symlinks are refused.
    """
    config, base = _load_config(config_path, allow_fixture=allow_fixture)
    output = Path(output_dir).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("Dataset output must not exist")
    rows, sources = _read_sources(config, base)
    encode, tokenizer = _load_tokenizer(config, base)
    rows, groups = group_prompts(rows, threshold=config["grouping"]["near_duplicate_jaccard"],
                                 shingle_size=config["grouping"]["shingle_size"])
    splits: dict[str, list[dict]] = {split: [] for split in SPLITS}
    excluded = []
    for row in rows:
        token_ids = encode(row["prompt"])
        if not isinstance(token_ids, list) or not token_ids or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in token_ids):
            raise ValueError("Tokenizer must return a nonempty list of nonnegative token ids")
        tokens = len(token_ids)
        if tokens > config["budgets"]["max_input_tokens"]:
            excluded.append({"record_id": row["record_id"], "group_id": row["group_id"],
                             "input_tokens": tokens, "reason": "input_budget_exceeded"})
            continue
        split = _split(row["group_id"], config["seed"], config["split_ratios"])
        splits[split].append(row | {"split": split, "input_tokens": tokens,
                                   "token_ids_sha256": _digest(_canonical(token_ids)),
                                   "length_bucket": length_bucket(tokens, config["length_bucket_edges"]),
                                   "max_tokens": config["budgets"]["max_output_tokens"]})
    if any(len(values) < config["minimum_per_split"] for values in splits.values()):
        raise ValueError("Too few retained records in a split; use more independent groups or revise budgets before experiments")
    fixture = tokenizer["backend"] == "fixture_lexical" or any(item["fixture"] for item in sources)
    manifest = {"schema_version": DATASET_VERSION, "format": "specpilot.dataset", "name": config["name"],
                "seed": config["seed"], "config_sha256": _digest(_canonical(config)), "sources": sources,
                "models": config["models"], "tokenizer": tokenizer, "budgets": config["budgets"],
                "split_ratios": config["split_ratios"], "grouping": config["grouping"], "grouping_summary": groups,
                "length_bucket_edges": config["length_bucket_edges"], "contains_fixture_data": fixture,
                "formal_ready": not fixture, "performance_claims_allowed": False,
                "eligibility_scope": "reproducible_prompt_inputs_only_not_GPU_or_accuracy_evidence",
                "split_assignment": "sha256(seed:connected_component_id)",
                "minimum_per_split": config["minimum_per_split"], "excluded_count": len(excluded),
                "counts": {split: len(values) for split, values in splits.items()},
                "length_buckets": {split: dict(sorted(Counter(row["length_bucket"] for row in values).items()))
                                   for split, values in splits.items()}, "files": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-prepare-", dir=output.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        for split, values in splits.items():
            blob = b"".join(_canonical(row) + b"\n" for row in values)
            (staging / f"{split}.jsonl").write_bytes(blob)
            manifest["files"][f"{split}.jsonl"] = {"sha256": _digest(blob), "bytes": len(blob), "records": len(values)}
        excluded_blob = b"".join(_canonical(row) + b"\n" for row in excluded)
        (staging / "excluded.jsonl").write_bytes(excluded_blob)
        manifest["files"]["excluded.jsonl"] = {"sha256": _digest(excluded_blob), "bytes": len(excluded_blob), "records": len(excluded)}
        write_json(staging / "manifest.json", manifest)
        check_dataset(staging, allow_fixture=allow_fixture)
        if output.exists() or output.is_symlink():
            raise ValueError("Dataset output must not exist")
        staging.rename(output)
    return manifest


def check_dataset(path: str | Path, *, allow_fixture: bool = False) -> dict:
    """Verify a portable prepared bundle, including content/group separation.

    Hashes protect accidental alteration; this is not cryptographic source or
    hardware attestation. Recompute lexical grouping across retained prompts.
    """
    root = Path(path).resolve()
    if root.is_file():
        root = root.parent
    manifest = read_json(root / "manifest.json")
    if not isinstance(manifest, dict) or manifest.get("schema_version") != DATASET_VERSION or manifest.get("format") != "specpilot.dataset":
        raise ValueError("Invalid prepared dataset manifest")
    fixture = manifest.get("contains_fixture_data")
    if not isinstance(fixture, bool) or manifest.get("formal_ready") is not (not fixture):
        raise ValueError("Dataset eligibility flags disagree")
    if fixture and not allow_fixture:
        raise ValueError("Fixture dataset requires --allow-fixture")
    if manifest.get("performance_claims_allowed") is not False:
        raise ValueError("Prepared prompts cannot prove performance")
    _sha(manifest.get("config_sha256"), "config_sha256")
    if isinstance(manifest.get("seed"), bool) or not isinstance(manifest.get("seed"), int):
        raise ValueError("Prepared seed must be an integer")
    _object(manifest.get("split_ratios"), set(SPLITS), "manifest.split_ratios")
    ratios = manifest["split_ratios"]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in ratios.values()) or not math.isclose(sum(ratios.values()), 1, abs_tol=1e-12):
        raise ValueError("Prepared split ratios are invalid")
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("Prepared source provenance is missing")
    source_names = set()
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("Prepared source provenance must contain objects")
        name = _text(source.get("id"), "source.id")
        if name in source_names:
            raise ValueError("Duplicate prepared source id")
        source_names.add(name)
        _revision(source.get("revision"), "source.revision")
        _sha(source.get("sha256"), "source.sha256")
        _text(source.get("license"), "source.license")
        _text(source.get("url"), "source.url")
        if not isinstance(source.get("fixture"), bool) or (not fixture and source["fixture"]):
            raise ValueError("Prepared source fixture status conflicts with eligibility")
    _object(manifest.get("models"), {"target", "draft"}, "manifest.models")
    for model in manifest["models"].values():
        _object(model, {"id", "revision"}, "manifest.model")
        _text(model["id"], "model.id")
        _revision(model["revision"], "model.revision")
    tok = manifest.get("tokenizer", {})
    if tok.get("model_id") != manifest["models"]["target"]["id"] or tok.get("revision") != manifest["models"]["target"]["revision"]:
        raise ValueError("Prepared tokenizer identity differs from target")
    if tok.get("mode") != "raw_completions" or tok.get("add_special_tokens") is not True:
        raise ValueError("Prepared tokenization protocol is unsupported")
    if not fixture and (tok.get("backend") != "transformers" or not {"tokenizer.json", "tokenizer_config.json"}.issubset(tok.get("files", {}))):
        raise ValueError("Formal dataset lacks target tokenizer evidence")
    if not fixture:
        for version in ("transformers_version", "tokenizers_version"):
            if not isinstance(tok.get(version), str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,2}", tok[version]):
                raise ValueError("Formal tokenizer dependency versions are not frozen")
        for name, entry in tok["files"].items():
            if Path(name).name != name or not isinstance(entry, dict):
                raise ValueError("Invalid formal tokenizer file identity")
            _sha(entry.get("sha256"), "tokenizer asset SHA256")
            if not isinstance(entry.get("git_blob_sha1"), str) or not _HEX40.fullmatch(entry["git_blob_sha1"]):
                raise ValueError("Invalid formal tokenizer git blob hash")
            _positive(entry.get("bytes"), "tokenizer asset bytes")
    if set(manifest.get("files", {})) != {"train.jsonl", "val.jsonl", "test.jsonl", "excluded.jsonl"}:
        raise ValueError("Dataset files must contain exactly train, val, test and exclusions")
    all_rows, splits = [], {}
    budgets = manifest.get("budgets", {})
    _object(budgets, {"context_length", "max_input_tokens", "max_output_tokens"}, "manifest.budgets")
    for name, value in budgets.items():
        _positive(value, name)
    if budgets["max_input_tokens"] + budgets["max_output_tokens"] > budgets["context_length"]:
        raise ValueError("Prepared token budgets exceed context")
    edges = manifest.get("length_bucket_edges")
    if not isinstance(edges, list) or not edges:
        raise ValueError("Prepared length bucket edges missing")
    for edge in edges:
        _positive(edge, "bucket edge")
    if edges != sorted(set(edges)) or edges[-1] != budgets["max_input_tokens"]:
        raise ValueError("Prepared bucket edges disagree with input budget")
    for name, entry in manifest["files"].items():
        file = root / name
        if file.is_symlink():
            raise ValueError("Dataset files cannot be symlinks")
        blob = file.read_bytes()
        if _digest(blob) != entry.get("sha256") or len(blob) != entry.get("bytes"):
            raise ValueError(f"Dataset hash/size mismatch: {name}")
        rows = [json.loads(line, parse_constant=reject_constant) for line in blob.decode("utf-8").split("\n") if line.strip()]
        if len(rows) != entry.get("records"):
            raise ValueError("Dataset record count mismatch")
        if name == "excluded.jsonl":
            if len(rows) != manifest.get("excluded_count"):
                raise ValueError("Exclusion count mismatch")
            continue
        split = name[:-6]
        if len(rows) != manifest.get("counts", {}).get(split) or len(rows) < _positive(manifest.get("minimum_per_split"), "minimum_per_split"):
            raise ValueError("Prepared split count mismatch or insufficient records")
        for row in rows:
            if not isinstance(row, dict) or row.get("split") != split:
                raise ValueError("Prepared row split mismatch")
            text = _text(row.get("prompt"), "prompt")
            if row.get("prompt_id") != prompt_id(text) or row.get("normalized_prompt_sha256") != prompt_id(normalized_prompt(text)):
                raise ValueError("Prepared prompt identity mismatch")
            _sha(row.get("group_id"), "group_id")
            _sha(row.get("token_ids_sha256"), "token_ids_sha256")
            _text(row.get("record_id"), "record_id")
            if row.get("source") not in source_names or row["record_id"] != row["source"] + ":" + _text(row.get("original_id"), "original_id"):
                raise ValueError("Prepared row source identity mismatch")
            tokens = _positive(row.get("input_tokens"), "input_tokens")
            if tokens > budgets["max_input_tokens"] or row.get("max_tokens") != budgets["max_output_tokens"]:
                raise ValueError("Prepared row exceeds token budgets")
            if row.get("length_bucket") != length_bucket(tokens, manifest["length_bucket_edges"]):
                raise ValueError("Prepared row length bucket mismatch")
        if dict(sorted(Counter(row["length_bucket"] for row in rows).items())) != manifest.get("length_buckets", {}).get(split):
            raise ValueError("Prepared bucket counts mismatch")
        splits[split] = rows
        all_rows.extend(rows)
    owners = {}
    for row in all_rows:
        key = row["group_id"]
        if key in owners and owners[key] != row["split"]:
            raise ValueError("Declared group crosses splits")
        owners[key] = row["split"]
        if row["split"] != _split(key, manifest["seed"], manifest["split_ratios"]):
            raise ValueError("Split differs from frozen deterministic assignment")
    regrouped, _ = group_prompts(all_rows, threshold=manifest["grouping"]["near_duplicate_jaccard"],
                                 shingle_size=manifest["grouping"]["shingle_size"])
    actual_owners = {}
    for row in regrouped:
        key = row["group_id"]
        if key in actual_owners and actual_owners[key] != row["split"]:
            raise ValueError("Lexical/family leakage across splits")
        actual_owners[key] = row["split"]
    return {"manifest": manifest, "manifest_sha256": _digest((root / "manifest.json").read_bytes()),
            "splits": splits, "root": root}


def fetch_dataset_sources(config_path: str | Path, output_dir: str | Path, *, timeout_s: float = 60) -> dict:
    """Fetch public pinned source bytes; never fetch gated tokenizers or weights.

    Only HTTPS without credentials is accepted. The copied config points to
    these exact local files; tokenizer paths remain anchored to original config.
    All source bytes and the reusable recipe are checked in a sibling staging
    directory. A failed download or check leaves no published source bundle.
    """
    config, base = _load_config(config_path, allow_fixture=False)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or not 0 < timeout_s <= 300:
        raise ValueError("timeout_s must be in (0,300]")
    output = Path(output_dir).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("Source output must not exist")
    # Validate every configured URL before starting any network request. A bad
    # later source must not partially download an otherwise valid earlier one.
    for source in config["sources"]:
        parsed = urllib.parse.urlsplit(source["url"])
        if parsed.scheme != "https" or not parsed.netloc or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Source URL must be credential-free pinned HTTPS")
        if source["revision"] not in parsed.path:
            raise ValueError("Source URL must include the pinned immutable revision")
    config["tokenizer"]["path"] = str((base / config["tokenizer"]["path"]).resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-fetch-", dir=output.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        downloaded = []
        for i, source in enumerate(config["sources"]):
            request = urllib.request.Request(source["url"], headers={"User-Agent": "SpecPilot-dataset/1"})
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                final = urllib.parse.urlsplit(response.geturl())
                if final.scheme != "https":
                    raise ValueError("Refusing non-HTTPS source redirect")
                blob = response.read(MAX_SOURCE_BYTES + 1)
            if len(blob) > MAX_SOURCE_BYTES or _digest(blob) != source["sha256"]:
                raise ValueError(f"Downloaded source hash/size mismatch: {source['id']}")
            name = f"source-{i:02d}.jsonl"
            (staging / name).write_bytes(blob)
            source["path"] = name
            downloaded.append({"source": source["id"], "file": name, "sha256": _digest(blob), "bytes": len(blob)})
        write_json(staging / "prepare.json", config)
        # Reopen the exact recipe and bytes being published, including JSONL
        # prompt validity. This never loads a tokenizer or requires model assets.
        checked_config, checked_base = _load_config(staging / "prepare.json", allow_fixture=False)
        _read_sources(checked_config, checked_base)
        result = {"schema_version": 1, "status": "sources_verified", "config_path": str(output / "prepare.json"),
                  "files": downloaded, "formal_dataset_prepared": False,
                  "next_step": "Supply authorized pinned local target tokenizer, then dataset prepare"}
        write_json(staging / "fetch.json", result)
        if read_json(staging / "fetch.json") != result:
            raise ValueError("Source fetch report failed its publication check")
        if output.exists() or output.is_symlink():
            raise ValueError("Source output must not exist")
        staging.rename(output)
    return result
