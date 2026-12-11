"""Bounded, offline application dataset adapters and leakage-aware grouping.

Only input fields enter requests or grouping. Evaluation labels remain private
data and are never executed here. A matching declared digest establishes byte
consistency; an ``upstream`` declaration is not an authenticity attestation.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit

from .application import _read_regular, _unchanged_file
from .rounds import strict_json_loads


MAX_SOURCES = 8
MAX_SOURCE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_SOURCE_BYTES = 128 * 1024 * 1024
MAX_SOURCE_RECORDS = 20_000
MAX_CONTEXT_DOCUMENTS = 128
MAX_GROUP_KEYS = 1 + 2 * MAX_CONTEXT_DOCUMENTS
_ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_REVISION = re.compile(r"[0-9a-f]{40}\Z")
_SOURCE_FIELDS = {"id", "adapter", "path", "sha256", "source_url", "revision",
                  "license", "sha256_origin"}
_HUMAN_CORE = {"task_id", "prompt", "canonical_solution", "entry_point"}
_HUMAN_NATIVE = {"contract", "base_input", "plus_input", "atol"}
_HUMAN_ALLOWED = _HUMAN_CORE | _HUMAN_NATIVE | {"test"}
_HOTPOT_REQUIRED = {"_id", "question", "context", "answer", "supporting_facts"}
_HOTPOT_ALLOWED = _HOTPOT_REQUIRED | {"type", "level"}


def _text(value, label, *, nonempty=True, maximum=None):
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise ValueError("invalid_" + label)
    try:
        length = len(value.encode("utf-8"))
    except UnicodeError:
        raise ValueError("invalid_" + label + "_unicode") from None
    if maximum is not None and length > maximum:
        raise ValueError("invalid_" + label + "_size")
    return value


def _identifier(value, label, *, maximum=321):
    value = _text(value, label, maximum=maximum)
    if any(character.isspace() or ord(character) < 32 or ord(character) == 127
           for character in value):
        raise ValueError("invalid_" + label)
    return value


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def validate_source_specs(sources, *, allow_fixture=False):
    """Validate declarations without reading files, executing code or networking.

    The exact source URL, license, revision and digest provenance are retained.
    Local file paths belong only to the private recipe, never source receipts.
    ``allow_fixture`` is an explicit test-only opt-in, not inferred from a URL.
    """
    if type(allow_fixture) is not bool:
        raise ValueError("invalid_allow_fixture")
    if not isinstance(sources, list) or not 1 <= len(sources) <= MAX_SOURCES:
        raise ValueError("invalid_source_count")
    result, identifiers = [], set()
    for source in sources:
        if not isinstance(source, dict) or set(source) != _SOURCE_FIELDS:
            raise ValueError("invalid_source_fields")
        identifier = source["id"]
        if not isinstance(identifier, str) or _ALIAS.fullmatch(identifier) is None:
            raise ValueError("invalid_source_id")
        if identifier in identifiers:
            raise ValueError("duplicate_source_id")
        identifiers.add(identifier)
        if source["adapter"] not in ("humanevalplus", "hotpotqa"):
            raise ValueError("invalid_source_adapter")
        path = _text(source["path"], "source_path", maximum=4096)
        if "\x00" in path:
            raise ValueError("invalid_source_path")
        if (not isinstance(source["sha256"], str)
                or _SHA256.fullmatch(source["sha256"]) is None):
            raise ValueError("invalid_source_sha256")
        revision = source["revision"]
        if revision is not None and (not isinstance(revision, str)
                                     or _REVISION.fullmatch(revision) is None):
            raise ValueError("invalid_source_revision")
        origin = source["sha256_origin"]
        if origin not in ("upstream", "local", "fixture"):
            raise ValueError("invalid_source_sha256_origin")
        if origin == "fixture" and not allow_fixture:
            raise ValueError("fixture_source_requires_explicit_opt_in")
        license_name = _text(source["license"], "source_license", maximum=256)
        if any(ord(character) < 32 or ord(character) == 127 for character in license_name):
            raise ValueError("invalid_source_license")
        url = _text(source["source_url"], "source_url", maximum=4096)
        if any(character.isspace() or ord(character) < 32 or ord(character) == 127
               for character in url):
            raise ValueError("invalid_source_url")
        try:
            parts = urlsplit(url)
            valid = (parts.scheme == "https" and bool(parts.hostname)
                     and parts.username is None and parts.password is None
                     and not parts.fragment and parts.port != 0)
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("invalid_source_url")
        result.append(deepcopy(source))
    return result


def _validate_json_values(value):
    # json.loads rejects explicit NaN/Infinity through strict_json_loads, but
    # an overflowing exponent such as 1e999 also needs a finite-number check.
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > 64:
            raise ValueError("source_json_depth_limit")
        if isinstance(item, str):
            _text(item, "source_text", nonempty=False)
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("nonfinite_source_number")
        elif isinstance(item, dict):
            for key, entry in item.items():
                _text(key, "source_key", nonempty=False)
                stack.append((entry, depth + 1))
        elif isinstance(item, list):
            stack.extend((entry, depth + 1) for entry in item)


def _loads(text):
    try:
        value = strict_json_loads(text)
        _validate_json_values(value)
        return value
    except (ValueError, UnicodeError, RecursionError):
        # Never echo a private key, label, prompt or JSON parser excerpt.
        raise ValueError("invalid_application_source_json") from None


def _normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _key(kind, text):
    return hashlib.sha256(_json_bytes([kind, _normalized(text)])).hexdigest()


def _record(source, original_id, workload, inputs, labels, keys, metadata=None):
    return {"record_id": source["id"] + ":" + original_id,
            "source_id": source["id"], "adapter": source["adapter"],
            "original_id": original_id, "workload": workload,
            "input": inputs, "labels": labels,
            "group_keys": sorted(set(keys)), "metadata": metadata or {}}


def _human_record(value, source):
    # The published HF test.jsonl has exactly the five core/test columns.
    # Native EvalPlus releases instead carry all four differential-test fields;
    # a partial native record must not be mistaken for a complete label set.
    if not isinstance(value, dict) or not _HUMAN_CORE <= set(value) <= _HUMAN_ALLOWED:
        raise ValueError("invalid_humanevalplus_fields")
    native = set(value) & _HUMAN_NATIVE
    if native and native != _HUMAN_NATIVE:
        raise ValueError("incomplete_humanevalplus_native_labels")
    if not native and "test" not in value:
        raise ValueError("missing_humanevalplus_test_labels")
    original_id = _identifier(value["task_id"], "humanevalplus_task_id", maximum=256)
    prompt = _text(value["prompt"], "humanevalplus_prompt")
    _text(value["canonical_solution"], "humanevalplus_canonical_solution")
    _identifier(value["entry_point"], "humanevalplus_entry_point", maximum=256)
    if "test" in value:
        _text(value["test"], "humanevalplus_test")
    if native:
        _text(value["contract"], "humanevalplus_contract", nonempty=False)
        if not isinstance(value["base_input"], list) or not isinstance(value["plus_input"], list):
            raise ValueError("invalid_humanevalplus_test_inputs")
        if (type(value["atol"]) not in (int, float) or value["atol"] < 0):
            raise ValueError("invalid_humanevalplus_atol")
    labels = {name: deepcopy(value[name]) for name in sorted(set(value) - {"task_id", "prompt"})}
    return _record(source, original_id, "coding", {"prompt": prompt}, labels,
                   [_key("input_text_v1", prompt)])


def _hotpot_record(value, source):
    if not isinstance(value, dict) or not _HOTPOT_REQUIRED <= set(value) <= _HOTPOT_ALLOWED:
        raise ValueError("invalid_hotpotqa_fields")
    original_id = _identifier(value["_id"], "hotpotqa_id", maximum=256)
    question = _text(value["question"], "hotpotqa_question")
    _text(value["answer"], "hotpotqa_answer")
    context = value["context"]
    if not isinstance(context, list) or not 1 <= len(context) <= MAX_CONTEXT_DOCUMENTS:
        raise ValueError("invalid_hotpotqa_context")
    keys, titles = [_key("input_text_v1", question)], {}
    for paragraph in context:
        if not isinstance(paragraph, list) or len(paragraph) != 2:
            raise ValueError("invalid_hotpotqa_paragraph")
        title, sentences = paragraph
        _text(title, "hotpotqa_title")
        if title in titles:
            raise ValueError("duplicate_hotpotqa_title")
        if not isinstance(sentences, list):
            raise ValueError("invalid_hotpotqa_sentences")
        for sentence in sentences:
            _text(sentence, "hotpotqa_sentence", nonempty=False)
        titles[title] = len(sentences)
        # Both keys are conservative: a reused title with revised text and a
        # reused body under another title must not cross the split boundary.
        keys.append(_key("document_title_v1", title))
        body = " ".join(sentences)
        keys.append(_key("document_body_v1", body))
    facts = value["supporting_facts"]
    if not isinstance(facts, list):
        raise ValueError("invalid_hotpotqa_supporting_facts")
    for fact in facts:
        if not isinstance(fact, list) or len(fact) != 2:
            raise ValueError("invalid_hotpotqa_supporting_fact")
        title, sentence_id = fact
        if (not isinstance(title, str) or title not in titles
                or type(sentence_id) is not int or not 0 <= sentence_id < titles[title]):
            raise ValueError("invalid_hotpotqa_supporting_reference")
    metadata = {}
    if "type" in value:
        if value["type"] not in ("comparison", "bridge"):
            raise ValueError("invalid_hotpotqa_type")
        metadata["type"] = value["type"]
    if "level" in value:
        if value["level"] not in ("easy", "medium", "hard"):
            raise ValueError("invalid_hotpotqa_level")
        metadata["level"] = value["level"]
    return _record(source, original_id, "rag",
                   {"question": question, "context": deepcopy(context)},
                   {"answer": value["answer"], "supporting_facts": deepcopy(facts)},
                   keys, metadata)


def read_application_sources(sources, base: Path, *, allow_fixture=False):
    """Verify and adapt complete local files before any request selection.

    HumanEval+ input is UTF-8 JSONL; only literal LF is a record boundary.
    HotpotQA input is its published top-level JSON array. Blank JSONL rows are
    rejected, with one trailing LF permitted. No source body is truncated.
    """
    sources = validate_source_specs(sources, allow_fixture=allow_fixture)
    root, records, receipts, total = Path(base), [], [], 0
    for source in sources:
        path = Path(source["path"])
        if not path.is_absolute():
            path = root / path
        maximum = min(MAX_SOURCE_BYTES, MAX_TOTAL_SOURCE_BYTES - total)
        if maximum <= 0:
            raise ValueError("source_total_bytes_limit")
        raw, observed, signature = _read_regular(path, maximum)
        if observed["sha256"] != source["sha256"]:
            raise ValueError("source_sha256_mismatch")
        total += observed["bytes"]
        try:
            decoded = raw.decode("utf-8")
        except UnicodeError:
            raise ValueError("invalid_application_source_utf8") from None
        if source["adapter"] == "humanevalplus":
            lines = decoded.split("\n")
            if lines and lines[-1] == "":
                lines.pop()
            if not lines or any(not line.strip() for line in lines):
                raise ValueError("invalid_humanevalplus_jsonl_record")
            if len(records) + len(lines) > MAX_SOURCE_RECORDS:
                raise ValueError("source_record_count_limit")
            rows = [_human_record(_loads(line), source) for line in lines]
        else:
            values = _loads(decoded)
            if not isinstance(values, list) or not values:
                raise ValueError("invalid_hotpotqa_array")
            if len(records) + len(values) > MAX_SOURCE_RECORDS:
                raise ValueError("source_record_count_limit")
            rows = [_hotpot_record(value, source) for value in values]
        seen = set()
        for row in rows:
            if row["original_id"] in seen:
                raise ValueError("duplicate_source_record_id")
            seen.add(row["original_id"])
        _unchanged_file(path, signature)
        records.extend(rows)
        receipts.append({"source_id": source["id"], "adapter": source["adapter"],
                         "sha256": observed["sha256"], "sha256_origin": source["sha256_origin"],
                         "bytes": observed["bytes"], "record_count": len(rows),
                         "source_url": source["source_url"], "revision": source["revision"],
                         "license": source["license"]})
    return sorted(records, key=lambda item: item["record_id"]), sorted(receipts, key=lambda item: item["source_id"])


def assign_source_groups(records, *, seed: int, tune_percent: int):
    """Split complete connected components using input-derived keys only.

    NFKC/case/whitespace normalization is conservative lexical grouping, not
    semantic deduplication. Every Hotpot paragraph participates, irrespective
    of its supporting-fact label. Shared documents can create a very large
    component; its membership is never weakened to improve split proportions.
    Record IDs and keys bind group identity; labels and iteration order do not.
    """
    if type(seed) is not int or not 0 <= seed < 2 ** 63:
        raise ValueError("invalid_source_group_seed")
    if type(tune_percent) is not int or not 0 <= tune_percent <= 100:
        raise ValueError("invalid_source_tune_percent")
    if not isinstance(records, list) or len(records) > MAX_SOURCE_RECORDS:
        raise ValueError("invalid_source_group_records")
    rows, identifiers = [], set()
    for record in records:
        if not isinstance(record, dict) or not {"record_id", "group_keys"} <= set(record):
            raise ValueError("invalid_source_group_record")
        identifier = _identifier(record["record_id"], "source_record_id")
        if identifier in identifiers:
            raise ValueError("duplicate_source_group_record_id")
        identifiers.add(identifier)
        keys = record["group_keys"]
        if (not isinstance(keys, list) or not 1 <= len(keys) <= MAX_GROUP_KEYS
                or any(not isinstance(key, str) or _SHA256.fullmatch(key) is None for key in keys)
                or keys != sorted(set(keys))):
            raise ValueError("invalid_source_group_keys")
        rows.append(deepcopy(record))
    rows.sort(key=lambda row: row["record_id"])
    parents, ranks = list(range(len(rows))), [0] * len(rows)

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left, right):
        left, right = find(left), find(right)
        if left == right:
            return
        if ranks[left] < ranks[right]:
            left, right = right, left
        parents[right] = left
        if ranks[left] == ranks[right]:
            ranks[left] += 1

    owner = {}
    for index, row in enumerate(rows):
        for key in row["group_keys"]:
            previous = owner.setdefault(key, index)
            union(index, previous)
    components = {}
    for index in range(len(rows)):
        components.setdefault(find(index), []).append(index)
    summary = {"records": len(rows), "groups": len(components), "largest_group_records": 0,
               "tune_records": 0, "evaluation_records": 0, "tune_groups": 0, "evaluation_groups": 0,
               "rule": "input_connected_components_sha256_v1",
               "split_rule": "sha256_seed_group_integer_threshold_v1"}
    for members in components.values():
        identity = {"record_ids": sorted(rows[index]["record_id"] for index in members),
                    "group_keys": sorted({key for index in members for key in rows[index]["group_keys"]})}
        group_id = hashlib.sha256(_json_bytes(identity)).hexdigest()
        draw = int(hashlib.sha256(f"{seed}:{group_id}".encode("ascii")).hexdigest(), 16)
        split = "tune" if draw * 100 < tune_percent * 2 ** 256 else "evaluation"
        for index in members:
            rows[index]["group_id"] = group_id
            rows[index]["split"] = split
        summary[split + "_records"] += len(members)
        summary[split + "_groups"] += 1
        summary["largest_group_records"] = max(summary["largest_group_records"], len(members))
    return rows, summary
