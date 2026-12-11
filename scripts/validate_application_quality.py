#!/usr/bin/env python3
"""Exercise private response capture and quality scoring over real loopback HTTP.

The server supplies deliberately constructed responses, including failures. No
model is executed. Private requests, labels and captures live only in a temporary
directory; the public artifact is a closed numeric report and its integrity seal.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import stat
import string
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SUMMARY = "application_quality_validation.json"
SEAL = "upload_manifest.json"
MAX_PUBLIC_BYTES = 128 * 1024
SOURCE_FILES = (
    "specpilot/application_outputs.py", "specpilot/application_quality.py",
    "specpilot/application_dataset.py", "specpilot/application_sources.py",
    "specpilot/application.py", "specpilot/application_client.py",
    "specpilot/application_workload.py", "specpilot/phase1_http.py", "specpilot/observability.py",
    "scripts/validate_application_quality.py", ".github/workflows/application-quality.yml",
    "pyproject.toml",
)
CASES = ("exact", "partial_answer", "wrong_citation", "unknown_citation",
         "malformed_json", "finish_length", "missing_done", "http_error",
         "byte_limit", "timeout", "coding")
OUTCOMES = {"completed": 7, "incomplete_stream": 1, "http_error": 1,
            "internal_error": 1, "timeout": 1}
QUALITY_STATUSES = {"scored": 3, "transport_failed": 3, "truncated": 1,
                    "capture_incomplete": 0, "output_limit": 1,
                    "empty_output": 0, "invalid_prediction": 2}
METRICS = ("em", "f1", "prec", "recall", "sp_em", "sp_f1", "sp_prec", "sp_recall",
           "joint_em", "joint_f1", "joint_prec", "joint_recall")
EXPECTED_SUMS = {"em": 2.0, "f1": 8 / 3, "prec": 3.0, "recall": 2.5,
                 "sp_em": 1.0, "sp_f1": 5 / 3, "sp_prec": 2.0, "sp_recall": 1.5,
                 "joint_em": 1.0, "joint_f1": 1.4, "joint_prec": 2.0, "joint_recall": 1.25}
EXPECTED_BYTES = {"retained_bytes": 541, "observed_bytes": 1309}
FLAGS = ("exact_request_payloads_verified", "labels_not_sent", "private_permissions_verified",
         "capture_replay_verified", "independent_denominators_verified",
         "independent_quality_verified", "coding_execution_not_performed",
         "server_shutdown_verified")
ERROR_CODES = frozenset({
    "source_unavailable", "source_mismatch", "public_file_set", "public_file_bound",
    "public_schema", "public_seal", "public_scope", "public_counts", "public_metrics",
    "public_errors", "public_source_schema", "public_failed_evidence", "public_pass_evidence",
    "private_content_in_public", "fixture_selection", "fixture_label_projection",
    "fixture_request_projection", "server_request", "server_request_coverage",
    "server_payload", "server_labels", "server_cleanup", "capture_shape",
    "capture_request_coverage", "capture_response_text", "capture_byte_accounting",
    "capture_terminal", "capture_permissions", "capture_replay", "quality_shape",
    "quality_denominator", "quality_record", "quality_metric", "quality_scope",
    "unexpected_ValueError", "unexpected_TypeError", "unexpected_RuntimeError",
    "unexpected_OSError", "unexpected_ImportError", "unexpected_KeyError",
    "unexpected_IndexError", "unexpected_MemoryError", "unexpected_Exception",
    "unexpected_AcceptanceFailure",
})
MODEL = "private-dev16-model-canary"
TENANT = "private-dev16-tenant-canary"
TOKEN = "private_dev16_credential_canary_123456789"
QUESTION = "PRIVATE_DEV16_INPUT_CANARY"
TITLE = "PRIVATE_DEV16_DOCUMENT_CANARY"
GOLD = "amber stone"
CODE_PROMPT = "def private_dev16_function():\n    '''PRIVATE_DEV16_CODING_INPUT_CANARY'''\n"
CODE_OUTPUT = "def private_dev16_function():\n    return 'PRIVATE_DEV16_CODE_OUTPUT_CANARY'\n"
LABEL_CANARY = "PRIVATE_DEV16_LABEL_CANARY"
PER_RESPONSE_BYTES = 256


class AcceptanceFailure(Exception):
    """Only fixed categories may enter public artifacts or stderr."""


def _require(condition, code):
    if not condition:
        raise AcceptanceFailure(code)


def _metric_matches(value, expected):
    return (type(value) in (int, float) and math.isfinite(value)
            and math.isclose(value, expected, rel_tol=0, abs_tol=1e-12))


def _count_matches(value, expected):
    return type(value) is int and value == expected


def _count_map_matches(value, expected):
    return (isinstance(value, dict) and set(value) == set(expected)
            and all(_count_matches(number, expected[key]) for key, number in value.items()))


def failure_code(error):
    if isinstance(error, AcceptanceFailure):
        return str(error) if str(error) in ERROR_CODES else "unexpected_AcceptanceFailure"
    for kind in (ValueError, TypeError, RuntimeError, OSError, ImportError, KeyError, IndexError, MemoryError):
        if isinstance(error, kind):
            return "unexpected_" + kind.__name__
    return "unexpected_Exception"


def _bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def _private_json(path, value):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(_bytes(value))


def _read(path, maximum=MAX_PUBLIC_BYTES):
    target = Path(path)
    for component in (target, *target.parents):
        _require(not component.is_symlink(), "public_file_bound")
    before = target.stat()
    def signature(value):
        return (value.st_dev, value.st_ino, value.st_mode, value.st_size,
                value.st_mtime_ns, value.st_ctime_ns)
    _require(stat.S_ISREG(before.st_mode) and 0 < before.st_size <= maximum, "public_file_bound")
    descriptor = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        opened = os.fstat(stream.fileno())
        _require(signature(opened) == signature(before), "public_file_bound")
        data = stream.read(maximum + 1)
        after = os.fstat(stream.fileno())
    _require(len(data) == before.st_size and signature(after) == signature(opened)
             and signature(target.stat()) == signature(before),
             "public_file_bound")
    return data


def current_source_hashes():
    try:
        return {name: hashlib.sha256(_read(ROOT / name, 2 * 1024 * 1024)).hexdigest()
                for name in SOURCE_FILES}
    except (OSError, AcceptanceFailure):
        raise AcceptanceFailure("source_unavailable") from None


def _json_strict(raw):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("duplicate")
            result[key] = value
        return result
    def constant(value):
        raise ValueError("nonfinite")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _normalize(answer):
    # Independent implementation of the declared English answer normalization.
    text = "".join(character for character in answer.lower() if character not in string.punctuation)
    return " ".join(re.sub(r"\b(?:an|the|a)\b", " ", text).split())


def _f1(left, right):
    shared = sum((Counter(left) & Counter(right)).values())
    if not shared:
        return 0.0, 0.0, 0.0
    precision, recall = shared / len(left), shared / len(right)
    return 2 * precision * recall / (precision + recall), precision, recall


def reference_metrics(text, labels, documents):
    """Score directly from fixture labels/text; do not call production helpers."""
    prediction = _json_strict(text)
    if (not isinstance(prediction, dict) or set(prediction) != {"answer", "citations"}
            or not isinstance(prediction["answer"], str) or not prediction["answer"].strip()
            or not isinstance(prediction["citations"], list)):
        raise ValueError("prediction")
    by_id = {document["id"]: document for document in documents}
    proposed = set()
    for citation in prediction["citations"]:
        if (not isinstance(citation, list) or len(citation) != 2 or citation[0] not in by_id
                or type(citation[1]) is not int
                or not 0 <= citation[1] < len(by_id[citation[0]]["sentences"])):
            raise ValueError("citation")
        fact = (by_id[citation[0]]["title"], citation[1])
        if fact in proposed:
            raise ValueError("citation")
        proposed.add(fact)
    answer, gold = _normalize(prediction["answer"]), _normalize(labels["answer"])
    exact = float(answer == gold)
    special = {"yes", "no", "noanswer"}
    f1, precision, recall = ((0.0, 0.0, 0.0) if answer != gold and (answer in special or gold in special)
                             else _f1(answer.split(), gold.split()))
    actual = {tuple(fact) for fact in labels["supporting_facts"]}
    correct = len(proposed & actual)
    sp_precision = correct / len(proposed) if proposed else 0.0
    sp_recall = correct / len(actual) if actual else 0.0
    sp_f1 = (2 * sp_precision * sp_recall / (sp_precision + sp_recall)
             if sp_precision + sp_recall else 0.0)
    joint_precision, joint_recall = precision * sp_precision, recall * sp_recall
    joint_f1 = (2 * joint_precision * joint_recall / (joint_precision + joint_recall)
                if joint_precision + joint_recall else 0.0)
    values = (exact, f1, precision, recall, float(proposed == actual), sp_f1, sp_precision,
              sp_recall, exact * float(proposed == actual), joint_f1, joint_precision, joint_recall)
    return dict(zip(METRICS, values))


def fixture_response(case):
    if case == "coding":
        return CODE_OUTPUT
    if case == "malformed_json":
        return '{"answer":"amber stone","answer":"duplicate","citations":[["d001",0]]}'
    if case == "byte_limit":
        return 'PRIVATE_DEV16_OUTPUT_PREFIX:' + "界" * 256
    citation = "d002" if case == "wrong_citation" else "d999" if case == "unknown_citation" else "d001"
    return json.dumps({"answer": "amber" if case == "partial_answer" else "The amber stone.",
                       "citations": [[citation, 0]]}, separators=(",", ":"))


def fixture_dataset(root):
    from specpilot.application_dataset import prepare_application_dataset
    rows = []
    for case in CASES[:-1]:
        rows.append({"_id": case, "question": QUESTION + " " + case,
                     "context": [[TITLE, ["A fictional artifact is an amber stone.",
                                          "The artifact is described only for software checks."]],
                                 ["PRIVATE_DEV16_DISTRACTOR_CANARY", ["An unrelated artifact is green."]]],
                     "answer": GOLD,
                     "supporting_facts": [[TITLE, 0], [TITLE, 1]] if case == "partial_answer" else [[TITLE, 0]],
                     "type": "bridge", "level": "easy"})
    human = {"task_id": "HumanEval/private-coding", "prompt": CODE_PROMPT,
             "entry_point": "private_dev16_function", "canonical_solution": LABEL_CANARY,
             "test": "raise RuntimeError('" + LABEL_CANARY + "')"}
    hotpot_path, human_path = root / "hotpot.json", root / "human.jsonl"
    _private_json(hotpot_path, rows)
    descriptor = os.open(human_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        stream.write(json.dumps(human) + "\n")
    def source(path, adapter, identifier):
        return {"id": identifier, "adapter": adapter, "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "sha256_origin": "fixture",
                "source_url": "https://example.invalid/specpilot/dev16-software-fixture",
                "revision": None, "license": "MIT"}
    recipe = {"schema_version": 1,
        "sources": [source(hotpot_path, "hotpotqa", "dev16-hotpot"),
                    source(human_path, "humanevalplus", "dev16-human")],
        "tokenizer": {"backend": "fixture_utf8", "model_id": "fixture/chat", "revision": "a" * 40},
        "model": MODEL, "max_concurrency": 16,
        "split": {"seed": 16, "tune_percent": 1},
        "selection": {"split": "evaluation", "max_requests": len(CASES)},
        "request": {"tenant": TENANT, "arrival_interval_s": 0, "max_tokens": 64, "deadline_s": 3,
                    "slo": {"ttft_s": 2, "gap_s": 2, "e2e_s": 3}},
        "budgets": {"context_tokens": 8192, "max_input_tokens": 8000, "max_request_bytes": 1048576}}
    config = root / "recipe.json"
    _private_json(config, recipe)
    dataset = root / "prepared"
    prepare_application_dataset(config, dataset, allow_fixture=True)
    plan = json.loads((dataset / "plan.json").read_bytes())
    labels = json.loads((dataset / "labels.json").read_bytes())["records"]
    _require(len(plan["requests"]) == len(CASES), "fixture_selection")
    _require({row["original_id"] for row in labels} == set(CASES[:-1]) | {human["task_id"]},
             "fixture_selection")
    raw = {row["_id"]: row for row in rows} | {human["task_id"]: human}
    for request, label in zip(plan["requests"], labels):
        record = raw[label["original_id"]]
        if label["adapter"] == "humanevalplus":
            _require(request["messages"][1]["content"] == record["prompt"]
                     and label["labels"] == {key: record[key] for key in ("entry_point", "canonical_solution", "test")},
                     "fixture_label_projection")
        else:
            content = json.loads(request["messages"][1]["content"])
            expected_documents = [{"id": f"d{index:03d}", "title": title, "sentences": sentences}
                                  for index, (title, sentences) in enumerate(record["context"], 1)]
            _require(content == {"question": record["question"], "documents": expected_documents},
                     "fixture_request_projection")
            _require(label["labels"] == {key: record[key] for key in ("answer", "supporting_facts")},
                     "fixture_label_projection")
    return dataset, plan, labels


def _request_case(row):
    if row["workload"] == "coding":
        return "coding"
    question = json.loads(row["messages"][1]["content"])["question"]
    _require(question.startswith(QUESTION + " "), "server_request")
    return question[len(QUESTION) + 1:]


class FixtureServer:
    """A real HTTP/SSE peer with no model and no mocked network transport."""
    def __init__(self, plan):
        self.expected = {}
        for row in plan["requests"]:
            self.expected[_request_case(row)] = {"model": plan["model"], "messages": row["messages"],
                "max_tokens": row["max_tokens"], "stream": True, "stream_options": {"include_usage": True},
                "temperature": 0, "n": 1}
        self.received, self.errors, self.tasks, self.writers = [], [], set(), set()

    async def start(self):
        self.server = await asyncio.start_server(self.handle, "127.0.0.1", 0, limit=65536)
        self.url = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"
        return self

    async def close(self):
        self.server.close()
        await self.server.wait_closed()
        for writer in list(self.writers):
            writer.close()
        for task in list(self.tasks):
            task.cancel()
        if self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)
        _require(not self.tasks and not self.writers, "server_cleanup")

    async def handle(self, reader, writer):
        task = asyncio.current_task()
        self.tasks.add(task)
        self.writers.add(writer)
        try:
            header = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5)
            lines = header.decode("ascii").split("\r\n")
            _require(lines[0] == "POST /v1/chat/completions HTTP/1.1", "server_request")
            headers = dict(line.split(":", 1) for line in lines[1:] if ":" in line)
            headers = {key.lower(): value.strip() for key, value in headers.items()}
            size = int(headers["content-length"])
            _require(0 < size <= 1048576, "server_request")
            raw = await reader.readexactly(size)
            payload = _json_strict(raw)
            case = "coding" if payload["messages"][1]["content"] == CODE_PROMPT else (
                json.loads(payload["messages"][1]["content"])["question"][len(QUESTION) + 1:])
            _require(case in self.expected and payload == self.expected[case], "server_payload")
            _require(LABEL_CANARY.encode() not in raw and TOKEN.encode() not in raw,
                     "server_labels")
            _require(headers.get("authorization") == "Bearer " + TOKEN
                     and all(TOKEN not in value for key, value in headers.items() if key != "authorization"),
                     "server_labels")
            self.received.append(case)
            if case == "http_error":
                data = b"PRIVATE_DEV16_HTTP_ERROR_CANARY"
                writer.write(("HTTP/1.1 503 Service Unavailable\r\nContent-Length: " + str(len(data))
                              + "\r\nConnection: close\r\n\r\n").encode() + data)
                await writer.drain()
                return
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            def frame(text=None, finish=None, usage=False):
                value = {"id": "private-dev16-response-id", "model": MODEL, "object": "chat.completion.chunk",
                         "choices": [] if usage else [{"index": 0, "delta": {} if text is None else {"content": text},
                                                        "finish_reason": finish}]}
                if usage:
                    completion = 64 if case == "finish_length" else 5
                    value["usage"] = {"prompt_tokens": 20, "completion_tokens": completion,
                                      "total_tokens": 20 + completion}
                return ("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode()
            response = fixture_response(case)
            boundary = len("PRIVATE_DEV16_OUTPUT_PREFIX:") if case == "byte_limit" else max(1, len(response) // 2)
            writer.write(frame(response[:boundary]))
            await writer.drain()
            writer.write(frame(response[boundary:]))
            await writer.drain()
            if case == "timeout":
                await reader.read()
                return
            writer.write(frame(finish="length" if case == "finish_length" else "stop") + frame(usage=True))
            if case != "missing_done":
                writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass  # Expected when bounded capture or deadline closes the client.
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.errors.append(failure_code(error))
        finally:
            try:
                writer.close()
                try:
                    await writer.wait_closed()
                except (ConnectionError, OSError):
                    pass
            finally:
                # close() may cancel a handler that has already reached this
                # awaited cleanup. Cancellation must propagate, while ownership
                # is released even if wait_closed never returns normally.
                self.tasks.discard(task)
                self.writers.discard(writer)


def audit_quality(plan, labels, responses, scored):
    """Reconcile every offered row and all twelve metrics independently."""
    _require(isinstance(scored, dict) and set(scored) == {"summary", "records"}, "quality_shape")
    _require(len(plan["requests"]) == len(labels) == len(responses) == len(scored["records"]) == len(CASES),
             "capture_request_coverage")
    status_counts, outcomes, sums = Counter(), Counter(), dict.fromkeys(METRICS, 0.0)
    total_retained = total_observed = 0
    for index, (request, label, response, record) in enumerate(zip(plan["requests"], labels, responses, scored["records"]), 1):
        request_id = f"r{index:06d}"
        _require(label["request_id"] == response["request_id"] == record["request_id"] == request_id,
                 "capture_request_coverage")
        case = "coding" if label["adapter"] == "humanevalplus" else label["original_id"]
        _require(case == _request_case(request), "capture_request_coverage")
        expected_outcome = {"http_error": "http_error", "timeout": "timeout", "missing_done": "incomplete_stream",
                            "byte_limit": "internal_error"}.get(case, "completed")
        _require(response["outcome"] == expected_outcome and response["attempted"] is True,
                 "capture_terminal")
        text = fixture_response(case)
        expected_text = "" if case == "http_error" else "PRIVATE_DEV16_OUTPUT_PREFIX:" if case == "byte_limit" else text
        _require(response["text"] == expected_text, "capture_response_text")
        expected_observed = 0 if case == "http_error" else len(text.encode())
        _require(response["observed_bytes"] == expected_observed
                 and response["retained_bytes"] == len(expected_text.encode())
                 and response["retained_bytes"] <= PER_RESPONSE_BYTES
                 and response["limit_exceeded"] is (case == "byte_limit"), "capture_byte_accounting")
        completed = expected_outcome == "completed"
        _require(response["capture_complete"] is completed and response["done_received"] is completed,
                 "capture_terminal")
        expected_finish = None if case in {"http_error", "timeout", "byte_limit"} else "length" if case == "finish_length" else "stop"
        expected_tokens = None if case in {"http_error", "timeout", "byte_limit"} else 64 if case == "finish_length" else 5
        _require(response["finish_reason"] == expected_finish
                 and response["completion_tokens"] == expected_tokens, "capture_terminal")
        total_retained += response["retained_bytes"]
        total_observed += response["observed_bytes"]
        outcomes[expected_outcome] += 1
        if case == "coding":
            _require(record["adapter"] == "humanevalplus" and record["metrics"] is None
                     and record["status"] == "not_evaluated",
                     "quality_record")
            continue
        status = {"byte_limit": "output_limit", "finish_length": "truncated",
                  "http_error": "transport_failed", "timeout": "transport_failed",
                  "missing_done": "transport_failed", "unknown_citation": "invalid_prediction",
                  "malformed_json": "invalid_prediction"}.get(case, "scored")
        expected_metrics = dict.fromkeys(METRICS, 0.0)
        if status == "scored":
            documents = json.loads(request["messages"][1]["content"])["documents"]
            expected_metrics = reference_metrics(text, label["labels"], documents)
        _require(record["adapter"] == "hotpotqa" and record["status"] == status
                 and isinstance(record["metrics"], dict) and set(record["metrics"]) == set(METRICS), "quality_record")
        for key in METRICS:
            _require(_metric_matches(record["metrics"][key], expected_metrics[key]), "quality_metric")
            sums[key] += expected_metrics[key]
        status_counts[status] += 1
    summary = scored["summary"]
    hotpot = summary["hotpotqa"]
    coding = summary["humanevalplus"]
    _require(_count_matches(summary["requests"], len(CASES)) and _count_matches(hotpot["offered"], 10)
             and _count_matches(hotpot["scored"], 3) and hotpot["denominator"] == "all_offered_hotpotqa_requests"
             and _count_map_matches(hotpot["status_counts"], QUALITY_STATUSES)
             and _count_matches(coding["offered"], 1) and _count_matches(coding["transport_completed"], 1),
             "quality_denominator")
    _require(coding["quality_evaluated"] is False and coding["pass_at_1"] is None
             and summary["code_execution_performed"] is False
             and summary["model_identity_verified"] is False
             and summary["performance_claims_allowed"] is False
             and summary["citation_entailment_verified"] is False
             and summary["official_hotpot_submission"] is False, "quality_scope")
    _require(isinstance(hotpot["metric_sums"], dict) and set(hotpot["metric_sums"]) == set(METRICS)
             and isinstance(hotpot["metrics"], dict) and set(hotpot["metrics"]) == set(METRICS), "quality_shape")
    for key in METRICS:
        _require(_metric_matches(sums[key], EXPECTED_SUMS[key])
                 and _metric_matches(hotpot["metric_sums"][key], sums[key])
                 and _metric_matches(hotpot["metrics"][key], sums[key] / 10),
                 "quality_metric")
    _require(dict(outcomes) == OUTCOMES and dict(status_counts) == {key: value for key, value in QUALITY_STATUSES.items() if value},
             "quality_denominator")
    return {"offered": len(CASES), "hotpot_offered": 10, "coding_offered": 1,
            "http_requests": len(CASES), "observed_responses": len(responses),
            "transport_outcome_counts": dict(outcomes), "quality_status_counts": dict(QUALITY_STATUSES),
            "quality_metric_sums": sums, "quality_metrics": {key: value / 10 for key, value in sums.items()},
            "retained_bytes": total_retained, "observed_bytes": total_observed,
            "response_byte_limit": PER_RESPONSE_BYTES, "budget_exceeded_requests": 1,
            "truncated_requests": 1}


async def run_campaign(private):
    from specpilot.application_outputs import (collect_application_outputs, load_application_outputs,
                                               replay_application_outputs)
    from specpilot.application_quality import score_application_quality
    dataset, plan, labels = fixture_dataset(private)
    server = await FixtureServer(plan).start()
    run = private / "capture"
    try:
        collected = await collect_application_outputs(dataset, base_url=server.url,
            credentials={TENANT: TOKEN}, output_dir=run,
            limits={"max_response_bytes": PER_RESPONSE_BYTES,
                    "max_total_response_bytes": len(CASES) * PER_RESPONSE_BYTES}, allow_fixture=True)
    finally:
        await server.close()
    _require(not server.errors and Counter(server.received) == Counter(CASES), "server_request_coverage")
    loaded = load_application_outputs(run, allow_fixture=True)
    replayed = replay_application_outputs(run, allow_fixture=True)
    _require(loaded["plan"] == plan and loaded["labels"] == labels
             and collected == replayed == loaded["summary"], "capture_replay")
    # The validated loader checks sealed bytes; independently parse these private
    # files too, so an accidental loader projection cannot replace the oracle.
    raw_plan = json.loads((run / "dataset/plan.json").read_bytes())
    raw_labels = json.loads((run / "dataset/labels.json").read_bytes())["records"]
    raw_responses = json.loads((run / "responses.json").read_bytes())["records"]
    _require(raw_plan == plan and raw_labels == labels and raw_responses == loaded["responses"], "capture_replay")
    scored = score_application_quality(raw_plan, raw_labels, raw_responses)
    campaign = audit_quality(raw_plan, raw_labels, raw_responses, scored)
    for item in (run, *run.rglob("*")):
        _require(not item.is_symlink(), "capture_permissions")
        if os.name == "posix":
            _require(stat.S_IMODE(item.stat().st_mode) == (0o700 if item.is_dir() else 0o600),
                     "capture_permissions")
    canaries = (MODEL, TENANT, TOKEN, QUESTION, TITLE, GOLD, CODE_PROMPT, CODE_OUTPUT, LABEL_CANARY,
                "private-dev16-response-id", "PRIVATE_DEV16_OUTPUT_PREFIX", "PRIVATE_DEV16_HTTP_ERROR_CANARY")
    for value in (collected, loaded["summary"], replayed, scored["summary"]):
        encoded = json.dumps(value, sort_keys=True)
        _require(not any(secret in encoded for secret in canaries), "private_content_in_public")
    for file in (run / "transport").rglob("*"):
        if file.is_file():
            raw = file.read_bytes()
            _require(not any(secret.encode() in raw for secret in canaries), "private_content_in_public")
    return campaign | dict.fromkeys(FLAGS, True)


def verify_public_schema(report):
    fields = {"schema_version", "validator", "status", "scope", "python_version", "elapsed_s",
              "official_dataset", "model_executed", "gpu_validated", "performance_claims_allowed",
              "private_content_included", "safe_to_upload", "campaign", "errors", "source_code_sha256"}
    _require(isinstance(report, dict) and set(report) == fields
             and type(report["schema_version"]) is int and report["schema_version"] == 1
             and report["validator"] == "private-output-quality-cpu"
             and report["status"] in {"passed", "failed"}
             and report["scope"] == "constructed_responses_over_real_loopback_http_sse"
             and isinstance(report["python_version"], str)
             and re.fullmatch(r"\d+\.\d+\.\d+", report["python_version"]) is not None
             and type(report["elapsed_s"]) in (int, float) and math.isfinite(report["elapsed_s"])
             and 0 <= report["elapsed_s"] <= 3600, "public_schema")
    _require(all(report[key] is False for key in ("official_dataset", "model_executed", "gpu_validated",
                 "performance_claims_allowed", "private_content_included"))
             and report["safe_to_upload"] is True, "public_scope")
    errors = report["errors"]
    _require(isinstance(errors, list) and len(errors) <= 1
             and all(isinstance(item, str) and item in ERROR_CODES for item in errors), "public_errors")
    sources = report["source_code_sha256"]
    if sources is not None:
        _require(isinstance(sources, dict) and set(sources) == set(SOURCE_FILES)
                 and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in sources.values()),
                 "public_source_schema")
        _require(sources == current_source_hashes(), "source_mismatch")
    campaign = report["campaign"]
    if campaign is not None:
        scalar_counts = {"offered": 11, "hotpot_offered": 10, "coding_offered": 1,
                         "http_requests": 11, "observed_responses": 11,
                         "response_byte_limit": PER_RESPONSE_BYTES,
                         "budget_exceeded_requests": 1, "truncated_requests": 1}
        expected_fields = set(scalar_counts) | set(FLAGS) | {"transport_outcome_counts", "quality_status_counts",
            "quality_metric_sums", "quality_metrics", "retained_bytes", "observed_bytes"}
        _require(isinstance(campaign, dict) and set(campaign) == expected_fields, "public_schema")
        _require(all(type(campaign[key]) is int and campaign[key] == value for key, value in scalar_counts.items())
                 and all(campaign[key] is True for key in FLAGS), "public_counts")
        for field, expected in (("transport_outcome_counts", OUTCOMES), ("quality_status_counts", QUALITY_STATUSES)):
            _require(isinstance(campaign[field], dict) and set(campaign[field]) == set(expected)
                     and all(type(value) is int and value == expected[key] for key, value in campaign[field].items()),
                     "public_counts")
        _require(all(_count_matches(campaign[key], value) for key, value in EXPECTED_BYTES.items()),
                 "public_counts")
        for field, divisor in (("quality_metric_sums", 1), ("quality_metrics", 10)):
            values = campaign[field]
            _require(isinstance(values, dict) and set(values) == set(METRICS)
                     and all(type(value) in (int, float) and math.isfinite(value)
                         and math.isclose(value, EXPECTED_SUMS[key] / divisor, rel_tol=0, abs_tol=1e-12)
                         for key, value in values.items()), "public_metrics")
    if report["status"] == "passed":
        _require(not errors and campaign is not None and sources is not None, "public_pass_evidence")
    else:
        _require(bool(errors), "public_failed_evidence")


def seal_report(output, report):
    verify_public_schema(report)
    raw = _bytes(report)
    _require(len(raw) <= MAX_PUBLIC_BYTES, "public_file_bound")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_json(output / SUMMARY, report)
    _private_json(output / SEAL, {"schema_version": 1, "files": [{"path": SUMMARY,
        "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}]})


def verify_artifacts(output):
    output = Path(output)
    _require(not output.is_symlink() and output.is_dir()
             and {path.name for path in output.iterdir()} == {SUMMARY, SEAL}, "public_file_set")
    raw = _read(output / SUMMARY)
    expected = {"schema_version": 1, "files": [{"path": SUMMARY, "bytes": len(raw),
                                               "sha256": hashlib.sha256(raw).hexdigest()}]}
    _require(_bytes(_json_strict(_read(output / SEAL))) == _bytes(expected), "public_seal")
    verify_public_schema(_json_strict(raw))
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--output-dir", type=Path)
    modes.add_argument("--verify-artifacts", type=Path)
    args = parser.parse_args(argv)
    if args.verify_artifacts is not None:
        try:
            verify_artifacts(args.verify_artifacts)
        except Exception as error:
            print("Application quality artifact verification failed: " + failure_code(error), file=sys.stderr)
            return 2
        print("Sanitized application quality artifacts verified.")
        return 0
    output = args.output_dir.absolute()
    if output.exists() or output.is_symlink():
        print("Application quality acceptance requires a new output directory.", file=sys.stderr)
        return 2
    started = time.monotonic()
    report = {"schema_version": 1, "validator": "private-output-quality-cpu", "status": "failed",
        "scope": "constructed_responses_over_real_loopback_http_sse", "python_version": platform.python_version(),
        "official_dataset": False, "model_executed": False, "gpu_validated": False,
        "performance_claims_allowed": False, "private_content_included": False, "safe_to_upload": True,
        "campaign": None, "errors": [], "source_code_sha256": None}
    try:
        report["source_code_sha256"] = current_source_hashes()
        with tempfile.TemporaryDirectory(prefix="specpilot-private-output-") as temporary:
            report["campaign"] = asyncio.run(run_campaign(Path(temporary)))
        report["status"] = "passed"
    except Exception as error:
        report["errors"] = [failure_code(error)]
    report["elapsed_s"] = round(time.monotonic() - started, 6)
    try:
        seal_report(output, report)
    except Exception as error:
        print("Application quality artifact publication failed: " + failure_code(error), file=sys.stderr)
        return 2
    print("Application quality acceptance: " + report["status"])
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
