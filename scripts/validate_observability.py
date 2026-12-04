#!/usr/bin/env python3
"""Retain independently checked localhost observation fixtures; no engine or model."""

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from specpilot import __version__
from specpilot.benchmark import run_benchmark
from specpilot.io import write_json
from specpilot.observability import RequestJournal, replay_observations
from specpilot.phase1_http import Phase1HTTPError, stream_chat
from specpilot.trace import write_trace


MODEL = "observation-software-fixture"
PROMPT = "synthetic-observation-prompt-canary"
FRAGMENTS = ("first-observation-fixture-fragment", "second-observation-fixture-fragment")
RESPONSE_ID = "synthetic-response-identifier-canary"
FALSE_CLAIMS = ("gpu_execution_verified", "engine_phase_timings_available",
                "round_linkage_available", "eligible_for_training", "performance_claims_allowed")


def now():
    return datetime.now(timezone.utc).isoformat()


class FixtureServer(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, mode):
        super().__init__(("127.0.0.1", 0), FixtureHandler)
        self.mode = mode
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.received = []
        self.handler_errors = []

    def snapshot(self):
        with self.lock:
            return {"requests": list(self.received), "handler_errors": list(self.handler_errors)}


class FixtureHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def event(self, payload):
        body = "data: " + (payload if isinstance(payload, str)
                           else json.dumps(payload, ensure_ascii=False, allow_nan=False)) + "\n\n"
        self.wfile.write(body.encode("utf-8"))
        self.wfile.flush()

    def do_POST(self):
        self.connection.settimeout(5)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16 * 1024:
                raise ValueError("invalid fixture request size")
            payload = json.loads(self.rfile.read(length))
            expected_path = "/v1/completions" if self.server.mode == "hold" else "/v1/chat/completions"
            correct = (self.path == expected_path and isinstance(payload, dict)
                       and payload.get("model") == MODEL and payload.get("stream") is True
                       and payload.get("stream_options", {}).get("include_usage") is True)
            with self.server.lock:
                self.server.received.append({"path": self.path, "valid_request": correct})
            if not correct:
                self.send_error(400)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            if self.server.mode == "hold":
                self.event({"choices": [{"index": 0, "text": FRAGMENTS[0], "finish_reason": None}]})
                # The client must terminate at its own deadline. Cleanup releases
                # this bounded handler; no sleep chooses when a request times out.
                self.server.release.wait(10)
                return
            common = {"id": RESPONSE_ID, "object": "chat.completion.chunk", "model": MODEL}
            for fragment in FRAGMENTS:
                self.event({**common, "choices": [{"index": 0,
                            "delta": {"role": "assistant", "content": fragment},
                            "finish_reason": None}]})
            if self.server.mode == "partial":
                return
            self.event({**common, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            self.event({**common, "choices": [], "usage": {
                "prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}})
            self.event("[DONE]")
        except (OSError, ValueError, TypeError) as exc:
            with self.server.lock:
                self.server.handler_errors.append(type(exc).__name__)
        finally:
            self.close_connection = True


@contextmanager
def fixture_server(mode):
    server = FixtureServer(mode)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.05}, name="observation-http-fixture")
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        if thread.is_alive():
            raise RuntimeError("fixture listener did not terminate")


def check(entry, name, passed):
    entry["checks"].append({"name": name, "passed": passed is True})


def hashes(directory):
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("journal.json", "events.jsonl")}


def audit(entry, directory, observations, expected_counts, expected_kinds,
          request_outcomes, attempt_outcomes, known_tokens):
    before = hashes(observations)
    report = replay_observations(observations, timeout_s=10)
    write_json(directory / "replay.json", report)
    events = [json.loads(line) for line in (observations / "events.jsonl").read_text().splitlines()]
    observed_kinds = Counter(event["kind"] for event in events)
    actual_requests = Counter(event["data"]["outcome"] for event in events
                              if event["kind"] == "request_finished")
    actual_attempts = Counter(event["data"]["outcome"] for event in events
                              if event["kind"] == "attempt_finished")
    entry["expected"] = {"counts": expected_counts, "events_by_kind": expected_kinds,
                         "request_outcomes": request_outcomes, "attempt_outcomes": attempt_outcomes,
                         "known_completion_tokens": known_tokens}
    entry["observed"] = {"counts": report["counts"], "request_outcomes": dict(actual_requests),
                         "attempt_outcomes": dict(actual_attempts),
                         "known_completion_tokens": report["known_completion_tokens"]}
    check(entry, "capture_is_valid_and_complete",
          all(report.get(key) is True for key in ("valid", "passed", "capture_complete")))
    for key, value in expected_counts.items():
        check(entry, "count:" + key, report["counts"].get(key) == value)
    check(entry, "persisted_event_kinds_match_independent_expectation", dict(observed_kinds) == expected_kinds)
    check(entry, "replayed_event_kinds_match_persisted_events",
          report["counts"]["events_by_kind"] == dict(observed_kinds))
    check(entry, "all_persisted_events_accounted_for",
          report["counts"]["events"] == len(events) == sum(expected_kinds.values()))
    check(entry, "expected_request_terminals", dict(actual_requests) == request_outcomes)
    check(entry, "expected_attempt_terminals", dict(actual_attempts) == attempt_outcomes)
    check(entry, "known_token_count", report["known_completion_tokens"] == known_tokens)
    check(entry, "completed_latency_population",
          report["latencies_completed_s"]["http_first_content_s"]["count"]
          == expected_counts["requests_completed"])
    check(entry, "all_observed_latency_population",
          report["latencies_all_observed_s"]["http_first_content_s"]["count"]
          == expected_counts["attempts_started"])
    check(entry, "claims_remain_within_client_http_scope",
          all(report.get(flag) is False for flag in FALSE_CLAIMS))
    body = (observations / "events.jsonl").read_text()
    check(entry, "journal_omits_raw_prompt_content_model_and_response_id",
          all(canary not in body for canary in (PROMPT, MODEL, RESPONSE_ID, *FRAGMENTS)))
    cli = subprocess.run(
        [sys.executable, "-m", "specpilot", "observe", "replay", "--run-dir", str(observations),
         "--output", str(directory / "cli-replay.json"), "--timeout", "10"],
        cwd=ROOT, capture_output=True, text=True, timeout=15, check=False)
    entry["replay_cli_exit_code"] = cli.returncode
    check(entry, "public_replay_cli_accepts_complete_capture", cli.returncode == 0)
    if cli.returncode == 0:
        check(entry, "cli_stdout_and_saved_metrics_match_replay",
              json.loads(cli.stdout) == report == json.loads((directory / "cli-replay.json").read_text()))
    check(entry, "replay_did_not_modify_capture", before == hashes(observations))
    return report


def validate_chat(entry, directory, *, partial):
    observations = directory / "observations"
    journal = RequestJournal(observations, run_id="fixture-partial" if partial else "fixture-success",
                             producer="phase1_smoke")
    result = None
    error_type = None
    expected_eof = False
    completed = True
    try:
        with fixture_server("partial" if partial else "complete") as (server, endpoint):
            try:
                result = stream_chat(endpoint, timeout_s=5, journal=journal,
                                     request_id="fixture-chat-request",
                                     payload={"model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
                                              "max_tokens": 8, "stream": True,
                                              "stream_options": {"include_usage": True}})
            except Phase1HTTPError as exc:
                error_type = type(exc).__name__
                expected_eof = str(exc) == "Completion stream ended before [DONE]"
            except Exception as exc:
                error_type = type(exc).__name__
            server_evidence = server.snapshot()
    except BaseException:
        completed = False
        raise
    finally:
        closed = journal.close(completed=completed)
        write_json(directory / "closed-report.json", closed)
    write_json(directory / "transport.json", {"result": result, "error_type": error_type,
                                             "expected_eof": expected_eof, "server": server_evidence})
    check(entry, "one_actual_http_request", len(server_evidence["requests"]) == 1)
    check(entry, "fixture_received_stream_and_usage_request",
          all(item["valid_request"] for item in server_evidence["requests"]))
    check(entry, "fixture_handler_completed", not server_evidence["handler_errors"])
    if partial:
        check(entry, "expected_partial_stream_error",
              result is None and error_type == "Phase1HTTPError" and expected_eof)
    else:
        check(entry, "complete_http_stream", error_type is None and result is not None)
        check(entry, "complete_response_matches_fixture",
              result is not None and result.get("done_received") is True
              and result.get("usage", {}).get("completion_tokens") == 3
              and result.get("response_text_sha256")
              == hashlib.sha256("".join(FRAGMENTS).encode()).hexdigest())
    counts = {"requests_registered": 1, "requests_finished": 1,
              "requests_completed": 0 if partial else 1, "requests_failed": 1 if partial else 0,
              "requests_incomplete": 0, "attempts_started": 1, "attempts_finished": 1,
              "attempts_completed": 0 if partial else 1, "attempts_failed": 1 if partial else 0,
              "attempts_incomplete": 0, "content_events": 2}
    kinds = {"request_registered": 1, "attempt_started": 1, "response_headers": 1,
             "content_observed": 2, "attempt_finished": 1, "request_finished": 1}
    if not partial:
        kinds.update(finish_observed=1, usage_observed=1, done_observed=1)
    outcome = "incomplete_stream" if partial else "completed"
    report = audit(entry, directory, observations, counts, kinds,
                   {outcome: 1}, {outcome: 1}, 0 if partial else 3)
    check(entry, "close_result_matches_independent_replay", closed == report)
    check(entry, "unavailable_planned_arrival_is_not_invented",
          report["requests"][0]["planned_ns"] is None
          and report["latencies_all_observed_s"]["planned_e2e_s"]["count"] == 0)
    check(entry, "token_coverage_matches_observed_usage",
          report["token_count_coverage"] == (None if partial else 1.0))
    if partial:
        check(entry, "no_token_rate_for_failed_partial_output", report["output_tokens_per_s"] is None)


def validate_queue_timeout(entry, directory):
    trace = directory / "fixture-trace.jsonl"
    write_trace(trace, [{"request_id": f"fixture-queued-{index}", "arrival_s": 0.0,
                         "prompt": PROMPT, "max_tokens": 8, "temperature": 0.0, "split": "smoke",
                         "metadata": {"source": "software_fixture", "purpose": "observation_contract"}}
                        for index in range(2)])
    run_dir = directory / "benchmark"
    with fixture_server("hold") as (server, endpoint):
        run_benchmark(trace, endpoint, MODEL, run_dir, max_workers=1, timeout_s=1)
        server_evidence = server.snapshot()
    write_json(directory / "transport.json", server_evidence)
    rows = [json.loads(line) for line in (run_dir / "requests.jsonl").read_text().splitlines()]
    check(entry, "all_two_offered_requests_have_outcomes", len(rows) == 2)
    check(entry, "legacy_outcomes_match_known_deadlines",
          Counter(row["status"] for row in rows) == {"timeout": 1, "client_queue_timeout": 1})
    check(entry, "only_first_request_reached_http_server", len(server_evidence["requests"]) == 1)
    check(entry, "fixture_received_valid_stream_request",
          all(item["valid_request"] for item in server_evidence["requests"])
          and not server_evidence["handler_errors"])
    counts = {"requests_registered": 2, "requests_finished": 2, "requests_completed": 0,
              "requests_failed": 2, "requests_incomplete": 0, "attempts_started": 1,
              "attempts_finished": 1, "attempts_completed": 0, "attempts_failed": 1,
              "attempts_incomplete": 0, "content_events": 1}
    kinds = {"request_registered": 2, "request_queued": 2, "attempt_started": 1,
             "response_headers": 1, "content_observed": 1, "attempt_finished": 1, "request_finished": 2}
    report = audit(entry, directory, run_dir / "observations", counts, kinds,
                   {"timeout": 1, "client_queue_timeout": 1}, {"timeout": 1}, 0)
    queued = [item for item in report["requests"] if item["outcome"] == "client_queue_timeout"]
    check(entry, "queued_timeout_has_no_invented_attempt",
          len(queued) == 1 and queued[0]["attempts"] == [] and queued[0]["http_e2e_s"] is None)
    check(entry, "legacy_to_observation_request_join",
          {row.get("observation_request_id") for row in rows}
          == {item["request_id"] for item in report["requests"]})
    check(entry, "queue_timeout_result_has_no_attempt_id",
          all(row.get("observation_attempt_id") is None for row in rows
              if row["status"] == "client_queue_timeout"))
    attempted_ids = {attempt["attempt_id"] for item in report["requests"] for attempt in item["attempts"]}
    check(entry, "attempted_result_joins_observed_attempt",
          {row.get("observation_attempt_id") for row in rows if row["status"] == "timeout"} == attempted_ids)
    check(entry, "no_token_count_or_rate_invented", report["token_count_coverage"] is None
          and report["output_tokens_per_s"] is None)
    check(entry, "planned_end_population_keeps_queue_failure",
          report["latencies_all_observed_s"]["planned_e2e_s"]["count"] == 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, help="New directory for retained CPU fixture evidence")
    args = parser.parse_args()
    output = Path(args.output_dir).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
    except OSError as exc:
        parser.error(f"output directory must be new and writable ({type(exc).__name__})")
    summary = {
        "schema_version": 1, "validator": "request-observations-cpu-fixtures",
        "specpilot_version": __version__, "python_version": platform.python_version(),
        "contains_fixture_data": True, "source": "synthetic_localhost_http",
        "model_download_started": False, "model_execution_verified": False,
        **{key: False for key in FALSE_CLAIMS},
        "github_actions": os.environ.get("GITHUB_ACTIONS") == "true",
        "started_at_utc": now(), "finished_at_utc": None,
        "status": "running", "passed": False, "cases": [],
        "scope": "Actual HTTP/SSE and public benchmark/replay paths; no model, engine or GPU execution.",
    }
    summary_path = output / "observability_validation.json"
    write_json(summary_path, summary)
    scenarios = (("success", lambda entry, path: validate_chat(entry, path, partial=False)),
                 ("partial-stream", lambda entry, path: validate_chat(entry, path, partial=True)),
                 ("queue-timeout", validate_queue_timeout))
    try:
        for name, validate in scenarios:
            directory = output / "cases" / name
            directory.mkdir(parents=True)
            entry = {"name": name, "checks": [], "passed": False, "artifacts": []}
            summary["cases"].append(entry)
            try:
                validate(entry, directory)
            except Exception as exc:
                entry["unexpected_error_type"] = type(exc).__name__
                check(entry, "validator_completed", False)
            entry["passed"] = bool(entry["checks"]) and all(item["passed"] for item in entry["checks"])
            for path in sorted(directory.rglob("*")):
                if path.is_file():
                    data = path.read_bytes()
                    entry["artifacts"].append({"path": path.relative_to(output).as_posix(),
                                               "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            write_json(summary_path, summary)
            print(f"{name}: {'passed' if entry['passed'] else 'FAILED'}", flush=True)
        summary["passed"] = len(summary["cases"]) == len(scenarios) and all(
            case["passed"] for case in summary["cases"])
        summary["status"] = "passed" if summary["passed"] else "failed"
    except KeyboardInterrupt:
        summary["status"] = "interrupted"
    except Exception as exc:
        summary.update(status="failed", error_type=type(exc).__name__)
    finally:
        summary["finished_at_utc"] = now()
        write_json(summary_path, summary)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
