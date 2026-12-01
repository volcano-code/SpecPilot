"""Transparent aggregates and a self-contained HTML report for HTTP run logs."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
from statistics import mean


def _number(value: object) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    left = math.floor(position)
    right = math.ceil(position)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def _distribution(values: list[float]) -> dict:
    return {"count": len(values), "mean": mean(values) if values else None,
            "p50": _percentile(values, 50), "p95": _percentile(values, 95),
            "p99": _percentile(values, 99), "max": max(values) if values else None}


def _read_json(path: Path) -> object:
    def reject(value: str) -> None:
        raise ValueError(f"Non-finite JSON number in {path.name}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _read_rows(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        except (ValueError, TypeError):
            raise ValueError(f"Invalid JSON in {path.name} at line {line_number}") from None
        if not isinstance(row, dict):
            raise ValueError(f"Each row of {path.name} must be an object")
        rows.append(row)
    return rows


def build_report(run_dir: str | Path) -> dict:
    """Aggregate every offered request; failed/missing requests never pass SLO.

    Throughput uses complete elapsed run time including startup, client queues
    and drain, so this is a finite-trace measurement, not steady-state capacity.
    Token throughput is unavailable unless every completed response has trusted
    server usage. Partial known totals are labelled separately.
    """
    directory = Path(run_dir)
    metadata = _read_json(directory / "metadata.json")
    if not isinstance(metadata, dict):
        raise ValueError("metadata.json must be an object")
    rows = _read_rows(directory / "requests.jsonl")
    ids = [row.get("request_id") for row in rows]
    if any(not isinstance(item, str) or not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("Request outcomes must have unique nonempty request_id values")
    offered = metadata.get("offered", len(rows))
    if not isinstance(offered, int) or isinstance(offered, bool) or offered < len(rows):
        raise ValueError("metadata offered count cannot be smaller than observed outcomes")
    missing = offered - len(rows)
    complete = [row for row in rows if row.get("complete") is True and row.get("status") == "complete"]
    statuses = Counter(row.get("status", "unknown_error") for row in rows)
    if missing:
        statuses["missing_outcome"] = missing
    duration = metadata.get("duration_s")
    if not _number(duration):
        duration = max((row.get("end_s", 0) for row in rows if _number(row.get("end_s"))), default=0.0)
    duration = float(duration)
    slo = metadata.get("slo", {})
    ttft_limit, gap_limit = slo.get("ttft_s"), slo.get("gap_s")
    if not _number(ttft_limit) or not _number(gap_limit):
        raise ValueError("Run metadata needs finite, nonnegative TTFT and gap SLOs")

    def passes(row: dict) -> bool:
        ttft, silence = row.get("ttft_s"), row.get("max_stream_silence_s")
        return (_number(ttft) and _number(silence)
                and ttft <= ttft_limit and silence <= gap_limit)

    good = sum(passes(row) for row in complete)
    covered = [row for row in complete if row.get("token_count_source") in {"server_usage", "trusted_tokenizer"}
               and isinstance(row.get("completion_tokens"), int)
               and not isinstance(row.get("completion_tokens"), bool)
               and row["completion_tokens"] >= 0]
    known_tokens = sum(row["completion_tokens"] for row in covered)
    token_coverage = len(covered) / len(complete) if complete else 0.0
    tokens_per_s = known_tokens / duration if complete and len(covered) == len(complete) and duration > 0 else None
    metric_names = ("e2e_s", "ttft_s", "server_ttft_s", "server_e2e_s", "max_content_gap_s",
                    "final_stall_s", "max_stream_silence_s", "client_lag_s", "client_queue_s", "client_dispatch_lag_s")
    metrics = {name: _distribution([float(row[name]) for row in rows if _number(row.get(name))]) for name in metric_names}
    completed_metrics = {name: _distribution([float(row[name]) for row in complete if _number(row.get(name))]) for name in metric_names}
    warnings = ["HTTP client measurements do not verify GPU execution or hardware identity."]
    sources = metadata.get("workload_sources", ["unspecified"])
    fixture = "fixture" in sources
    if fixture:
        warnings.append("This run includes fixture prompts; it is a local/protocol smoke measurement, not a GPU benchmark claim.")
    if len(complete) < 1000:
        warnings.append("Fewer than 1000 completed requests: tail percentiles are descriptive and do not establish a stable P99 improvement.")
    if token_coverage < 1:
        warnings.append("Missing trusted completion-token usage: full output tokens/s is unavailable; characters are never substituted.")
    if missing or metadata.get("status") != "finished":
        warnings.append("Run is incomplete; missing offered outcomes count as failures and reported rates are provisional.")
    if any((row.get("client_lag_s") or 0) > 0.01 for row in rows):
        warnings.append("Client send lag exceeds 10 ms for at least one request; planned-arrival latency includes this delay.")
    per_request = [{name: row.get(name) for name in ("request_id", "status", "complete", "http_status",
                    "completion_tokens", "token_count_source", "content_event_count", "finish_reason",
                    "planned_arrival_s", "send_s", "first_content_s", "end_s", *metric_names)} for row in rows]
    return {
        "schema_version": 1, "run_id": metadata.get("run_id"), "run_dir": str(directory),
        "measurement_source": metadata.get("measurement_source", "unverified"),
        "gpu_verified": False, "fixture_workload": fixture, "workload_sources": sources,
        "model": metadata.get("model"), "endpoint": metadata.get("endpoint"),
        "trace_sha256": metadata.get("trace_sha256"),
        "run_status": metadata.get("status"), "generated_at": datetime.now(timezone.utc).isoformat(),
        "offered": offered, "observed_outcomes": len(rows), "complete": len(complete),
        "error": offered - len(complete), "missing_outcomes": missing,
        "status_counts": dict(sorted(statuses.items())), "duration_s": duration,
        "completion_rate": len(complete) / offered if offered else 0.0,
        "request_throughput_rps": len(complete) / duration if duration > 0 else None,
        "good_requests": good, "goodput_rps": good / duration if duration > 0 else None,
        "slo_attainment_offered": good / offered if offered else 0.0,
        "slo": {"ttft_s": ttft_limit, "gap_s": gap_limit},
        "known_completion_tokens": known_tokens, "token_count_covered_requests": len(covered),
        "token_count_coverage": token_coverage, "output_tokens_per_s": tokens_per_s,
        "latencies_all_observed_s": metrics, "latencies_completed_s": completed_metrics,
        "per_request": per_request, "warnings": warnings,
        "definitions": {
            "duration_s": "Full finite-trace elapsed time including client queue and drain; not steady-state capacity.",
            "ttft_s": "Planned arrival to first nonempty content event; includes client send lag.",
            "server_ttft_s": "HTTP attempt start to first content; includes network/connect time, not server-internal timing.",
            "e2e_s": "Planned arrival to terminal stream marker or observed failure.",
            "max_content_gap_s": "Largest observed interval between successive nonempty content events; no token interpolation.",
            "final_stall_s": "Last content event to stream termination or failure.",
            "goodput_rps": "Complete responses meeting both planned TTFT and max(content gap, final stall) SLO, divided by full run time.",
            "slo_attainment_offered": "SLO-passing completed responses divided by every offered request, including all errors and missing outcomes.",
            "token_count_coverage": "Fraction of completed responses with server usage or a documented trusted tokenizer count.",
            "latencies_all_observed_s": "Each distribution includes all outcomes with the field present, including partial failed streams; missing times are not zeros.",
        },
    }


def write_report(run_dir: str | Path, output_path: str | Path) -> dict:
    """Write an escaped, standalone HTML report (or JSON when suffix is .json)."""
    report = build_report(run_dir)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".json":
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return report

    def esc(value: object) -> str:
        return html.escape(str(value), quote=True)

    def num(value: object, unit: str = "") -> str:
        return "Unavailable" if value is None else f"{float(value):.4f}{unit}"

    cards = "".join(f"<div class='card'><span>{esc(label)}</span><strong>{esc(value)}</strong></div>" for label, value in [
        ("Offered", report["offered"]), ("Complete", report["complete"]), ("Errors / missing", report["error"]),
        ("Goodput", num(report["goodput_rps"], " req/s")),
        ("SLO pass / offered", num(report["slo_attainment_offered"] * 100, "%")),
        ("Output tokens/s", num(report["output_tokens_per_s"])),
        ("Token count coverage", num(report["token_count_coverage"] * 100, "%")),
        ("Full run duration", num(report["duration_s"], " s")),
    ])
    metric_rows = "".join("<tr>" + "".join(f"<td>{esc(value)}</td>" for value in [
        name, stats["count"], num(stats["p50"]), num(stats["p95"]), num(stats["p99"]), num(stats["max"])
    ]) + "</tr>" for name, stats in report["latencies_all_observed_s"].items())
    request_rows = "".join("<tr>" + "".join(f"<td>{esc(value)}</td>" for value in [
        row["request_id"], row["status"], num(row["client_lag_s"]), num(row["ttft_s"]),
        num(row["server_ttft_s"]), num(row["e2e_s"]), num(row["max_content_gap_s"]),
        num(row["final_stall_s"]), "Unavailable" if row["completion_tokens"] is None else row["completion_tokens"],
    ]) + "</tr>" for row in report["per_request"])
    warning_items = "".join(f"<li>{esc(item)}</li>" for item in report["warnings"])
    definitions = "".join(f"<dt>{esc(key)}</dt><dd>{esc(value)}</dd>" for key, value in report["definitions"].items())
    body = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>SpecPilot HTTP report</title>
<style>body{{font:15px system-ui,sans-serif;color:#152033;background:#f3f6fa;margin:0}}main{{max-width:1300px;margin:auto;padding:28px}}h1{{margin-bottom:8px}}h2{{margin-top:32px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}}.card{{padding:16px;background:white;border:1px solid #dde4ed;border-radius:8px}}.card span{{display:block;color:#56627a}}.card strong{{display:block;margin-top:8px;font-size:24px}}.notice{{background:#fff4d9;padding:16px;border-radius:8px;line-height:1.6}}.scroll{{overflow:auto;background:white}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border:1px solid #dce3ed;padding:9px;text-align:left;white-space:nowrap}}th{{background:#e6edf7}}dt{{font-weight:bold;margin-top:12px}}dd{{margin:4px 0;line-height:1.5}}code{{overflow-wrap:anywhere}}.sub{{color:#50617c;line-height:1.6}}</style></head><body><main>
<h1>SpecPilot · HTTP stream measurements</h1>
<p class="sub">Model: <code>{esc(report['model'])}</code><br>Endpoint: <code>{esc(report['endpoint'])}</code><br>
Trace SHA256: <code>{esc(report['trace_sha256'] or 'Unavailable')}</code><br>
Source: HTTP client · GPU execution unverified · Fixture workload: {esc(report['fixture_workload'])}</p>
<div class="notice"><ul>{warning_items}</ul></div><h2>Run outcome</h2><div class="cards">{cards}</div>
<h2>Observed latency distributions · seconds</h2><p>Includes partial failed streams where a timestamp exists. Missing events are not assigned zero latency. P99 uses linear interpolation and has no confidence interval.</p>
<div class="scroll"><table><thead><tr><th>Metric</th><th>N</th><th>P50</th><th>P95</th><th>P99</th><th>Maximum</th></tr></thead><tbody>{metric_rows}</tbody></table></div>
<h2>Every offered outcome observed</h2><p>Missing outcome count: {report['missing_outcomes']}. Content bursts remain event observations; token times are never interpolated.</p>
<div class="scroll"><table><thead><tr><th>Request</th><th>Status</th><th>Send lag</th><th>Planned TTFT</th><th>HTTP TTFT</th><th>E2E</th><th>Max content gap</th><th>Final stall</th><th>Server tokens</th></tr></thead><tbody>{request_rows}</tbody></table></div>
<h2>Definitions and limits</h2><dl>{definitions}</dl><p class="sub">Raw evidence: metadata.json, requests.jsonl, content_events.jsonl. No prompt text or API credential is embedded in this report.</p>
</main></body></html>"""
    target.write_text(body, encoding="utf-8")
    return report
