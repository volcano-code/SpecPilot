#!/usr/bin/env python3
"""Measured repeated-fault HTTP acceptance; synthetic traffic, never a GPU soak."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from specpilot import __version__
from specpilot.io import write_json
from validate_service import FALSE_CLAIMS, FRAGMENTS, check, now, wait_for, wire_check
from validate_tenancy import (A, B, TenantGateway, audit, protect_artifacts, tenant_upstream)


def scrape(gateway, key):
    connection = http.client.HTTPConnection("127.0.0.1", gateway.port, timeout=2)
    try:
        headers = {"Connection": "close"}
        if key is not None:
            headers["Authorization"] = "Bearer " + gateway.keys[key]
        connection.request("GET", "/metrics", headers=headers)
        response = connection.getresponse()
        return response.status, response.getheader("Content-Type"), response.read()
    finally:
        connection.close()


def exercise(directory, cycles):
    case = {"name": "repeated-fault-recovery", "checks": [], "passed": False,
            "cycles_planned": cycles, "cycles_completed": 0}
    gateway = None
    started = time.monotonic()
    try:
        with tenant_upstream() as upstream:
            limits = {"operational_log": {"max_bytes": 1024, "backup_count": 2}}
            tenant_limits = {alias: {"requests_per_minute": 60000, "burst": 10000} for alias in (A, B)}
            with TenantGateway(directory, upstream, global_limits=limits, tenant_limits=tenant_limits) as gateway:
                for key, expected in ((None, 401), ("a", 403), ("admin", 200)):
                    code, content_type, raw = scrape(gateway, key)
                    check(case, "metrics_role_" + str(key), code == expected)
                    if code == 200:
                        check(case, "prometheus_content_type", "text/plain; version=0.0.4" in content_type)
                for cycle in range(cycles):
                    for mode in ("success", "malformed"):
                        client = gateway.open(mode)
                        wire_check(case, f"cycle_{cycle}_{mode}", client.read(), status=200,
                                   done=mode == "success", error=mode != "success")
                        client.close()
                        gateway.state(active=0, queued=0)
                    client = gateway.open("hold", extra_headers=(("x-specpilot-timeout-ms", "750"),))
                    check(case, f"cycle_{cycle}_timeout_partial", FRAGMENTS[0].encode() in client.first_event())
                    wire_check(case, f"cycle_{cycle}_timeout", client.read(), status=200, done=False, error=True)
                    client.close()
                    gateway.state(active=0, queued=0)
                    client = gateway.open("hold", key="b")
                    check(case, f"cycle_{cycle}_disconnect_partial", FRAGMENTS[0].encode() in client.first_event())
                    client.close()
                    state = gateway.state(active=0, queued=0)
                    check(case, f"cycle_{cycle}_all_capacity_recovered",
                          state["admission"]["live_tickets"] == 0 and all(
                              tenant["live_tickets"] == 0 for tenant in state["admission"]["tenants"].values()))
                    # Release client objects as well as their sockets; the fixture
                    # must not accumulate a history of owned transports.
                    gateway.clients.clear()
                    case["cycles_completed"] += 1
                wait_for(lambda: sum(row["disconnected"] for row in upstream.snapshot()) >= 2 * cycles,
                         label="all interrupted upstream sockets closed")
                code, _, raw = scrape(gateway, "admin")
                check(case, "final_metrics_available", code == 200)
                text = raw.decode("ascii")
                (directory / "metrics.prom").write_bytes(raw)
                outcomes = {"completed": cycles, "protocol_error": cycles, "timeout": cycles, "cancelled": cycles}
                for outcome, count in outcomes.items():
                    check(case, "global_histogram_" + outcome,
                          f'specpilot_service_request_duration_seconds_count{{outcome="{outcome}"}} {count}\n' in text)
                check(case, "metrics_do_not_include_request_identity", "request_id=" not in text)
                check(case, "metrics_global_requests", f"specpilot_service_requests_seen_total {4 * cycles}\n" in text)
                case["status_before_shutdown"] = gateway.state(active=0, queued=0)
            case["process"] = {"exit_code": gateway.returncode, "forced_kill": gateway.forced,
                               "shutdown_elapsed_s": gateway.stop_elapsed_s}
            check(case, "graceful_exit", gateway.returncode in (0, -signal.SIGTERM) and not gateway.forced)
            check(case, "actual_upstream_requests", len(upstream.snapshot()) == 4 * cycles)
            check(case, "no_credentials_forwarded", all(not any(row.values()) for row in upstream.header_records))
        expected = {A: {"outcomes": {"completed": cycles, "protocol_error": cycles, "timeout": cycles}, "attempts": 3 * cycles},
                    B: {"outcomes": {"cancelled": cycles}, "attempts": cycles}}
        audit(case, directory, gateway, expected, auth_failed=1, forbidden=1)
        run = json.loads((directory / "gateway/run.json").read_text())
        log = run["operational_log"]
        check(case, "operational_log_closed", log["passed"] is True)
        check(case, "operational_retention_exercised", log["rotations"] > 0 and log["dropped_records"] > 0)
        check(case, "operational_retention_bound", len(log["files"]) <= 3
              and all(item["bytes"] <= 1024 for item in log["files"]))
        check(case, "operational_counts", log["total_records"] == 4 * cycles + 3
              and log["retained_records"] + log["dropped_records"] == log["total_records"])
        for entry in log["files"]:
            path = directory / "gateway/operational" / entry["file"]
            raw = path.read_bytes()
            check(case, "retained_log_" + entry["file"], len(raw) == entry["bytes"]
                  and len(raw.splitlines()) == entry["records"] and hashlib.sha256(raw).hexdigest() == entry["sha256"])
        case["operational_retention"] = log
    except Exception as exc:
        case["failure"] = {"type": type(exc).__name__}
    finally:
        case["measured_elapsed_s"] = time.monotonic() - started
        if gateway is not None:
            protect_artifacts(case, directory, gateway)
    case["passed"] = bool(case["checks"]) and "failure" not in case and all(row["passed"] for row in case["checks"])
    case["artifacts"] = [{"path": p.relative_to(directory).as_posix(), "bytes": p.stat().st_size,
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in sorted(directory.rglob("*")) if p.is_file()]
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cycles", type=int, default=24, help="Bounded repeated failure cycles (2..200)")
    args = parser.parse_args()
    if not 2 <= args.cycles <= 200:
        parser.error("cycles must be in [2, 200]")
    output = Path(args.output_dir).expanduser().absolute()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    directory = output / "cases/repeated-fault-recovery"
    directory.mkdir(parents=True)
    summary = {"schema_version": 1, "validator": "service-operations-cpu-fixtures",
               "specpilot_version": __version__, "python_version": platform.python_version(),
               "contains_fixture_data": True, "github_actions": os.environ.get("GITHUB_ACTIONS") == "true",
               "started_at_utc": now(), "model_execution_verified": False, "engine_abort_verified": False,
               "two_hour_soak_completed": False, **{key: False for key in FALSE_CLAIMS}}
    case = exercise(directory, args.cycles)
    summary.update(cases=[case], passed=case["passed"], finished_at_utc=now(),
                   checks_run=len(case["checks"]), checks_passed=sum(row["passed"] for row in case["checks"]))
    write_json(output / "service_operations_validation.json", summary)
    print(json.dumps({key: summary[key] for key in ("passed", "checks_run", "checks_passed", "two_hour_soak_completed")}))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
