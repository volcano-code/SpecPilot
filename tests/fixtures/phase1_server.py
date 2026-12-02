"""Tiny CPU HTTP/SSE fixture and isolated adapter driver; never an inference server."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import sys
import time


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--mode", default="normal")
    parser.add_argument("--pid-file", required=True)
    parser.add_argument("--request-file", required=True)
    parser.add_argument("--evidence-path", required=True)
    parser.add_argument("--adapter-run", action="store_true")
    parser.add_argument("--output-dir")
    return parser.parse_args()


def fixture_command(args):
    return [sys.executable, str(Path(__file__).resolve()), "--port", str(args.port),
            "--model-path", args.model_path, "--mode", args.mode,
            "--pid-file", args.pid_file, "--request-file", args.request_file,
            "--evidence-path", args.evidence_path]


def drive_adapter(args):
    """Run signal-sensitive tests outside the unittest runner's process."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from unittest.mock import patch
    from specpilot.phase1_runtime import run_target_server
    manifest = Path(__file__).resolve().parents[2] / "configs/phase1_compatibility_manifest.json"
    with patch("specpilot.phase1_runtime._preflight_profile", return_value={
        "ready": True, "gpu_probe_performed": False, "model_execution_verified": False,
        "source_integrity_verified": False, "model_bytes_verified": False,
        "model_revision_verified": False,
    }), patch("specpilot.phase1_runtime._build_command", return_value=fixture_command(args)):
        result = run_target_server(str(manifest), args.model_path, args.output_dir,
                                   port=args.port, startup_timeout_s=3,
                                   request_timeout_s=30, shutdown_timeout_s=0.3)
    return 0 if result["passed"] else int(result.get("exit_code", 1))


def serve(args):
    # A child observes durable evidence before it creates a socket. This also
    # ensures startup failures cannot erase the run's initial audit record.
    if not Path(args.evidence_path).is_file():
        print("missing initial run evidence", flush=True)
        return 52
    Path(args.pid_file).write_text(str(os.getpid()), encoding="ascii")
    if args.mode == "early-exit":
        return 27
    if args.mode == "forced-cleanup":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_args):
            pass

        def raw(self, body, status=200, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def document(self, value):
            self.raw(json.dumps(value).encode("utf-8"))

        def do_GET(self):
            if self.path == "/health":
                if args.mode == "startup-timeout":
                    self.raw(b"warming", status=503, content_type="text/plain")
                else:
                    self.raw(b"OK", content_type="text/plain")
            elif self.path == "/server_info":
                self.document({
                    "version": "wrong-version" if args.mode == "wrong-version" else "0.5.23",
                    "model_path": args.model_path, "served_model_name": "specpilot-target-only",
                    "dtype": "bfloat16", "kv_cache_dtype": "fp8_e4m3", "attention_backend": "flashinfer",
                    "max_running_requests": 1, "context_length": 4096,
                    "chunked_prefill_size": 512, "mem_fraction_static": 0.9,
                    "mamba_ssm_dtype": "float32", "speculative_algorithm": None,
                    "enable_linear_replayssm_spec": False,
                    "cuda_graph_config": {"decode": {"backend": "full", "max_bs": 1},
                                          "prefill": {"backend": "disabled"}},
                    "api_key": "must-not-appear-in-run-evidence",
                })
            elif self.path == "/model_info":
                self.document({
                    "model_path": args.model_path + ("-wrong" if args.mode == "wrong-model" else ""),
                    "served_model_name": "specpilot-target-only", "is_generation": True,
                    "reasoning_parser": "qwen3", "tool_call_parser": "qwen3_coder",
                })
            else:
                self.raw(b"not found", status=404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.raw(b"not found", status=404)
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            Path(args.request_file).write_bytes(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            if args.mode == "request-timeout":
                while True:
                    try:
                        self.wfile.write(b": heartbeat\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    time.sleep(0.02)
            content = "" if args.mode == "empty-content" else "OK"
            for delta, finish in (({"role": "assistant", "content": content}, None), ({}, "stop")):
                event = {"id": "chatcmpl-fixture", "object": "chat.completion.chunk",
                         "created": 1, "model": "specpilot-target-only",
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()
            if args.mode != "missing-usage":
                usage_event = {"id": "chatcmpl-fixture", "object": "chat.completion.chunk",
                               "created": 1, "model": "specpilot-target-only", "choices": [],
                               "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}}
                self.wfile.write(b"data: " + json.dumps(usage_event).encode() + b"\n\n")
                self.wfile.flush()
            if args.mode != "truncated-sse":
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    print("phase1 CPU fixture ready", flush=True)
    try:
        server.serve_forever(poll_interval=0.02)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    arguments = parse_args()
    raise SystemExit(drive_adapter(arguments) if arguments.adapter_run else serve(arguments))
