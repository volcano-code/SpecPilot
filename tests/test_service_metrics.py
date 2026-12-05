"""Independent Prometheus parsing, hand-counted histograms and privacy bounds."""
from copy import deepcopy
import math
import re
import unittest
from unittest.mock import patch

from specpilot.admission import AdmissionGate, TenantLimit
from specpilot.service_metrics import CONTENT_TYPE, ServiceMetrics


PREFIX = "specpilot_service_"


def status(tenant_ids=()):
    limits = {alias: TenantLimit(1, 2, 60, 5) for alias in tenant_ids}
    gate = AdmissionGate(2, 3, tenant_limits=limits or None)
    result = {"status": "running", "admission": gate.snapshot(), "counters": {}}
    if tenant_ids:
        result["tenant_counters"] = {alias: {} for alias in tenant_ids}
        result["access"] = {"mode": "bearer", "counters": {}}
    return result


def parse(data):
    """Small independent parser: reject duplicate samples and unsafe labels."""
    result, types = {}, {}
    for line in data.decode("ascii").splitlines():
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split(" ")
            if name in types:
                raise AssertionError("duplicate TYPE")
            types[name] = kind
        elif not line.startswith("#"):
            match = re.fullmatch(r'([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})? ([^ ]+)', line)
            if match is None:
                raise AssertionError("invalid metric sample")
            name, raw_labels, raw_value = match.groups()
            labels = {}
            for item in raw_labels.split(",") if raw_labels else ():
                label = re.fullmatch(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"\\\n]*)"', item)
                if label is None or label[1] in labels:
                    raise AssertionError("invalid or duplicate label")
                labels[label[1]] = label[2]
            key = (name, tuple(sorted(labels.items())))
            if key in result:
                raise AssertionError("duplicate metric sample")
            value = float(raw_value)
            if not math.isfinite(value):
                raise AssertionError("nonfinite metric sample")
            result[key] = value
    return result, types


def sample(samples, name, **labels):
    if "tenant_id" in labels:
        name = "tenant_" + name
    return samples[(PREFIX + name, tuple(sorted(labels.items())))]


class ServiceMetricsTests(unittest.TestCase):
    def test_histogram_hand_counted_inclusive_buckets_and_terminal_totals(self):
        metrics = ServiceMetrics()
        for elapsed in (0, .005, .006, .05, .5, 2.5, 61, 3601):
            metrics.observe_request("completed", elapsed)
        metrics.observe_request("timeout", .1)
        metrics.observe_request("cancelled", 1)
        rendered = metrics.render(status())
        samples, types = parse(rendered)
        expected = {
            "0.005": 2, "0.01": 3, "0.025": 3, "0.05": 4,
            "0.1": 4, "0.25": 4, "0.5": 5, "1": 5,
            "2.5": 6, "5": 6, "10": 6, "30": 6, "60": 6,
            "300": 7, "3600": 7, "+Inf": 8,
        }
        actual = {dict(labels)["le"]: value for (name, labels), value in samples.items()
                  if name == PREFIX + "request_duration_seconds_bucket"
                  and dict(labels).get("outcome") == "completed"}
        self.assertEqual(actual, expected)
        self.assertEqual(sample(samples, "request_duration_seconds_count", outcome="completed"), 8)
        self.assertAlmostEqual(sample(samples, "request_duration_seconds_sum", outcome="completed"), 3665.061)
        self.assertEqual(sample(samples, "request_duration_seconds_bucket", outcome="timeout", le="0.05"), 0)
        self.assertEqual(sample(samples, "request_duration_seconds_bucket", outcome="timeout", le="0.1"), 1)
        self.assertEqual(sample(samples, "request_duration_seconds_count", outcome="cancelled"), 1)
        self.assertEqual(sample(samples, "request_duration_seconds_count", outcome="network_error"), 0)
        self.assertEqual(sum(value for (name, _), value in samples.items()
                             if name == PREFIX + "request_duration_seconds_count"), 10)
        self.assertEqual({dict(labels)["outcome"] for name, labels in samples
                          if name == PREFIX + "request_duration_seconds_count"}, {
            "completed", "admission_rejected", "quota_rejected", "client_queue_timeout",
            "invalid_request", "service_unavailable", "http_error", "protocol_error",
            "incomplete_stream", "timeout", "network_error", "cancelled", "internal_error",
        })
        self.assertEqual(types[PREFIX + "request_duration_seconds"], "histogram")
        self.assertEqual(CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")
        self.assertTrue(rendered.endswith(b"\n"))
        self.assertFalse(any("tenant_id" in dict(labels) for _, labels in samples))

    def test_tenant_histograms_also_update_global_and_never_cross_attribute(self):
        metrics = ServiceMetrics(["beta", "alpha"])
        for outcome, elapsed, alias in (("completed", .01, "alpha"),
                                         ("completed", .1, "alpha"),
                                         ("completed", .25, "beta"),
                                         ("timeout", 5, "beta")):
            metrics.observe_request(outcome, elapsed, alias)
        samples, _ = parse(metrics.render(status(("alpha", "beta"))))
        for alias, count, total in ((None, 3, .36), ("alpha", 2, .11), ("beta", 1, .25)):
            labels = {"outcome": "completed"}
            if alias:
                labels["tenant_id"] = alias
            self.assertEqual(sample(samples, "request_duration_seconds_count", **labels), count)
            self.assertEqual(sample(samples, "request_duration_seconds_bucket", le="+Inf", **labels), count)
            self.assertAlmostEqual(sample(samples, "request_duration_seconds_sum", **labels), total)
        self.assertEqual(sample(samples, "request_duration_seconds_count", outcome="timeout"), 1)
        self.assertEqual(sample(samples, "request_duration_seconds_count", outcome="timeout", tenant_id="alpha"), 0)
        self.assertEqual(sample(samples, "request_duration_seconds_count", outcome="timeout", tenant_id="beta"), 1)
        self.assertTrue(all("tenant_id" not in dict(labels) for name, labels in samples
                            if name.startswith(PREFIX + "request_duration_seconds")))
        self.assertTrue(all("tenant_id" in dict(labels) for name, labels in samples
                            if name.startswith(PREFIX + "tenant_request_duration_seconds")))

    def test_histogram_count_sum_and_every_bucket_are_monotone(self):
        metrics = ServiceMetrics(["alpha"])
        snapshot = status(("alpha",))
        previous, _ = parse(metrics.render(snapshot))
        for duration in (0, .005, .01, .2, 1, 1e6):
            metrics.observe_request("completed", duration, "alpha")
            current, _ = parse(metrics.render(snapshot))
            self.assertEqual(set(previous), set(current))
            for key in previous:
                if "request_duration_seconds" in key[0]:
                    self.assertGreaterEqual(current[key], previous[key])
            previous = current
        self.assertEqual(sample(previous, "request_duration_seconds_count", outcome="completed"), 6)

    def test_snapshot_counters_gauges_caps_and_access_are_exact(self):
        snapshot = status(("alpha", "beta"))
        snapshot["counters"].update(requests_seen=8, requests_completed=5, requests_failed=2,
                                    rate_limited=1, tenant_capacity=2)
        snapshot["tenant_counters"]["alpha"].update(requests_seen=6, requests_completed=4)
        snapshot["admission"].update(active=2, queued=1, live_tickets=3, admitted=7,
                                     released=4, peak_active=2, peak_queued=3)
        snapshot["admission"]["tenants"]["alpha"].update(active=1, queued=1, live_tickets=2,
                                                         rejected_rate_limited=3)
        snapshot["access"]["counters"].update(authentication_failed=4, authenticated_metrics=9)
        before = deepcopy(snapshot)
        samples, types = parse(ServiceMetrics(["alpha", "beta"]).render(snapshot))
        self.assertEqual(snapshot, before)
        for name, value in (("requests_seen_total", 8), ("requests_completed_total", 5),
                            ("requests_failed_total", 2), ("rate_limited_total", 1),
                            ("tenant_capacity_total", 2), ("admission_active", 2),
                            ("admission_queued", 1), ("admission_live_tickets", 3),
                            ("admission_max_active", 2), ("admission_max_queued", 3),
                            ("admission_max_live_tickets", 5), ("admission_admitted_total", 7),
                            ("admission_released_total", 4), ("admission_peak_active", 2),
                            ("admission_peak_queued", 3), ("access_authentication_failed_total", 4),
                            ("access_authenticated_metrics_total", 9)):
            self.assertEqual(sample(samples, name), value, name)
        for name, value in (("requests_seen_total", 6), ("requests_completed_total", 4),
                            ("admission_active", 1), ("admission_queued", 1),
                            ("admission_live_tickets", 2), ("admission_max_active", 1),
                            ("admission_max_queued", 2), ("admission_max_live_tickets", 3),
                            ("admission_rejected_rate_limited_total", 3),
                            ("admission_requests_per_minute", 60), ("admission_burst", 5)):
            self.assertEqual(sample(samples, name, tenant_id="alpha"), value, name)
        for name, kind in types.items():
            if name.endswith("_total"):
                self.assertEqual(kind, "counter")
        self.assertEqual(types[PREFIX + "admission_peak_active"], "gauge")
        self.assertFalse(any(name.startswith(PREFIX + "access_") and labels
                             for name, labels in samples))

    def test_readiness_and_fixed_lifecycle_states(self):
        metrics = ServiceMetrics()
        for lifecycle in ("starting", "running", "draining", "closed", "failed"):
            for accepting in (False, True):
                snapshot = status()
                snapshot["status"] = lifecycle
                snapshot["admission"]["accepting"] = accepting
                samples, _ = parse(metrics.render(snapshot))
                self.assertEqual(sample(samples, "ready"), int(lifecycle == "running" and accepting))
                self.assertEqual(sample(samples, "admission_accepting"), int(accepting))
                states = {dict(labels)["state"]: value for (name, labels), value in samples.items()
                          if name == PREFIX + "lifecycle"}
                self.assertEqual(sum(states.values()), 1)
                self.assertEqual(states[lifecycle], 1)
                self.assertEqual(len(states), 5)

    def test_invalid_observations_are_atomic_and_errors_do_not_echo_input(self):
        metrics = ServiceMetrics(["alpha"])
        snapshot = status(("alpha",))
        before = metrics.render(snapshot)
        secret = 'private-secret\nforged_metric{label="secret"} 99'
        bad = [(value, 1, "alpha") for value in (None, [], True, "not_started", secret)]
        bad += [("completed", value, "alpha") for value in (
            None, True, -1, float("nan"), float("inf"), float("-inf"), "1", secret, 10**1000)]
        bad += [("completed", 1, value) for value in (None, [], True, "unknown", secret)]
        for args in bad:
            with self.subTest(args=args):
                with self.assertRaises(ValueError) as caught:
                    metrics.observe_request(*args)
                self.assertNotIn(secret, str(caught.exception))
                self.assertEqual(metrics.render(snapshot), before)
        local = ServiceMetrics()
        with self.assertRaises(ValueError):
            local.observe_request("completed", 1, "alpha")

    def test_duration_sum_overflow_is_atomic_across_global_and_tenant(self):
        metrics = ServiceMetrics(["alpha", "beta"])
        snapshot = status(("alpha", "beta"))
        metrics.observe_request("completed", 1e308, "alpha")
        before = metrics.render(snapshot)
        with self.assertRaisesRegex(ValueError, "sum must remain finite"):
            metrics.observe_request("completed", 1e308, "beta")
        self.assertEqual(metrics.render(snapshot), before)
        samples, _ = parse(before)
        self.assertEqual(sample(samples, "request_duration_seconds_count", outcome="completed"), 1)
        self.assertEqual(sample(samples, "request_duration_seconds_count", outcome="completed", tenant_id="beta"), 0)

    def test_aliases_are_copied_sorted_unique_ascii_and_bounded(self):
        aliases = ["beta", "alpha"]
        metrics = ServiceMetrics(aliases)
        aliases.append("other")
        self.assertEqual(metrics.render(status(("alpha", "beta"))),
                         ServiceMetrics(["alpha", "beta"]).render(status(("alpha", "beta"))))
        for aliases in (None, "alpha", b"alpha", ["alpha", "alpha"], [True], [1], [[]],
                        [""], ["_private"], ["a\n"], ["私密"], ["x" * 65],
                        [f"t{i}" for i in range(129)]):
            with self.subTest(aliases=aliases):
                with self.assertRaises(ValueError):
                    ServiceMetrics(aliases)
        consumed = []
        def unbounded():
            index = 0
            while True:
                consumed.append(index)
                yield f"t{index}"
                index += 1
        with self.assertRaises(ValueError):
            ServiceMetrics(unbounded())
        self.assertEqual(len(consumed), 129)
        maximum = tuple(f"t{i}" for i in range(128))
        samples, types = parse(ServiceMetrics(maximum).render(status(maximum)))
        self.assertEqual(len(samples), 34453)
        self.assertEqual(len(types), 74)

    def test_legacy_local_cardinality_is_fixed_across_observations(self):
        metrics = ServiceMetrics()
        before, types = parse(metrics.render(status()))
        for _ in range(1000):
            metrics.observe_request("completed", .01)
        after, later_types = parse(metrics.render(status()))
        self.assertEqual(set(before), set(after))
        self.assertEqual(types, later_types)
        self.assertEqual(len(after), 277)
        self.assertEqual(len(types), 40)
        allowed_labels = {"outcome", "le", "state"}
        self.assertTrue(all(set(dict(labels)) <= allowed_labels for _, labels in after))

    def test_unknown_tenant_snapshot_is_rejected_and_never_emitted(self):
        metrics = ServiceMetrics(["alpha"])
        for field in ("admission", "tenant_counters"):
            snapshot = status(("alpha",))
            tenants = snapshot["admission"]["tenants"] if field == "admission" else snapshot[field]
            tenants["private-unconfigured-alias"] = tenants.pop("alpha")
            with self.assertRaises(ValueError) as caught:
                metrics.render(snapshot)
            self.assertNotIn("private-unconfigured-alias", str(caught.exception))
        with self.assertRaises(ValueError):
            ServiceMetrics().render(status(("alpha",)))

    def test_unsupported_metadata_and_counter_names_never_become_labels_or_text(self):
        metrics = ServiceMetrics(["alpha"])
        snapshot = status(("alpha",))
        before = metrics.render(snapshot)
        secret = 'private-secret\nforged_metric{label="private-secret"} 99'
        snapshot.update(run_id=secret, request_id=secret, failure=secret,
                        prompt=secret, model=secret, upstream_base_url="http://private.invalid/secret",
                        token_sha256=secret, authorization=secret)
        for mapping in (snapshot["counters"], snapshot["admission"], snapshot["access"],
                        snapshot["access"]["counters"], snapshot["tenant_counters"]["alpha"],
                        snapshot["admission"]["tenants"]["alpha"]):
            mapping[secret] = secret
        self.assertEqual(metrics.render(snapshot), before)
        self.assertNotIn(b"private", before)

    def test_known_counters_and_gauges_reject_nonfinite_negative_or_injected_values(self):
        metrics = ServiceMetrics(["alpha"])
        paths = (
            ("counters", "requests_seen"), ("admission", "active"),
            ("admission", "reserved"), ("admission", "max_active"),
            ("access", "counters", "authenticated_metrics"),
            ("tenant_counters", "alpha", "requests_failed"),
            ("admission", "tenants", "alpha", "burst"),
        )
        for path in paths:
            for value in (float("nan"), float("inf"), float("-inf"), -1, True, 1.0,
                          None, 2**63, "1\nforged_metric 99"):
                with self.subTest(path=path, value=value):
                    snapshot = status(("alpha",))
                    target = snapshot
                    for key in path[:-1]:
                        target = target[key]
                    target[path[-1]] = value
                    with self.assertRaises(ValueError) as caught:
                        metrics.render(snapshot)
                    self.assertNotIn("forged_metric", str(caught.exception))

    def test_invalid_lifecycle_and_snapshot_types_are_rejected(self):
        metrics = ServiceMetrics()
        for value in (None, [], {}, "secret\ninjected 1"):
            with self.assertRaises(ValueError):
                metrics.render(value)
        for value in (None, [], True, "secret\ninjected 1"):
            snapshot = status()
            snapshot["status"] = value
            with self.assertRaises(ValueError) as caught:
                metrics.render(snapshot)
            self.assertNotIn("secret", str(caught.exception))
        snapshot = status()
        snapshot["admission"]["accepting"] = 1
        with self.assertRaises(ValueError):
            metrics.render(snapshot)

    def test_render_is_memory_only_and_has_no_optional_dependencies(self):
        metrics = ServiceMetrics()
        snapshot = status()
        with patch("builtins.open", side_effect=AssertionError("file read")), \
                patch("socket.create_connection", side_effect=AssertionError("network call")):
            metrics.observe_request("completed", .5)
            samples, _ = parse(metrics.render(snapshot))
        self.assertEqual(sample(samples, "request_duration_seconds_count", outcome="completed"), 1)


if __name__ == "__main__":
    unittest.main()
