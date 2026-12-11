"""Public bundle contracts and independent fixtures for real promtool execution.

The normal CPU suite needs only the standard library. The real-stack validator
serializes ``promtool_rule_fixture()`` beside the shipped rules and runs it with
the pinned Prometheus image; no Python imitation of PromQL is used as evidence.
"""
from configparser import ConfigParser
import json
from pathlib import PurePosixPath
import re
import unittest
from unittest.mock import patch

from specpilot.admission import AdmissionGate, TenantLimit
from specpilot.service_metrics import ServiceMetrics, TERMINAL_OUTCOMES
from specpilot.service_monitoring import monitoring_files


_LABELS = 'job="specpilot-service",instance="127.0.0.1:18080"'
_ANNOTATIONS = {
    "SpecPilotScrapeUnavailable": {
        "summary": "SpecPilot metrics scrape is unavailable",
        "description": "The local gateway scrape has failed for 15 seconds. Check the service and metrics credential file.",
    },
    "SpecPilotAdmissionUnavailable": {
        "summary": "SpecPilot admission is unavailable",
        "description": "The gateway is reachable but has not accepted admission for 15 seconds. Readiness does not probe the upstream.",
    },
    "SpecPilotRequestFailures": {
        "summary": "SpecPilot request failure rate is elevated",
        "description": "For 30 seconds, failures exceeded 20 percent of completed plus failed requests and 0.1 failures per second over 2 minutes.",
    },
    "SpecPilotQueueSaturated": {
        "summary": "SpecPilot admission queue is full",
        "description": "The configured nonzero waiting queue has remained full for 30 seconds while admission is ready.",
    },
}


def _series(name, values, labels=""):
    return {"series": name + "{" + _LABELS + ("," + labels if labels else "") + "}", "values": values}


def _alert(name, when, firing=False):
    expected = []
    if firing:
        labels = {"job": "specpilot-service", "service": "specpilot",
                  "severity": "critical" if name == "SpecPilotScrapeUnavailable" else "warning"}
        if name != "SpecPilotRequestFailures":
            labels["instance"] = "127.0.0.1:18080"
        expected = [{"exp_labels": labels, "exp_annotations": _ANNOTATIONS[name]}]
    return {"alertname": name, "eval_time": when, "exp_alerts": expected}


def _sample(name, value, labels=""):
    return {"labels": name + '{job="specpilot-service"' + ("," + labels if labels else "") + "}", "value": value}


def promtool_rule_fixture():
    """Return independent synthetic cases; write as JSON beside ``rules.yml``.

    A real ``promtool test rules rule-tests.yml`` is the required integration
    gate. Expressions and expected samples below are hand specified, not read
    back from the implementation being checked. All times use the shipped 5s
    cadence and 15s/30s alert holds.
    """
    complete = "specpilot_service_requests_completed_total"
    failed = "specpilot_service_requests_failed_total"
    cases = [
        {
            "name": "scrape outage remains pending then fires and recovers",
            "interval": "5s", "input_series": [_series("up", "1 0 0 0 0 1 1")],
            "alert_rule_test": [_alert("SpecPilotScrapeUnavailable", "15s"),
                                _alert("SpecPilotScrapeUnavailable", "20s", True),
                                _alert("SpecPilotScrapeUnavailable", "25s")],
        },
        {
            "name": "readiness loss requires reachable scrape and recovers",
            "interval": "5s", "input_series": [
                _series("up", "1 1 1 1 1 1 1"),
                _series("specpilot_service_ready", "1 0 0 0 0 1 1")],
            "alert_rule_test": [_alert("SpecPilotAdmissionUnavailable", "15s"),
                                _alert("SpecPilotAdmissionUnavailable", "20s", True),
                                _alert("SpecPilotAdmissionUnavailable", "25s")],
        },
        {
            "name": "brief scrape outage never fires",
            "interval": "5s", "input_series": [_series("up", "1 0 0 1 1 1 1")],
            "alert_rule_test": [_alert("SpecPilotScrapeUnavailable", "10s"),
                                _alert("SpecPilotScrapeUnavailable", "15s"),
                                _alert("SpecPilotScrapeUnavailable", "30s")],
        },
        {
            "name": "scrape loss covers missing readiness metric",
            "interval": "5s", "input_series": [_series("up", "0 0 0 0 0 1")],
            "alert_rule_test": [_alert("SpecPilotScrapeUnavailable", "15s", True),
                                _alert("SpecPilotAdmissionUnavailable", "15s"),
                                _alert("SpecPilotScrapeUnavailable", "25s")],
        },
        {
            "name": "stale nonready metric does not duplicate scrape outage",
            "interval": "5s", "input_series": [_series("up", "0x8"),
                                                     _series("specpilot_service_ready", "0x8")],
            "alert_rule_test": [_alert("SpecPilotAdmissionUnavailable", "30s"),
                                _alert("SpecPilotScrapeUnavailable", "30s", True)],
        },
        {
            "name": "sustained request failures fire then recover",
            "interval": "5s", "input_series": [
                _series(complete, "0+5x80"), _series(failed, "0+5x36 180x44")],
            "alert_rule_test": [_alert("SpecPilotRequestFailures", "3m", True),
                                _alert("SpecPilotRequestFailures", "6m")],
            "promql_expr_test": [
                {"expr": "specpilot_service:request_failures:ratio2m", "eval_time": "3m",
                 "exp_samples": [_sample("specpilot_service:request_failures:ratio2m", 0.5)]},
                {"expr": "specpilot_service:requests_failed:rate2m", "eval_time": "6m",
                 "exp_samples": [_sample("specpilot_service:requests_failed:rate2m", 0)]},
            ],
        },
        {
            "name": "failure fraction alone cannot page at low traffic",
            "interval": "5s", "input_series": [_series(complete, "0x60"),
                _series(failed, " ".join(str(index // 4) for index in range(61)))],
            "alert_rule_test": [_alert("SpecPilotRequestFailures", "4m")],
            "promql_expr_test": [
                {"expr": "specpilot_service:request_failures:ratio2m", "eval_time": "4m",
                 "exp_samples": [_sample("specpilot_service:request_failures:ratio2m", 1)]},
            ],
        },
        {
            "name": "failure rate alone cannot page with small failure fraction",
            "interval": "5s", "input_series": [_series(complete, "0+10x60"), _series(failed, "0+1x60")],
            "alert_rule_test": [_alert("SpecPilotRequestFailures", "4m")],
        },
        {
            "name": "counter resets preserve failure fraction and alert",
            "interval": "5s", "input_series": [
                _series(complete, "0+5x23 0+5x37"), _series(failed, "0+5x23 0+5x37")],
            "alert_rule_test": [_alert("SpecPilotRequestFailures", "3m", True)],
            "promql_expr_test": [
                {"expr": "specpilot_service:request_failures:ratio2m", "eval_time": "3m",
                 "exp_samples": [_sample("specpilot_service:request_failures:ratio2m", 0.5)]},
            ],
        },
        {
            "name": "nonzero full queue fires and recovers",
            "interval": "5s", "input_series": [
                _series("specpilot_service_ready", "1x10"),
                _series("specpilot_service_admission_max_queued", "2x10"),
                _series("specpilot_service_admission_queued", "0 2 2 2 2 2 2 2 2 1 1")],
            "alert_rule_test": [_alert("SpecPilotQueueSaturated", "30s"),
                                _alert("SpecPilotQueueSaturated", "35s", True),
                                _alert("SpecPilotQueueSaturated", "45s")],
        },
        {
            "name": "disabled waiting queue is never saturated",
            "interval": "5s", "input_series": [
                _series("specpilot_service_ready", "1x10"),
                _series("specpilot_service_admission_max_queued", "0x10"),
                _series("specpilot_service_admission_queued", "0x10")],
            "alert_rule_test": [_alert("SpecPilotQueueSaturated", "45s")],
        },
    ]
    histogram_series = []
    for prefix, alias, increments in (("", "", (9, 10, 10)),
                                      ("tenant_", 'tenant_id="alpha",', (4, 5, 5)),
                                      ("tenant_", 'tenant_id="beta",', (5, 5, 5))):
        for bound, increment in zip(("1", "2", "+Inf"), increments):
            histogram_series.append(_series("specpilot_service_" + prefix + "request_duration_seconds_bucket",
                                            f"0+{increment}x48", alias + f'outcome="completed",le="{bound}"'))
    for bound, increment in (("1", 0), ("2", 0), ("5", 5), ("+Inf", 5)):
        histogram_series.append(_series("specpilot_service_request_duration_seconds_bucket",
                                        f"0+{increment}x48", f'outcome="timeout",le="{bound}"'))
    cases.append({
        "name": "global tenant and outcome recordings stay distinct",
        "interval": "5s", "input_series": [
            _series(complete, "0+10x48"), _series(failed, "0+5x48"),
            _series("specpilot_service_tenant_requests_completed_total", "0+5x48", 'tenant_id="alpha"'),
            _series("specpilot_service_tenant_requests_completed_total", "0+5x48", 'tenant_id="beta"'),
            *histogram_series,
        ],
        "promql_expr_test": [
            {"expr": "specpilot_service:requests_completed:rate2m", "eval_time": "3m",
             "exp_samples": [_sample("specpilot_service:requests_completed:rate2m", 2)]},
            {"expr": "specpilot_service:tenant_requests_completed:rate2m", "eval_time": "3m",
             "exp_samples": [_sample("specpilot_service:tenant_requests_completed:rate2m", 1, 'tenant_id="alpha"'),
                             _sample("specpilot_service:tenant_requests_completed:rate2m", 1, 'tenant_id="beta"')]},
            # Histogram interpolation can differ by a few floating-point ULPs.
            # Normalize only test comparisons to integer nanoseconds (at most
            # half a nanosecond of rounding); shipped recordings stay unchanged.
            # Hand-derived seconds are 1.5, 4.85, 1.75 and 0.95. PromQL arithmetic
            # drops the metric name, so expected labels deliberately omit it.
            {"expr": "round(specpilot_service:request_duration_seconds:p95_2m * 1e9)", "eval_time": "3m",
             "exp_samples": [_sample("", 1_500_000_000, 'outcome="completed"'),
                             _sample("", 4_850_000_000, 'outcome="timeout"')]},
            {"expr": "round(specpilot_service:tenant_request_duration_seconds:p95_2m * 1e9)", "eval_time": "3m",
             "exp_samples": [_sample("", 1_750_000_000, 'outcome="completed",tenant_id="alpha"'),
                             _sample("", 950_000_000, 'outcome="completed",tenant_id="beta"')]},
        ],
    })
    return {"rule_files": ["rules.yml"], "evaluation_interval": "5s", "fuzzy_compare": True,
            "group_eval_order": ["specpilot-service"], "tests": cases}


class ServiceMonitoringTests(unittest.TestCase):
    def setUp(self):
        self.files = monitoring_files()
        self.prometheus = json.loads(self.files["prometheus/prometheus.yml"])
        self.rules = json.loads(self.files["prometheus/rules.yml"])["groups"][0]["rules"]
        self.dashboard = json.loads(self.files["grafana/dashboards/specpilot.json"])
        self.ini = ConfigParser(interpolation=None)
        self.ini.read_string(self.files["grafana/grafana.ini"])

    def test_public_file_contract_is_bounded_deterministic_and_has_no_io(self):
        expected = {"prometheus/prometheus.yml", "prometheus/rules.yml", "grafana/grafana.ini",
                    "grafana/provisioning/datasources/specpilot.yml",
                    "grafana/provisioning/dashboards/specpilot.yml", "grafana/dashboards/specpilot.json"}
        self.assertEqual(set(self.files), expected)
        with patch("builtins.open", side_effect=AssertionError("must not read files")), \
                patch.dict("os.environ", {"GF_SECURITY_ADMIN_PASSWORD": "private-password-sentinel",
                                          "SPECPILOT_ADMIN_TOKEN": "private-token-sentinel"}):
            self.assertEqual(monitoring_files(), self.files)
        combined = "".join(self.files.values())
        self.assertLess(len(combined.encode("utf-8")), 64 * 1024)
        self.assertNotIn("private-password-sentinel", combined)
        self.assertNotIn("private-token-sentinel", combined)
        for path, content in self.files.items():
            self.assertFalse(PurePosixPath(path).is_absolute())
            self.assertNotIn("..", PurePosixPath(path).parts)
            self.assertTrue(content.endswith("\n"))
            self.assertNotIn("\x00", content)
            if not path.endswith(".ini"):
                self.assertIsInstance(json.loads(content), dict)

    def test_ports_are_validated_before_rendering_without_echoing_input(self):
        sentinel = "secret\n[server]\nhttp_addr=0.0.0.0"
        for field in ("gateway_port", "prometheus_port", "grafana_port"):
            for value in (True, False, None, 0, -1, 65536, 1.0, [], {}, sentinel):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError) as caught:
                    monitoring_files(**{field: value})
                self.assertNotIn(sentinel, str(caught.exception))
        for kwargs in ({"gateway_port": 19090}, {"prometheus_port": 13000}, {"grafana_port": 18080}):
            with self.assertRaisesRegex(ValueError, "distinct"):
                monitoring_files(**kwargs)
        for ports in ((1, 2, 3), (65533, 65534, 65535)):
            result = monitoring_files(gateway_port=ports[0], prometheus_port=ports[1], grafana_port=ports[2])
            config = json.loads(result["prometheus/prometheus.yml"])
            self.assertEqual(config["scrape_configs"][0]["static_configs"][0]["targets"], [f"127.0.0.1:{ports[0]}"])
            self.assertIn(f"http_port = {ports[2]}\n", result["grafana/grafana.ini"])
            datasource = json.loads(result["grafana/provisioning/datasources/specpilot.yml"])["datasources"][0]
            self.assertEqual(datasource["url"], f"http://127.0.0.1:{ports[1]}")

    def test_prometheus_has_one_local_authenticated_bounded_scrape(self):
        self.assertEqual(set(self.prometheus), {"global", "rule_files", "scrape_configs"})
        self.assertEqual(self.prometheus["global"], {
            "scrape_interval": "5s", "evaluation_interval": "5s", "scrape_timeout": "4s"})
        self.assertEqual(self.prometheus["rule_files"], ["/etc/specpilot-monitoring/prometheus/rules.yml"])
        self.assertEqual(len(self.prometheus["scrape_configs"]), 1)
        scrape = self.prometheus["scrape_configs"][0]
        self.assertEqual(scrape["job_name"], "specpilot-service")
        self.assertEqual(scrape["metrics_path"], "/metrics")
        self.assertEqual(scrape["authorization"], {"type": "Bearer", "credentials_file": "/run/secrets/service-admin-token"})
        self.assertEqual(scrape["static_configs"], [{"targets": ["127.0.0.1:18080"]}])
        for flag in ("follow_redirects", "proxy_from_environment", "honor_labels"):
            self.assertFalse(scrape[flag])
        self.assertEqual(scrape["sample_limit"], 40000)
        self.assertEqual(scrape["body_size_limit"], "16MB")
        self.assertEqual(scrape["label_limit"], 8)

    def test_grafana_uses_local_auth_file_secret_and_disables_external_features(self):
        self.assertEqual(self.ini["server"]["http_addr"], "127.0.0.1")
        self.assertEqual(self.ini["server"]["http_port"], "13000")
        self.assertEqual(self.ini["server"]["root_url"], "http://127.0.0.1:13000/")
        self.assertEqual(self.ini["security"]["admin_password"], "$__file{/run/secrets/grafana-admin-password}")
        self.assertEqual(self.ini["security"]["data_source_proxy_whitelist"], "127.0.0.1:19090")
        self.assertEqual(self.ini["paths"]["data"], "/var/lib/grafana")
        self.assertEqual(self.ini["paths"]["provisioning"], "/etc/specpilot-monitoring/grafana/provisioning")
        for section, fields in {
            "auth.anonymous": ("enabled",), "users": ("allow_sign_up", "allow_org_create", "viewers_can_edit"),
            "analytics": ("enabled", "reporting_enabled", "check_for_updates", "check_for_plugin_updates", "feedback_links_enabled"),
            "plugins": ("preinstall_auto_update", "plugin_admin_enabled", "plugin_admin_external_manage_enabled", "public_key_retrieval_on_startup"),
            "plugins_marketplace": ("renewal_enabled",), "public_dashboards": ("enabled",),
            "snapshots": ("enabled", "external_enabled", "public_mode"), "unified_alerting": ("enabled",),
        }.items():
            for field in fields:
                self.assertFalse(self.ini.getboolean(section, field), (section, field))
        self.assertTrue(self.ini.getboolean("auth.basic", "enabled"))
        self.assertTrue(self.ini.getboolean("security", "disable_gravatar"))
        self.assertTrue(self.ini.getboolean("plugins", "preinstall_disabled"))
        self.assertTrue(self.ini.getboolean("plugins", "public_key_retrieval_disabled"))
        self.assertEqual(self.ini["plugins"]["preinstall"], "")
        self.assertEqual(self.ini["plugins"]["preinstall_sync"], "")

    def test_provisioning_is_fixed_local_and_contains_no_gateway_credentials(self):
        datasource = json.loads(self.files["grafana/provisioning/datasources/specpilot.yml"])["datasources"]
        self.assertEqual(len(datasource), 1)
        self.assertEqual(datasource[0]["uid"], "specpilot-prometheus")
        self.assertEqual(datasource[0]["url"], "http://127.0.0.1:19090")
        self.assertEqual(datasource[0]["access"], "proxy")
        self.assertFalse(datasource[0]["basicAuth"])
        self.assertFalse(datasource[0]["editable"])
        self.assertNotIn("secureJsonData", datasource[0])
        self.assertNotIn("httpHeaderName1", datasource[0]["jsonData"])
        self.assertEqual(datasource[0]["jsonData"]["timeInterval"], "5s")
        provider = json.loads(self.files["grafana/provisioning/dashboards/specpilot.yml"])["providers"][0]
        self.assertEqual(provider["options"]["path"], "/etc/specpilot-monitoring/grafana/dashboards")
        self.assertFalse(provider["allowUiUpdates"])
        self.assertTrue(provider["disableDeletion"])

    def test_all_referenced_metrics_exist_and_scrape_bounds_cover_maximum_tenants(self):
        aliases = tuple(f"tenant-{index:03d}" for index in range(128))
        gate = AdmissionGate(2, 3, tenant_limits={alias: TenantLimit(1, 2, 60, 5) for alias in aliases})
        rendered = ServiceMetrics(aliases).render({"status": "running", "admission": gate.snapshot(),
            "counters": {}, "tenant_counters": {alias: {} for alias in aliases}})
        lines = [line for line in rendered.decode("ascii").splitlines() if not line.startswith("#")]
        metric_names = {line.split("{", 1)[0].split(" ", 1)[0] for line in lines}
        metric_names.update(rule["record"] for rule in self.rules if "record" in rule)
        queries = [rule["expr"] for rule in self.rules]
        queries += [target["expr"] for panel in self.dashboard["panels"] for target in panel["targets"]]
        queries.append(self.dashboard["templating"]["list"][0]["definition"])
        for query in queries:
            refs = set(re.findall(r"\b(specpilot_service(?:_|:)[A-Za-z0-9_:]+)", query))
            self.assertLessEqual(refs, metric_names, query)
        self.assertLess(len(lines), self.prometheus["scrape_configs"][0]["sample_limit"])
        self.assertLess(len(rendered), 16 * 1024 * 1024)

    def test_alert_thresholds_and_aggregate_recordings_are_explicit(self):
        alerts = {rule["alert"]: rule for rule in self.rules if "alert" in rule}
        self.assertEqual(set(alerts), set(_ANNOTATIONS))
        self.assertEqual(alerts["SpecPilotScrapeUnavailable"]["expr"], 'up{job="specpilot-service"} == 0')
        self.assertEqual(alerts["SpecPilotScrapeUnavailable"]["for"], "15s")
        self.assertEqual(alerts["SpecPilotAdmissionUnavailable"]["for"], "15s")
        self.assertIn('up{job="specpilot-service"} == 1', alerts["SpecPilotAdmissionUnavailable"]["expr"])
        self.assertIn('specpilot_service_admission_max_queued{job="specpilot-service"} > 0', alerts["SpecPilotQueueSaturated"]["expr"])
        failure = alerts["SpecPilotRequestFailures"]
        self.assertEqual(failure["for"], "30s")
        self.assertIn("> 0.2", failure["expr"])
        self.assertIn("> 0.1", failure["expr"])
        for name, alert in alerts.items():
            self.assertEqual(alert["annotations"], _ANNOTATIONS[name])
            self.assertEqual(set(alert["labels"]), {"service", "severity"})
        records = {rule["record"]: rule["expr"] for rule in self.rules if "record" in rule}
        self.assertEqual(len(records), 7)
        for name, expr in records.items():
            if ":tenant_" in name:
                self.assertIn("tenant_id", expr)
                self.assertIn("specpilot_service_tenant_", expr)
            else:
                self.assertNotIn("specpilot_service_tenant_", expr)
                self.assertNotIn("tenant_id", expr)
            if "p95" in name:
                self.assertIn("histogram_quantile(0.95", expr)
                self.assertIn("outcome, le", expr)
                self.assertIn("rate(", expr)

    def test_dashboard_is_bounded_provisioned_and_uses_safe_tenant_controls(self):
        dashboard = self.dashboard
        self.assertEqual(dashboard["uid"], "specpilot-service")
        self.assertFalse(dashboard["editable"])
        self.assertEqual(dashboard["links"], [])
        self.assertEqual(dashboard["annotations"], {"list": []})
        self.assertEqual(len(dashboard["panels"]), 14)
        self.assertEqual(len({panel["id"] for panel in dashboard["panels"]}), 14)
        for panel in dashboard["panels"]:
            self.assertIn(panel["type"], {"timeseries", "stat", "table"})
            self.assertEqual(panel["datasource"], {"type": "prometheus", "uid": "specpilot-prometheus"})
            self.assertLessEqual(len(panel["targets"]), 8)
            self.assertLessEqual(panel["maxDataPoints"], 600)
            for target in panel["targets"]:
                self.assertEqual(target["datasource"], panel["datasource"])
                if panel["id"] >= 9:
                    self.assertIn('tenant_id=~"${tenant:regex}"', target["expr"])
                else:
                    self.assertNotIn("tenant_id", target["expr"])
        tenant, outcome = dashboard["templating"]["list"]
        self.assertEqual(tenant["name"], "tenant")
        self.assertEqual(tenant["type"], "query")
        self.assertEqual(tenant["regex"], "/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/")
        self.assertEqual(tenant["definition"], 'label_values(specpilot_service_tenant_admission_active{job="specpilot-service"}, tenant_id)')
        self.assertEqual(outcome["type"], "custom")
        self.assertEqual(tuple(outcome["query"].split(",")), TERMINAL_OUTCOMES)
        self.assertTrue(all(variable["skipUrlSync"] for variable in (tenant, outcome)))
        self.assertNotIn("http", self.files["grafana/dashboards/specpilot.json"].replace("http_error", ""))

    def test_promtool_fixture_covers_every_alert_fire_and_recovery_and_p95(self):
        fixture = promtool_rule_fixture()
        self.assertEqual(json.loads(json.dumps(fixture)), fixture)
        self.assertEqual(fixture["rule_files"], ["rules.yml"])
        self.assertEqual(fixture["evaluation_interval"], "5s")
        checks = [case for test in fixture["tests"] for case in test.get("alert_rule_test", [])]
        firing = {case["alertname"] for case in checks if case["exp_alerts"]}
        clear = {case["alertname"] for case in checks if not case["exp_alerts"]}
        self.assertEqual(firing, set(_ANNOTATIONS))
        self.assertEqual(clear, firing)
        expressions = [case for test in fixture["tests"] for case in test.get("promql_expr_test", [])]
        self.assertTrue(any("tenant_request_duration_seconds:p95" in case["expr"] for case in expressions))
        percentile_cases = [case for case in expressions if ":p95" in case["expr"]]
        for case in percentile_cases:
            self.assertTrue(case["expr"].startswith("round("))
            self.assertTrue(case["expr"].endswith(" * 1e9)"))
            self.assertTrue(all(sample["labels"].startswith("{") for sample in case["exp_samples"]))
        expected_nanoseconds = [sample["value"] for case in percentile_cases for sample in case["exp_samples"]]
        self.assertEqual(expected_nanoseconds, [1_500_000_000, 4_850_000_000, 1_750_000_000, 950_000_000])


if __name__ == "__main__":
    unittest.main()
