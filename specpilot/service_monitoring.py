"""Deterministic, public monitoring configuration for the local service stack.

The six generated files contain only fixed settings, metric names and validated
ports. JSON is used for YAML files too: it is a YAML subset and lets the core
package generate and inspect the bundle without adding a YAML dependency.
Secrets are mounted separately; this module never reads files or environment.
"""
from __future__ import annotations

import json

from .service_metrics import TERMINAL_OUTCOMES


MONITORING_MOUNT = "/etc/specpilot-monitoring"
PROMETHEUS_JOB = "specpilot-service"
DATASOURCE_UID = "specpilot-prometheus"
DASHBOARD_UID = "specpilot-service"
_JOB = '{job="specpilot-service"}'
_TENANT = '{job="specpilot-service",tenant_id=~"${tenant:regex}"}'
_OUTCOME = '{job="specpilot-service",outcome=~"${outcome:regex}"}'
_TENANT_OUTCOME = ('{job="specpilot-service",tenant_id=~"${tenant:regex}",'
                   'outcome=~"${outcome:regex}"}')
_DATASOURCE = {"type": "prometheus", "uid": DATASOURCE_UID}


def _json(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2, sort_keys=True) + "\n"


def _rules():
    rules = []
    for scope, grouping in (("", "job"), ("tenant_", "job, tenant_id")):
        for outcome in ("completed", "failed"):
            rules.append({
                "record": f"specpilot_service:{scope}requests_{outcome}:rate2m",
                "expr": f"sum by ({grouping}) (rate(specpilot_service_{scope}"
                        f"requests_{outcome}_total{_JOB}[2m]))",
            })
        rules.append({
            "record": f"specpilot_service:{scope}request_duration_seconds:p95_2m",
            "expr": f"histogram_quantile(0.95, sum by ({grouping}, outcome, le) "
                    f"(rate(specpilot_service_{scope}request_duration_seconds_bucket{_JOB}[2m])))",
        })
    failed = "specpilot_service:requests_failed:rate2m" + _JOB
    completed = "specpilot_service:requests_completed:rate2m" + _JOB
    rules.append({
        "record": "specpilot_service:request_failures:ratio2m",
        "expr": f"{failed} / clamp_min(({completed} + {failed}), 1e-9)",
    })
    alerts = (
        ("SpecPilotScrapeUnavailable", f"up{_JOB} == 0", "15s", "critical",
         "SpecPilot metrics scrape is unavailable",
         "The local gateway scrape has failed for 15 seconds. Check the service and metrics credential file."),
        ("SpecPilotAdmissionUnavailable",
         f"(specpilot_service_ready{_JOB} == 0) and on (job, instance) (up{_JOB} == 1)",
         "15s", "warning", "SpecPilot admission is unavailable",
         "The gateway is reachable but has not accepted admission for 15 seconds. Readiness does not probe the upstream."),
        ("SpecPilotRequestFailures",
         f"(specpilot_service:request_failures:ratio2m{_JOB} > 0.2) and ({failed} > 0.1)",
         "30s", "warning", "SpecPilot request failure rate is elevated",
         "For 30 seconds, failures exceeded 20 percent of completed plus failed requests and 0.1 failures per second over 2 minutes."),
        ("SpecPilotQueueSaturated",
         f"(specpilot_service_admission_queued{_JOB} >= specpilot_service_admission_max_queued{_JOB}) "
         f"and (specpilot_service_admission_max_queued{_JOB} > 0) "
         f"and on (job, instance) (specpilot_service_ready{_JOB} == 1)",
         "30s", "warning", "SpecPilot admission queue is full",
         "The configured nonzero waiting queue has remained full for 30 seconds while admission is ready."),
    )
    for name, expr, hold, severity, summary, description in alerts:
        rules.append({"alert": name, "expr": expr, "for": hold,
                      "labels": {"severity": severity, "service": "specpilot"},
                      "annotations": {"summary": summary, "description": description}})
    return {"groups": [{"name": "specpilot-service", "interval": "5s", "rules": rules}]}


def _panel(number, title, queries, *, kind="timeseries", unit="short", description=""):
    panel = {
        "id": number, "title": title, "description": description, "type": kind,
        "datasource": dict(_DATASOURCE), "maxDataPoints": 600, "interval": "5s",
        "gridPos": {"x": ((number - 1) % 2) * 12, "y": ((number - 1) // 2) * 8,
                    "w": 12, "h": 8},
        "fieldConfig": {"defaults": {"unit": unit, "min": 0}, "overrides": []},
        "targets": [{"refId": chr(65 + index), "expr": expression,
                     "legendFormat": legend, "datasource": dict(_DATASOURCE),
                     "editorMode": "code", "format": "table" if kind == "table" else "time_series",
                     "instant": kind in ("table", "stat"), "range": kind == "timeseries"}
                    for index, (expression, legend) in enumerate(queries)],
        "options": {"legend": {"displayMode": "table", "placement": "bottom", "calcs": ["lastNotNull"]},
                    "tooltip": {"mode": "multi", "sort": "desc"}},
    }
    if kind == "stat":
        panel["options"] = {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                            "orientation": "auto", "textMode": "value_and_name", "colorMode": "value",
                            "graphMode": "none", "justifyMode": "auto"}
    if kind == "table":
        panel["options"] = {"showHeader": True, "cellHeight": "sm", "sortBy": [{"displayName": "Tenant alias", "desc": False}]}
        panel["transformations"] = [{
            "id": "organize", "options": {
                "excludeByName": {"Time": True, "__name__": True, "job": True, "instance": True},
                "indexByName": {"tenant_id": 0, "control": 1, "Value": 2},
                "renameByName": {"tenant_id": "Tenant alias", "control": "Control", "Value": "Value"},
            },
        }]
    return panel


def _dashboard():
    panels = [
        _panel(1, "Scrape and admission readiness", [
            ("up" + _JOB, "Metrics scrape"), ("specpilot_service_ready" + _JOB, "Admission ready")], kind="stat",
            description="1 is available; 0 is unavailable. Admission readiness does not probe the upstream."),
        _panel(2, "Active requests and capacity", [
            ("specpilot_service_admission_active" + _JOB, "Active"),
            ("specpilot_service_admission_max_active" + _JOB, "Active limit")]),
        _panel(3, "Queued requests and capacity", [
            ("specpilot_service_admission_queued" + _JOB, "Queued"),
            ("specpilot_service_admission_max_queued" + _JOB, "Queue limit")]),
        _panel(4, "Completed and failed requests", [
            ("specpilot_service:requests_completed:rate2m" + _JOB, "Completed / s"),
            ("specpilot_service:requests_failed:rate2m" + _JOB, "Failed / s")], unit="reqps",
            description="Two-minute counter rates. Global metrics already include all configured tenants."),
        _panel(5, "Admission and quota rejections", [
            (f"rate(specpilot_service_{name}_total{_JOB}[2m])", label)
            for name, label in (("overload", "Global capacity / s"),
                                ("tenant_capacity", "Tenant capacity / s"),
                                ("rate_limited", "Tenant rate quota / s"))], unit="reqps"),
        _panel(6, "Request lifetime p95 by outcome", [
            ("specpilot_service:request_duration_seconds:p95_2m" + _OUTCOME, "{{outcome}}")], unit="s",
            description="Histogram estimate over 2 minutes, including queueing, streaming and finalization. No samples produces no percentile."),
        _panel(7, "Terminal outcomes", [
            (f"sum by (outcome) (rate(specpilot_service_request_duration_seconds_count{_OUTCOME}[2m]))",
             "{{outcome}}")], unit="reqps",
            description="One terminal observation per owned request. Authentication failures are separate access counters."),
        _panel(8, "Firing monitoring alerts", [
            ('ALERTS{service="specpilot",alertstate="firing"}', "{{alertname}}")], kind="stat",
            description="An empty result means no configured alert is firing. Alerts remain visible in the local Prometheus API."),
        _panel(9, "Tenant active requests and capacity", [
            ("specpilot_service_tenant_admission_active" + _TENANT, "{{tenant_id}} active"),
            ("specpilot_service_tenant_admission_max_active" + _TENANT, "{{tenant_id}} active limit")]),
        _panel(10, "Tenant queued requests and capacity", [
            ("specpilot_service_tenant_admission_queued" + _TENANT, "{{tenant_id}} queued"),
            ("specpilot_service_tenant_admission_max_queued" + _TENANT, "{{tenant_id}} queue limit")]),
        _panel(11, "Tenant completed and failed requests", [
            ("specpilot_service:tenant_requests_completed:rate2m" + _TENANT, "{{tenant_id}} completed / s"),
            ("specpilot_service:tenant_requests_failed:rate2m" + _TENANT, "{{tenant_id}} failed / s")], unit="reqps"),
        _panel(12, "Tenant quota rejections", [
            (f"rate(specpilot_service_tenant_{name}_total{_TENANT}[2m])", legend)
            for name, legend in (("tenant_capacity", "{{tenant_id}} capacity / s"),
                                 ("rate_limited", "{{tenant_id}} rate quota / s"))], unit="reqps"),
        _panel(13, "Tenant request lifetime p95 by outcome", [
            ("specpilot_service:tenant_request_duration_seconds:p95_2m" + _TENANT_OUTCOME,
             "{{tenant_id}} / {{outcome}}")], unit="s"),
    ]
    controls = ("active", "max_active", "queued", "max_queued", "live_tickets", "max_live_tickets",
                "requests_per_minute", "burst")
    control_query = " or ".join(
        f'label_replace(specpilot_service_tenant_admission_{name}{_TENANT}, "control", "{name}", "__name__", ".*")'
        for name in controls)
    panels.append(_panel(14, "Tenant admission controls", [(control_query, "")], kind="table",
                         description="Configured aliases only. Limits and rate quotas are public policy values; zero waiting capacity disables queueing."))
    panels[0]["fieldConfig"]["defaults"].update({
        "max": 1,
        "thresholds": {"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "green", "value": 1}]},
        "mappings": [{"type": "value", "options": {"0": {"text": "Unavailable"}, "1": {"text": "Available"}}}],
    })
    tenant_query = f"label_values(specpilot_service_tenant_admission_active{_JOB}, tenant_id)"
    return {
        "id": None, "uid": DASHBOARD_UID, "title": "SpecPilot service", "version": 1, "schemaVersion": 39,
        "description": "Local gateway admission and HTTP lifetime metrics. Global and tenant families are separate; global panels include all tenants. No engine or GPU metrics are implied.",
        "editable": False, "graphTooltip": 1, "timezone": "utc", "tags": ["specpilot", "service"],
        "refresh": "5s", "time": {"from": "now-15m", "to": "now"},
        "timepicker": {"refresh_intervals": ["5s", "10s", "30s", "1m"], "time_options": ["5m", "15m", "1h", "6h", "24h"]},
        "links": [], "annotations": {"list": []}, "panels": panels,
        "templating": {"list": [
            {"name": "tenant", "label": "Tenant alias", "type": "query", "datasource": dict(_DATASOURCE),
             "definition": tenant_query, "query": {"query": tenant_query, "refId": "SpecPilotTenantAliases"},
             "refresh": 1, "sort": 1, "multi": True, "includeAll": True, "allValue": ".*",
             "regex": "/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/", "options": [],
             "current": {"selected": True, "text": "All", "value": "$__all"}, "skipUrlSync": True},
            {"name": "outcome", "label": "Terminal outcome", "type": "custom",
             "query": ",".join(TERMINAL_OUTCOMES), "multi": True, "includeAll": True, "allValue": ".*",
             "options": [{"text": name, "value": name, "selected": False} for name in TERMINAL_OUTCOMES],
             "current": {"selected": True, "text": "All", "value": "$__all"}, "skipUrlSync": True},
        ]},
    }


def monitoring_files(*, gateway_port=18080, prometheus_port=19090, grafana_port=13000) -> dict[str, str]:
    """Return six bounded UTF-8 public files, relative to the monitoring subtree.

    The caller mounts this subtree read-only at ``/etc/specpilot-monitoring``.
    Prometheus must separately bind its HTTP listener to ``127.0.0.1``; its
    listener is a command-line setting, not a scrape-configuration setting.
    The gateway admin bearer file and Grafana password file must be mounted at
    the fixed secret paths referenced below. All three ports must be distinct.

    Five-second scraping/evaluation and the 15-second availability holds are
    the shipped operational settings, including in real-stack acceptance.
    """
    ports = (gateway_port, prometheus_port, grafana_port)
    if any(type(port) is not int or not 1 <= port <= 65535 for port in ports):
        raise ValueError("Monitoring ports must be integers between 1 and 65535")
    if len(set(ports)) != 3:
        raise ValueError("Monitoring ports must be distinct")
    prometheus = {
        "global": {"scrape_interval": "5s", "scrape_timeout": "4s", "evaluation_interval": "5s"},
        "rule_files": [MONITORING_MOUNT + "/prometheus/rules.yml"],
        "scrape_configs": [{
            "job_name": PROMETHEUS_JOB, "metrics_path": "/metrics", "scheme": "http",
            "authorization": {"type": "Bearer", "credentials_file": "/run/secrets/service-admin-token"},
            "follow_redirects": False, "proxy_from_environment": False, "honor_labels": False,
            "sample_limit": 40000, "body_size_limit": "16MB", "label_limit": 8,
            "label_name_length_limit": 64, "label_value_length_limit": 128,
            "static_configs": [{"targets": [f"127.0.0.1:{gateway_port}"]}],
        }],
    }
    grafana = f"""; Public configuration. Secret material is read only from mounted files.
[paths]
data = /var/lib/grafana
logs = /tmp/grafana-logs
plugins = /var/lib/grafana/plugins
provisioning = {MONITORING_MOUNT}/grafana/provisioning

[server]
protocol = http
http_addr = 127.0.0.1
http_port = {grafana_port}
domain = 127.0.0.1
root_url = http://127.0.0.1:{grafana_port}/
router_logging = false

[security]
admin_user = admin
admin_password = $__file{{/run/secrets/grafana-admin-password}}
disable_gravatar = true
allow_embedding = false
cookie_samesite = strict
data_source_proxy_whitelist = 127.0.0.1:{prometheus_port}

[auth]
disable_login_form = false

[auth.basic]
enabled = true

[auth.anonymous]
enabled = false

[users]
allow_sign_up = false
allow_org_create = false
viewers_can_edit = false

[analytics]
enabled = false
reporting_enabled = false
check_for_updates = false
check_for_plugin_updates = false
feedback_links_enabled = false

[plugins]
preinstall_disabled = true
preinstall_auto_update = false
preinstall =
preinstall_sync =
plugin_admin_enabled = false
plugin_admin_external_manage_enabled = false
public_key_retrieval_disabled = true
public_key_retrieval_on_startup = false

[plugins_marketplace]
renewal_enabled = false

[snapshots]
enabled = false
external_enabled = false
public_mode = false

[public_dashboards]
enabled = false

[dashboards]
min_refresh_interval = 5s
default_home_dashboard_path = {MONITORING_MOUNT}/grafana/dashboards/specpilot.json

[unified_alerting]
enabled = false

[live]
max_connections = 0

[log]
mode = console
level = warn
"""
    datasource = {"apiVersion": 1, "datasources": [{
        "name": "SpecPilot Prometheus", "uid": DATASOURCE_UID, "type": "prometheus", "orgId": 1,
        "access": "proxy", "url": f"http://127.0.0.1:{prometheus_port}", "isDefault": True,
        "basicAuth": False, "editable": False, "version": 1,
        "jsonData": {"httpMethod": "POST", "timeInterval": "5s", "queryTimeout": "10s",
                     "manageAlerts": False, "allowAsRecordingRulesTarget": False},
    }]}
    provider = {"apiVersion": 1, "providers": [{
        "name": "specpilot-service", "orgId": 1, "folder": "SpecPilot", "folderUid": "specpilot",
        "type": "file", "disableDeletion": True, "allowUiUpdates": False, "updateIntervalSeconds": 10,
        "options": {"path": MONITORING_MOUNT + "/grafana/dashboards", "foldersFromFilesStructure": False},
    }]}
    return {
        "prometheus/prometheus.yml": _json(prometheus),
        "prometheus/rules.yml": _json(_rules()),
        "grafana/grafana.ini": grafana,
        "grafana/provisioning/datasources/specpilot.yml": _json(datasource),
        "grafana/provisioning/dashboards/specpilot.yml": _json(provider),
        "grafana/dashboards/specpilot.json": _json(_dashboard()),
    }
