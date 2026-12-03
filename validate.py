#!/usr/bin/env python3
"""Check the deployed stack and exercise PD accounting in an isolated Prometheus."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

from configure import ROOT, dashboard, rules, targets, write


def get(url, *, auth=None):
    req = Request(url, headers={"Authorization": "Basic " + auth} if auth else {})
    with urlopen(req, timeout=6) as response:
        return json.load(response)


def query(url, expr, *, auth=None):
    result = get(url + "/api/v1/query?" + urlencode({"query": expr}), auth=auth)
    if result["status"] != "success":
        raise RuntimeError(result)
    return result["data"]["result"]


def live():
    grafana = "http://127.0.0.1:13030"
    password = next(line.split("=", 1)[1] for line in (ROOT/".env").read_text().splitlines()
                    if line.startswith("GRAFANA_ADMIN_PASSWORD="))
    auth = base64.b64encode(f"admin:{password}".encode()).decode()
    health = get(grafana + "/api/health")
    dash = get(grafana + "/api/dashboards/uid/inference-business-local", auth=auth)
    health_source = get(grafana + "/api/datasources/uid/inference-prometheus/health", auth=auth)
    assert health["database"] == "ok" and health_source["status"] == "OK", health_source
    for actual, expected in zip(dash["dashboard"]["panels"], dashboard()["panels"], strict=True):
        assert actual["title"] == expected["title"]
        assert [t["expr"] for t in actual.get("targets", [])] == [t["expr"] for t in expected.get("targets", [])], actual["title"]
    proxy = grafana + "/api/datasources/proxy/uid/inference-prometheus"
    assert query(proxy, 'up{job="prometheus"} == 1', auth=auth)
    print(json.dumps({"grafana": health["version"], "dashboard_uid": dash["dashboard"]["uid"],
                      "panels": len(dash["dashboard"]["panels"]), "datasource": "OK",
                      "configured_engine_targets": len(query(proxy, 'up{job="inference"}', auth=auth))}))


def verify_pd(image):
    start = time.monotonic()

    def queue_samples(engine, role):
        if engine == "vllm":
            value = 4 if role == "prefill" else 6
            return f"vllm:num_requests_running {value}\nvllm:num_requests_waiting {value + 1}\n"

        if role == "prefill":
            gauges = {"num_running_reqs": 3, "num_queue_reqs": 7, "num_prefill_bootstrap_queue_reqs": 2,
                      "num_prefill_inflight_queue_reqs": 5, "num_decode_transfer_queue_reqs": 99}
            # Every TP rank exposes the same queue, plus an overlapping priority series.
            return "".join(f'sglang:{gauge}{{tp_rank="{tp}",priority="{priority}"}} {value}\n'
                           for gauge, value in gauges.items() for tp in range(4) for priority in ("", "0"))
        gauges = {"num_running_reqs": (1, 4), "num_queue_reqs": (5, 9),
                  "num_decode_prealloc_queue_reqs": (12, 14), "num_decode_transfer_queue_reqs": (2, 6),
                  "num_prefill_bootstrap_queue_reqs": (99, 99)}
        return "".join(f'sglang:{gauge}{{dp_rank="{dp}",tp_rank="{tp}"}} {value}\n'
                       for gauge, values in gauges.items() for dp, value in enumerate(values) for tp in range(2))

    def handler(metrics, gauges):
        class Fixture(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                elapsed = time.monotonic() - start
                body = ("".join(
                    f"# TYPE {name} counter\n{name} {rate * elapsed + 1000:.6f}\n"
                    for name, rate in metrics.items()
                ) + gauges).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.end_headers()
                self.wfile.write(body)
        return Fixture

    fixtures = [
        ("sglang", "prefill", 4, {"sglang:prompt_tokens_total": 1000, "sglang:cached_tokens_total": 950,
                                 "sglang:generation_tokens_total": 80}),
        ("sglang", "decode", 8, {"sglang:prompt_tokens_total": 1000, "sglang:cached_tokens_total": 327,
                                "sglang:generation_tokens_total": 400}),
        ("vllm", "prefill", 2, {"vllm:prompt_tokens_total": 640, "vllm:prompt_tokens_cached_total": 576,
                               "vllm:generation_tokens_total": 90}),
        ("vllm", "decode", 2, {"vllm:prompt_tokens_total": 640, "vllm:prompt_tokens_cached_total": 111,
                              "vllm:generation_tokens_total": 200}),
    ]
    expected = {"sglang": (750, 15000, 3000, .95), "vllm": (1920, 19200, 6000, .90)}
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=4) as pool:
        temp = Path(folder)
        temp.chmod(0o755)
        lane_configs = []
        servers = []
        for engine, role, gpus, values in fixtures:
            http = ThreadingHTTPServer(("127.0.0.1", 0), handler(values, queue_samples(engine, role)))
            servers.append(http)
            pool.submit(http.serve_forever)
            lane_configs.append({"endpoint": f"127.0.0.1:{http.server_port}", "engine": engine,
                                 "pod_role": role, "pod": engine + "-" + role, "gpus": gpus})
        name = "inference-monitoring-check-" + uuid4().hex[:10]
        # Keep validation samples in a separate, disposable Prometheus TSDB.
        cmd = ["docker", "run", "-d", "--rm", "--name", name, "--network", "host", "-v",
               str(temp)+":/test:ro", image, "--config.file=/test/prometheus.yml",
               "--web.listen-address=127.0.0.1:19091"]
        try:
            write(temp/"lanes.json", lane_configs)
            inventory = targets(temp/"lanes.json")
            test_rules = rules(inventory)
            for group in test_rules["groups"]:
                for rule in group["rules"]:
                    rule["expr"] = rule["expr"].replace("[2m]", "[12s]")
            write(temp/"rules.yml", test_rules)
            write(temp/"targets.json", inventory)
            write(temp/"prometheus.yml", {
                "global": {"scrape_interval": "1s", "scrape_timeout": "800ms", "evaluation_interval": "1s"},
                "rule_files": ["/test/rules.yml"],
                "scrape_configs": [{"job_name": "inference", "file_sd_configs": [{"files": ["/test/targets.json"]}]}],
            })
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            url = "http://127.0.0.1:19091"
            plot = [p for p in dashboard()["panels"] if p["type"] == "timeseries"]
            exprs = [re.sub(r"\$\{[^}]+\}", ".*", p["targets"][0]["expr"]) for p in plot[:4]]
            observed = {}
            for _ in range(45):
                try:
                    if len(query(url, 'up{job="inference"} == 1')) == len(fixtures):
                        checks = [query(url, expr) for expr in exprs]
                        if all(len(data) == len(expected) for data in checks):
                            observed = {engine: [] for engine in expected}
                            for values in checks:
                                for sample in values:
                                    observed[sample["metric"]["engine"]].append(float(sample["value"][1]))
                            if all(abs(value - goal) <= goal * 0.05
                                   for engine, rates in observed.items()
                                   for value, goal in zip(rates, expected[engine], strict=True)):
                                break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"fixture rates diverged; got {observed}, expected {expected}")
            observed = {engine: [round(value, 3) for value in rates] for engine, rates in observed.items()}
            for panel in plot:
                for item in panel["targets"]:
                    query(url, re.sub(r"\$\{[^}]+\}", ".*", item["expr"]))
            expected_queues = {
                "运行中 / 排队": [
                    {"sglang-prefill": 3, "sglang-decode": 5, "vllm-prefill": 4, "vllm-decode": 6},
                    {"sglang-prefill": 7, "sglang-decode": 14, "vllm-prefill": 5, "vllm-decode": 7},
                ],
                "P/D 队列": [
                    {"sglang-prefill": 2}, {"sglang-prefill": 5}, {"sglang-decode": 26}, {"sglang-decode": 8},
                ],
            }
            for panel in plot:
                if panel["title"] not in expected_queues:
                    continue
                for item, expected_counts in zip(panel["targets"], expected_queues[panel["title"]], strict=True):
                    series = query(url, re.sub(r"\$\{[^}]+\}", ".*", item["expr"]))
                    observed_counts = {sample["metric"]["pod"]: float(sample["value"][1]) for sample in series}
                    assert observed_counts == expected_counts, (panel["title"], observed_counts, expected_counts)
            print(json.dumps({"promql_roles_verified": True, "fixture_panels": ["P_new_TPM_per_GPU",
                  "P_total_TPM_per_GPU", "D_output_TPM_per_GPU", "input_cache_hit_rate"],
                  "queue_rank_dedup_verified": True, "observed": observed,
                  "queries_checked": sum(len(p["targets"]) for p in plot)}))
        finally:
            subprocess.run(["docker", "stop", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for http in servers:
                http.shutdown()
                http.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--prom-image", default="prom/prometheus:v3.13.5")
    args = parser.parse_args()
    live()
    if args.fixture:
        verify_pd(args.prom_image)
