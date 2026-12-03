#!/usr/bin/env python3
"""Provision a Prometheus + Grafana stack for mixed and disaggregated inference."""
import argparse
import json
import re
from pathlib import Path
import tempfile
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
LABELS = ("cluster", "environment", "service", "taskid", "engine", "model", "pod_role", "pod")
SERIES = ",".join((*LABELS, "instance"))
FILTER = ",".join(f'{label}=~"${{{label}:regex}}"' for label in LABELS)
METRIC_GROUP = "cluster,taskid,engine,service,model"
ROLES_P = "prefill|mixed"
ROLES_D = 'decode|mixed'


def sglang_scheduler_total(samples, by=SERIES):
    # TP ranks mirror the scheduler's queue within each attention-DP rank.
    return f"sum by ({by}) (max by ({SERIES},dp_rank) ({samples}))"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        json.dump(value, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
        stage = Path(tmp.name)
    stage.chmod(0o644)
    stage.replace(path)


def targets(filename):
    seen = set()
    result = []
    for item in json.loads(filename.read_text()):
        endpoint = item["endpoint"]
        url = urlsplit("//" + endpoint)
        if (not url.hostname or not url.port or url.netloc != endpoint or url.username
                or url.path or url.query or url.fragment or endpoint in seen):
            raise ValueError(f"Expected a unique host:port target, got {endpoint!r}")
        seen.add(endpoint)
        labels = {name: str(item.get(name, "local")) for name in LABELS}
        if labels["engine"] not in {"sglang", "vllm", "deepinfer"}:
            raise ValueError("engine must be sglang, vllm or deepinfer")
        if labels["pod_role"] not in {"prefill", "decode", "mixed", "router"}:
            raise ValueError("pod_role must be prefill, decode, mixed or router")
        if not all(re.fullmatch(r"[A-Za-z0-9_.:/+-]+", label) for label in labels.values()):
            raise ValueError("invalid inventory label")
        gpus = item["gpus"]
        if type(gpus) is not int or (gpus != 0 if labels["pod_role"] == "router" else not 1 <= gpus <= 1024):
            raise ValueError("gpus must be 1–1024, or 0 for a router")
        labels["gpu_count"] = str(gpus)
        path = item.get("metrics_path", "/metrics")
        if not re.fullmatch(r"/[A-Za-z0-9_.\-/]+", path):
            raise ValueError("metrics_path must be an HTTP path")
        labels["__metrics_path__"] = path
        result.append({"targets": [endpoint], "labels": labels})
    return result


def rules(inventory):
    definitions = []

    def record(name, expression):
        definitions.append({"record": "inference:" + name, "expr": expression})

    def group(metric, engine, role=None, *, rate=False, extra="", by_le=False):
        role_filter = f',pod_role=~"{role}"' if role else ""
        selector = f'{metric}{{engine="{engine}"{role_filter}{extra}}}'
        if rate:
            selector = f"rate({selector}[2m])"
        return f'sum by ({SERIES}{",le" if by_le else ""}) ({selector})'

    def merge(name, names, role=None, rate=False, by_le=False):
        parts = [group(metric, engine, role, rate=rate, by_le=by_le) for engine, metric in names.items()]
        record(name, " or ".join(parts))

    for lane, role, sources in (
        ("prompt", ROLES_P, {"sglang": "sglang:prompt_tokens_total", "vllm": "vllm:prompt_tokens_total"}),
        ("output", ROLES_D, {"sglang": "sglang:generation_tokens_total", "vllm": "vllm:generation_tokens_total"}),
    ):
        base = [group(metric, engine, role, rate=True) for engine, metric in sources.items()]
        base.append(group(f"deepinfer:benchmark_{lane}_tps", "deepinfer", role))
        record(f"{lane}_tps", " or ".join(base))
    sg_cache = group("sglang:cached_tokens_total", "sglang", ROLES_P, rate=True)
    v_cache = group("vllm:prompt_tokens_cached_total", "vllm", ROLES_P, rate=True)
    di_cache = group("deepinfer:benchmark_cached_tps", "deepinfer", ROLES_P)
    record("cached_tps", f'{sg_cache} or (0 * inference:prompt_tps{{engine="sglang"}}) or {v_cache} or {di_cache}')
    di_new = group("deepinfer:benchmark_new_tps", "deepinfer", ROLES_P)
    record("new_tps", f"clamp_min(inference:prompt_tps - inference:cached_tps, 0) or {di_new}")
    merge("request_rps", {"sglang": "sglang:num_requests_total", "vllm": "vllm:request_success_total"}, ROLES_D, True)
    for state, sglang_name, vllm_name in (
        ("running", "num_running_reqs", "num_requests_running"),
        ("waiting", "num_queue_reqs", "num_requests_waiting"),
    ):
        sglang = sglang_scheduler_total(f'sglang:{sglang_name}{{engine="sglang",priority=""}}')
        record(f"{state}_requests", f'{sglang} or {group("vllm:" + vllm_name, "vllm")}')
    for name, roots in {
        "ttft": {"sglang": "sglang:time_to_first_token_seconds", "vllm": "vllm:time_to_first_token_seconds"},
        "itl": {"sglang": "sglang:inter_token_latency_seconds", "vllm": "vllm:inter_token_latency_seconds"},
        "tpot": {"vllm": "vllm:request_time_per_output_token_seconds"},
        "e2e": {"sglang": "sglang:e2e_request_latency_seconds", "vllm": "vllm:e2e_request_latency_seconds"},
    }.items():
        merge(f"{name}_bucket_rate", {engine: root + "_bucket" for engine, root in roots.items()},
              ROLES_D, True, True)

    gpu_rules = []
    registered_groups = {}
    for item in inventory:
        labels = item["labels"]
        group_key = tuple(labels[k] for k in LABELS)
        registered_groups[group_key] = registered_groups.get(group_key, 0) + int(labels["gpu_count"])
    for group_key, count in registered_groups.items():
        if count:
            gpu_rules.append({"record": "inference:registered_gpus", "expr": f"vector({count})",
                              "labels": dict(zip(LABELS, group_key))})
    groups = [{"name": "inference-request-metrics", "rules": definitions}]
    if gpu_rules:
        groups.append({"name": "registered-gpu-inventory", "rules": gpu_rules})
    return {"groups": groups}


def filtered(name, extra=""):
    return f'{name}{{{FILTER}{extra}}}'


def sum_group(name, extra="", by=METRIC_GROUP):
    return f"sum by ({by}) ({filtered(name, extra)})"


def per_gpu(metric, role):
    return f'60 * {sum_group(metric)} / ({sum_group("inference:registered_gpus", f",{role}")} > 0)'


def dashboard():
    panels = []
    y = 0

    def row(title):
        nonlocal y
        panels.append({"id": len(panels)+1, "type": "row", "title": title, "collapsed": False,
                       "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": []})
        y += 1

    def group(specs, *, height=7):
        nonlocal y
        width = 24 // len(specs)
        for x, spec in enumerate(specs):
            title, unit, expressions, *description = spec
            targets = [
                {"refId": chr(ord("A")+i), "expr": expr, "legendFormat": legend, "range": True}
                for i, (expr, legend) in enumerate(expressions)
            ]
            panels.append({
                "id": len(panels)+1, "type": "timeseries", "title": title,
                "description": description[0] if description else "",
                "gridPos": {"x": x*width, "y": y, "w": width, "h": height},
                "datasource": {"type": "prometheus", "uid": "inference-prometheus"},
                "targets": targets,
                "fieldConfig": {"defaults": {"unit": unit, "noValue": "无数据"}, "overrides": []},
                "options": {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                            "tooltip": {"mode":"multi"}},
            })
        y += height

    service = "{{engine}} · {{service}} · {{taskid}}"
    pool = service + " · {{pod_role}}"
    pool_group = METRIC_GROUP + ",pod_role"
    pod_group = pool_group + ",pod"
    pod = "{{pod_role}} · {{pod}}"
    sglang_filter = ',engine="sglang"'
    p = f'pod_role=~"{ROLES_P}"'
    d = f'pod_role=~"{ROLES_D}"'
    row("服务总览")
    group([
        ("Prefill 新输入 TPM / P 卡", "short", [(per_gpu("inference:new_tps", p), service)],
         "Prefill+mixed 计输入，按登记的 P GPU 数归一。"),
        ("Prefill 总输入 TPM / P 卡（含缓存）", "short", [(per_gpu("inference:prompt_tps", p), service)]),
        ("Decode 输出 TPM / D 卡", "short", [(per_gpu("inference:output_tps", d), service)],
         "Decode+mixed 计输出，按登记的 D GPU 数归一。"),
    ])
    cache = sum_group("inference:cached_tps")
    prompt = sum_group("inference:prompt_tps")
    group([
        ("缓存命中率（按输入 token）", "percentunit", [(f"{cache} / ({prompt} > 0)", service)]),
        ("服务吞吐 TPM", "short", [
            (f"60 * {sum_group('inference:' + name + '_tps')}", label + " " + service)
            for name, label in (("prompt", "全部输入"), ("new", "新输入"), ("output", "输出"))]),
        ("完成请求数 / 秒", "reqps", [(sum_group("inference:request_rps"), service)]),
    ])
    row("首字、生成与请求时延")
    for prefix, title, desc in (
        ("ttft", "TTFT 首字时延", "PD 读 D 侧观测。客户端端到端 TTFT 还应包含网关和完整 P→D 链路。"),
        ("itl", "ITL Token 间时延", "按原生 ITL 直方图聚合。"),
        ("tpot", "TPOT 请求级每输出 Token 时延", "读取引擎实际提供的请求级 TPOT。"),
        ("e2e", "E2E 请求时延", "PD 读 D 侧请求计时。"),
    ):
        bucket = sum_group(f"inference:{prefix}_bucket_rate", by="le," + METRIC_GROUP)
        group([(title, "s", [(f"histogram_quantile({q}, {bucket})", f"P{round(q*100)} " + service)
                             for q in (0.5, 0.95, 0.99)], desc)], height=6)
    row("排队、KV Cache 与投机解码")
    group([
        ("运行中 / 排队", "short", [
            (
                sglang_scheduler_total(filtered("sglang:" + name, ',engine="sglang",priority=""'), pod_group)
                + " or " + sum_group(f"inference:{state}_requests", ',engine="vllm"', by=pod_group),
                label + " · " + pod + " · {{cluster}}",
            )
            for state, name, label in (
                ("running", "num_running_reqs", "运行"), ("waiting", "num_queue_reqs", "排队")
            )
        ], "按后端展示实际请求数。SGLang 按 DP rank 去重 TP 副本，并使用优先级总计。"),
        ("KV Cache 使用率", "percentunit", [
            (f'max by (engine,service,pod_role,pod) ({filtered(name)})', pod)
            for name in ("sglang:token_usage", "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")]),
        ("DSpark 平均接受长度（含主模型 token）", "short", [
            (f'avg by ({pool_group}) ({filtered("sglang:spec_accept_length", "," + d)})', pool),
            (f'1 + ({sum_group_rate("vllm:spec_decode_num_accepted_tokens_total", d)} / '
             f'({sum_group_rate("vllm:spec_decode_num_drafts_total", d)} > 0))', service),
        ], "SGLang 显示各指标实例的均值。vLLM 按已接受草稿 token / 验证轮数 + 1。"),
    ])
    row("PD 分离与 KV 传输")
    group([
        ("P/D 队列", "short", [
            (
                sglang_scheduler_total(filtered("sglang:" + name, f',engine="sglang",priority="",pod_role="{role}"'), pod_group),
                title + " · {{pod}} · {{cluster}}",
            )
            for name, title, role in (
                ("num_prefill_bootstrap_queue_reqs", "P Bootstrap", "prefill"),
                ("num_prefill_inflight_queue_reqs", "P Inflight", "prefill"),
                ("num_decode_prealloc_queue_reqs", "D Prealloc", "decode"),
                ("num_decode_transfer_queue_reqs", "D Transfer", "decode"),
            )
        ], "P 与 D 各自展示对应队列。同一 DP rank 的重复上报只计一次。"),
        ("KV 传输耗时 P95", "ms", [(f'histogram_quantile(0.95, {sum_group_rate("sglang:kv_transfer_latency_ms_bucket", by="le," + pool_group)})', pool)]),
        ("KV 传输 / Bootstrap 失败次数每秒", "short", [
            (
                sglang_scheduler_total(
                    f"rate({filtered('sglang:num_' + key + '_failed_reqs_total', sglang_filter)}[2m])",
                    pool_group,
                ),
                key + " " + pool,
            )
            for key in ("transfer", "bootstrap")
        ], "按请求失败计数。同一 DP rank 的 TP 副本只计一次。"),
    ])
    group([
        ("KV 实际传输量（MB/s）", "MBs", [(sum_group_rate("sglang:kv_transfer_total_mb_sum", by=pool_group), pool)]),
        ("vLLM 等待 KV 的请求数", "short", [(sum_group("vllm:num_requests_kv_fetch_by_stage", by=pool_group + ",stage"), "{{stage}} " + pool)]),
    ])
    row("采集状态与容量")
    group([
        ("采集健康状态", "short", [(filtered("up", ',job="inference"'), pod + " {{instance}}")]),
        ("登记 GPU 数", "short", [(sum_group("inference:registered_gpus", by=pool_group), pool)]),
    ])
    row("DeepInfer 离线跑分")
    group([
        ("DeepInfer 每用户生成速率（按 P90 TPOT 折算）", "short",
         [(filtered("deepinfer:benchmark_user_tps"), pod)], "只读当前 DeepInfer 跑分文件中的真实 token 增量窗口。"),
        ("DeepInfer 平均接受长度", "short", [(filtered("deepinfer:benchmark_accept_length"), pod)]),
    ])
    templating = []
    for label in LABELS:
        templating.append({
            "type": "query", "name": label, "label": label, "datasource": {"type": "prometheus", "uid": "inference-prometheus"},
            "query": f'label_values(up{{job="inference"}}, {label})',
            "refresh": 2, "multi": True, "includeAll": True, "allValue": ".*",
            "current": {"text": "All", "value": "$__all"},
        })
    return {"uid": "inference-business-local", "title": "推理业务指标监控", "schemaVersion": 39, "version": 1,
            "tags": ["inference", "pd"], "refresh": "10s", "time": {"from": "now-15m", "to": "now"},
            "timezone": "browser", "templating": {"list": templating}, "panels": panels}


def sum_group_rate(name, role=None, *, by=METRIC_GROUP):
    extra = "," + role if role else ""
    return f"sum by ({by}) (rate({filtered(name, extra)}[2m]))"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, default=ROOT/"targets.json")
    opt = parser.parse_args()
    inventory = targets(opt.targets)
    prom = ROOT/"config/prometheus"
    write(prom/"prometheus.yml", {
        "global": {"scrape_interval": "10s", "scrape_timeout": "5s", "evaluation_interval": "10s"},
        "rule_files": ["/etc/prometheus/engine-rules.yml"],
        "scrape_configs": [
            {"job_name": "inference", "file_sd_configs": [{"files": ["/etc/prometheus/targets/*.json"]}]},
            {"job_name": "prometheus", "static_configs": [{"targets": ["127.0.0.1:19090"]}]},
        ],
    })
    write(prom/"engine-rules.yml", rules(inventory))
    write(prom/"targets/engines.json", inventory)
    grafana = ROOT/"config/grafana"
    write(grafana/"provisioning/datasources/prometheus.yaml", {
        "apiVersion": 1, "datasources": [{"name": "本地 Prometheus", "uid": "inference-prometheus",
                                         "type": "prometheus", "access": "proxy", "url": "http://127.0.0.1:19090",
                                         "isDefault": True, "jsonData": {"timeInterval": "10s"}, "editable": False}],
    })
    write(grafana/"provisioning/dashboards/business.yaml", {
        "apiVersion": 1, "providers": [{"name": "Inference Monitoring", "folder": "Inference",
                                        "type": "file", "disableDeletion": True, "editable": True,
                                        "options": {"path": "/etc/grafana/dashboards"}}],
    })
    write(grafana/"dashboards/inference-business-local.json", dashboard())
    print(f"Rendered monitoring configuration for {len(inventory)} target(s)")


if __name__ == "__main__":
    main()
