#!/usr/bin/env python3
"""Expose the most recent DeepInfer benchmark JSONL row as Prometheus gauges."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import time


def metrics(path, gpu_count, max_age):
    with path.open("rb") as file:
        size = file.seek(0, 2)
        left = max(size - 65536, 0)
        file.seek(left)
        if left:
            file.readline()
        lines = file.read().splitlines()
    if time.time() - path.stat().st_mtime > max_age:
        return {}
    row = None
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(row, dict):
            break
    if not isinstance(row, dict):
        return {}

    result = {}
    output_per_gpu = row.get("actual_output_tok_s_d_gpu")
    if output_per_gpu is not None:
        if gpu_count != row["actual_dp_size"]:
            raise ValueError("declared GPU count differs from the recorded D group")
        result["output_tps"] = output_per_gpu * gpu_count
        result["user_tps"] = row["actual_user_tok_s_at_p90_tpot"]
        result["accept_length"] = row["actual_avg_tokens_per_seq_step"]
    elif row.get("scope") == "offline_batch_e2e":
        if gpu_count != row["gpus"]:
            raise ValueError("declared GPU count differs from the mixed benchmark")
        result["output_tps"] = row["output_tokens"] / row["seconds"]
    if new_rate := row.get("prefill_tokens_per_s_per_gpu"):
        if row.get("ep_size") not in (None, gpu_count):
            raise ValueError("declared GPU count differs from the recorded P group")
        result["new_tps"] = new_rate * gpu_count
    # A window with explicit observed input and cache counters can report logical input too.
    if all(key in row for key in ("input_tokens", "cached_input_tokens", "seconds")):
        total, cached = row["input_tokens"], row["cached_input_tokens"]
        if not 0 <= cached <= total or gpu_count != row["gpus"]:
            raise ValueError("invalid token counters or GPU count")
        result["prompt_tps"] = total / row["seconds"]
        result["cached_tps"] = cached / row["seconds"]
    if not all(math.isfinite(x) and x >= 0 for x in result.values()):
        raise ValueError("invalid measured rate")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jsonl", type=Path)
    p.add_argument("--gpus", type=int, required=True)
    p.add_argument("--port", type=int, default=19120)
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--max-age", type=int, default=900)
    a = p.parse_args()
    if min(a.gpus, a.max_age) < 1:
        p.error("gpus and max-age must be positive")

    class Exporter(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/metrics":
                self.send_error(404)
                return
            try:
                values = metrics(a.jsonl, a.gpus, a.max_age)
            except FileNotFoundError:
                values = {}
            except (ValueError, KeyError, OSError, ZeroDivisionError) as error:
                self.send_error(503, str(error))
                return
            body = "".join(f"# TYPE deepinfer:benchmark_{name} gauge\ndeepinfer:benchmark_{name} {number}\n"
                           for name, number in values.items()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer((a.bind, a.port), Exporter) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
