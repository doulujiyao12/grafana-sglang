#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 configure.py --targets targets.json
docker compose exec -T prometheus /bin/promtool check config /etc/prometheus/prometheus.yml
docker compose kill -s SIGHUP prometheus
