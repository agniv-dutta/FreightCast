# Load test results

- Server: Uvicorn (`service.app:app`) on `127.0.0.1:8000`; Docker Compose was unavailable because the Docker daemon was not running.
- Rate limit: test API key `freightcast-loadtest-key` was configured at 100,000 requests/minute for the duration of the benchmark, to measure throughput rather than 429 responses.
- Duration = 60s; users = 50; spawn rate = 10 users/s.
- Hardware note: Intel64 Family 6 Model 142 Stepping 12 CPU, 8 logical CPUs, 7.8 GiB RAM (reported by Python `platform`/`psutil`).
- Error rate: 0 / 263 requests (0.00%).

| Request | Count | p50 (ms) | p95 (ms) | p99 (ms) | RPS |
|---|---:|---:|---:|---:|---:|
| `/predict single` | 196 | 8,500 | 18,000 | 19,952 | 3.298 |
| `/predict batch` | 67 | 9,500 | 18,000 | 19,694 | 1.127 |
| Aggregated | 263 | 8,700 | 18,000 | 19,952 | 4.425 |

Exact command (run from the repository root):

```text
locust -f loadtest/locustfile.py --headless -u 50 -r 10 -t 60s --csv loadtest/results/stats
```

Raw Locust CSVs are committed under `loadtest/results/`; `stats.csv` is the aggregate statistics file used by verification.
