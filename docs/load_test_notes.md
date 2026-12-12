# Load test notes

## Start API (example)
```bash
uvicorn service.app:app --host 0.0.0.0 --port 8000
```

## Health check
```bash
curl -s http://localhost:8000/health
```

## Example predict (minimal fields)
```bash
curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"rows\":[{\"pickup_lat\":34.05,\"pickup_lon\":-118.25,\"delivery_lat\":36.17,\"delivery_lon\":-115.14,\"distance\":270,\"equipment\":\"Dry Van\",\"weight\":30000,\"date\":\"2025-12-01\",\"market_index\":1.0,\"quote_signal\":1.0}]}"
```

## Load testing (manual)
- Use `hey` or `locust` against `/predict` with small realistic batches.
- Record p50/p95 latency, error rate, and payload size notes here after running locally.

### Results template (fill after running)
| Date (UTC) | Tool | Concurrency | Requests | p50 (ms) | p95 (ms) | Error rate | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| YYYY-MM-DD | hey/locust | 10 | 1000 | __ | __ | 0% | Example: single uvicorn worker, local CPU |

**Command example (hey):**
```bash
hey -n 1000 -c 10 -m POST -H "Content-Type: application/json" -D payload.json http://localhost:8000/predict
```

**Notes:**
- Payload size: small JSON batch (1 row) or batch of N rows (document N).
- Environment: CPU/RAM, single worker vs multi-worker.
- If errors occur, capture status codes and first error message snippet.
