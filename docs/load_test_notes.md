# Load test notes (scaffold)

Quick manual test (after starting service):

```bash
curl -s http://localhost:8000/health
```

Example predict payload should include required raw fields used by `Cleaner`/`FeatureBuilder` (see `src/freight_rate/cleaning.py`, `features.py`). For a proper load test, use `hey`/`locust` with a small batch of realistic rows.
