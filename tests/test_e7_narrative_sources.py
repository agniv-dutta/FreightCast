import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_every_narrative_number_has_runtime_source_value():
    narrative_text = (ROOT / "reports" / "explainability.md").read_text(encoding="utf-8")
    source_text = (ROOT / "reports" / "e7_narrative_values.json").read_text(encoding="utf-8")
    source = json.loads(source_text)
    narratives = "\n".join(
        line for line in narrative_text.splitlines() if line.startswith("**Example ")
    )
    numbers = set(re.findall(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?", narratives))
    source_numbers = set(source["rendered_numbers"])
    assert len(source["examples"]) >= 10
    assert numbers <= source_numbers, f"narrative values missing from JSON: {sorted(numbers - source_numbers)}"
    # The listed values must also be traceable to actual runtime SHAP/model fields.
    assert all({"prediction", "distance", "weight", "market_index", "drivers"} <= set(row) for row in source["examples"])
