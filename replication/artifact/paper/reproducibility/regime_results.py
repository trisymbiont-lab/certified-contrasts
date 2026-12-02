"""Choose a complete, configuration-checked Nie-Wager crossfit experiment."""
import json
from pathlib import Path
from model_catalog import SCF, TCF


def jsonlines(path):
    path=Path(path)
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def crossfit_records():
    matched=[r for p in sorted(Path("results/nie-wager").glob("crossfit_panel*.jsonl")) for r in jsonlines(p)]
    expected={(f"nw_{setup}_s{2000+seed}",m) for setup in "ABCD" for seed in range(20) for m in (SCF,TCF)}
    found={(r["variant"],r["model"]):r for r in matched if "error" not in r}
    if expected <= set(found):
        config=json.loads(Path("results/ihdp-crossfit-k3-full/suite_config.json").read_text())["model_config"]
        for key in expected:
            assert found[key]["model_config"] == config[key[1]], key
        return [found[k] for k in sorted(expected)], "large", True
    return jsonlines("results/nie-wager/crossfit.jsonl"), "small", False
