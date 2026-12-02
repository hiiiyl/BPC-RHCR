"""Compare both first-step estimators on precisely the same development commands."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import formal_experiment as experiment


DEVELOPMENT_CASES = ((9401, 6, 2), (9419, 12, 4), (9401, 18, 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tapes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    forecast = experiment.forecast
    rows = []
    for seed, fleet, delay in DEVELOPMENT_CASES:
        predictions = []

        def observe(predictor, belief, paths, model, holds, horizon):
            old = forecast(predictor, belief, paths, None, holds, horizon)
            new = forecast(predictor, belief, paths, model, holds, horizon)
            predictions.append((old[1], new[1]))
            return new

        tape = args.tapes / f"n{fleet}_s{seed}.json"
        with patch.object(experiment, "forecast", observe):
            episode = experiment.run_episode(seed, fleet, delay, "A5", 120, tape, 128)
        cycles = [cycle for cycle in episode["cycles"] if len(cycle["risk"]) > 1]
        for cycle, (old, new) in zip(cycles, predictions, strict=True):
            if cycle["risk"][1] != new:
                raise AssertionError("conditional predictions do not match dispatch trace")
            rows.append({
                "seed": seed, "fleet": fleet, "delay": delay, "step": cycle["step"],
                "monte_carlo": old, "conditional": new, "observed": cycle["outcome"][1],
            })
    args.output.write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
