import csv

from smoothkick.diagnose import INPUT_GROUPS
from smoothkick.plot import main


def write(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_every_figure_is_drawn(tmp_path):
    methods = ["released", "filter", "none", "reward", "lcp", "scaled", "masked", "temporal"]
    write(tmp_path / "results.csv", [
        {"run": m, "method": m, "weight": 0.01, "seed": 0, "goals": 0.1 * i, "aim_error": 0.1,
         "within_half_metre": 0.1 * i, "action_jitter": 1000 * (i + 1)}
        for i, m in enumerate(methods)])
    write(tmp_path / "inputs.csv", [
        {"inputs": name, "share_of_penalty": 0.1, "share_of_action_change": 0.05}
        for name in INPUT_GROUPS])
    write(tmp_path / "responses.csv", [
        {"run": m, "inputs": name, "response": 1.0} for m in methods for name in INPUT_GROUPS])
    main([str(tmp_path), "--out", str(tmp_path), "--pair", "lcp", "scaled"])
    for name in ("inputs", "tradeoff", "responses"):
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000
