import csv

from smoothkick.diagnose import INPUT_GROUPS
from smoothkick.plot import STYLE, main, means


def write(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_seeds_are_averaged_and_weights_are_in_order():
    rows = [{"method": "lcp", "weight": weight, "x": x, "y": 2 * x}
            for weight, x in (("0.01", 5.0), ("0.002", 1.0), ("0.002", 3.0))]
    assert means(rows, "x", "y") == [(2.0, 4.0), (5.0, 10.0)]


def test_every_figure_is_drawn(tmp_path):
    methods = list(STYLE)
    write(tmp_path / "results.csv", [
        {"run": m, "method": m, "weight": 0.01, "seed": seed, "within_half_metre": 0.1 * i,
         "action_jitter": 1000 * (i + 1), "joint_jitter": 1500 + 100 * i}
        for i, m in enumerate(methods) for seed in (0, 1)])
    write(tmp_path / "inputs.csv", [
        {"inputs": name, "share_of_penalty": 0.1, "share_of_action_change": 0.05}
        for name in INPUT_GROUPS])
    write(tmp_path / "responses.csv", [
        {"run": m, "inputs": name, "response": 1.0} for m in methods for name in INPUT_GROUPS])
    main([str(tmp_path), "--out", str(tmp_path), "--pair", "lcp", "scaled"])
    for name in ("inputs", "tradeoff", "responses"):
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000
