import csv
import shutil

import pytest

from smoothkick import KICK_REPO
from smoothkick.compare import label, main

RELEASED = KICK_REPO / "models" / "policy.pt"


@pytest.mark.parametrize("saved, expected", [
    ({"task": {"jerk": -0.005}}, "released"),
    ({"task": {"jerk": 0.0}, "method": {"name": "lcp", "weight": 0.1, "seed": 0}}, "lcp"),
    ({"task": {"jerk": 0.0}, "method": {"name": "none", "weight": 0.0, "seed": 0}}, "none"),
    ({"task": {"jerk": -0.05}, "method": {"name": "none", "weight": 0.0, "seed": 0}}, "reward"),
])
def test_every_policy_gets_the_name_of_what_made_it_smooth(saved, expected):
    assert label(saved) == expected


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_the_table_has_one_row_per_policy_and_keeps_finished_rows(tmp_path):
    (tmp_path / "runs" / "a").mkdir(parents=True)
    shutil.copy(RELEASED, tmp_path / "runs" / "a" / "policy.pt")
    args = [str(tmp_path / "runs"), "--out", str(tmp_path / "results"), "--shots", "32",
            "--filters", "0.5"]
    main(args)
    rows = read(tmp_path / "results" / "results.csv")
    assert [row["run"] for row in rows] == ["released", "filter_0.5", "a"]
    assert float(rows[1]["action_jitter"]) < float(rows[0]["action_jitter"])
    assert 0 <= float(rows[0]["goals"]) <= 1 and 0 <= float(rows[0]["blurred_close"]) <= 1
    assert len(read(tmp_path / "results" / "responses.csv")) == 2 * 12  # policies x input groups

    before = (tmp_path / "results" / "results.csv").stat().st_mtime_ns
    main(args)
    assert (tmp_path / "results" / "results.csv").stat().st_mtime_ns == before
