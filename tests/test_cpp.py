"""The C++ program has its own physics loop, network code and jitter formula. It must agree."""

import json
import shutil
import subprocess

import pytest
from g1kick.evaluate import load_policy
from g1kick.export import export

from smoothkick import KICK_REPO
from smoothkick.evaluate import aim_test

POLICY = KICK_REPO / "models" / "policy.pt"

pytestmark = pytest.mark.skipif(not shutil.which("cmake"), reason="needs CMake")


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    build = tmp_path_factory.mktemp("build")
    subprocess.run(["cmake", "-S", "cpp", "-B", build], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", build], check=True, capture_output=True)
    return build / "smoothness"


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    export(POLICY, KICK_REPO / "models" / "aim.pt", folder)
    return folder


def test_cpp_and_python_measure_the_same_smoothness(program, models):
    out = subprocess.run([program, models, "300"], check=True, capture_output=True, text=True)
    cpp = json.loads(out.stdout)
    python = aim_test(load_policy(POLICY), shots=300)
    # different random starts and aims, so equal up to chance
    assert cpp["target_jitter"] == pytest.approx(python["target_jitter"], rel=0.03)
    assert cpp["largest_step"] == pytest.approx(python["largest_step"], rel=0.06)
    assert cpp["aim_error"] == pytest.approx(python["aim_error"], abs=0.02)
    assert cpp["arrived"] == pytest.approx(python["arrived"], abs=0.04)


@pytest.mark.parametrize("shots", ["abc", "0", "-3", "12x"])
def test_a_wrong_number_of_shots_is_an_error(program, models, shots):
    out = subprocess.run([program, models, shots], capture_output=True, text=True)
    assert out.returncode == 1
    assert "shots" in out.stderr
