import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import run_matrix as rm


def test_default_repeats_is_five(tmp_path):
    # Each cell runs five times by default, so results report the median and
    # range of five runs.
    out = tmp_path / "r"
    rm.main(["--preset", "eq3", "--out", str(out), "--write-plan"])
    m = json.loads((out / "manifest.json").read_text())
    assert m["repeats"] == 5
    assert {c["repeat"] for c in m["cells"]} == set(range(5))


def test_smoke_preset_runs_one_repeat_unless_asked(tmp_path):
    out = tmp_path / "s"
    rm.main(["--preset", "smoke", "--out", str(out), "--write-plan"])
    assert json.loads((out / "manifest.json").read_text())["repeats"] == 1
    out2 = tmp_path / "s2"
    rm.main(["--preset", "smoke", "--out", str(out2), "--write-plan", "--repeats", "2"])
    assert json.loads((out2 / "manifest.json").read_text())["repeats"] == 2
