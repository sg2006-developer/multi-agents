from pathlib import Path

from multi_agents.cli import main

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def test_cli_writes_html(tmp_path, capsys):
    out = tmp_path / "r.html"
    code = main(
        ["analyze", str(SAMPLES / "housing.csv"), "-q", "what drives price", "-o", str(out)]
    )
    assert code == 0
    assert "<html" in out.read_text()
    assert "# Analysis report" in capsys.readouterr().out


def test_cli_missing_file(tmp_path):
    assert main(["analyze", str(tmp_path / "nope.csv")]) == 2
