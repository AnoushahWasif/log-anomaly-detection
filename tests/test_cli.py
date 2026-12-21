from importlib.metadata import entry_points, version

import pytest

from logad.cli import main


def test_no_arguments_is_fine() -> None:
    assert main([]) == 0


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out == f"logad {version('log-anomaly-detection')}\n"


def test_console_script_is_installed() -> None:
    (script,) = entry_points(group="console_scripts", name="logad")
    assert script.value == "logad.cli:main"
