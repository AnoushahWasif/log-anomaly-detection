from pathlib import Path

from logad import summary

ROOT = Path(__file__).parents[1]


def test_readme_table_matches_the_results_files() -> None:
    """Rerunning a command changes results/; the README has to be updated with it."""
    table = summary.markdown(summary.load(ROOT / "results"))
    assert table in (ROOT / "README.md").read_text(encoding="utf-8"), "paste logad summary's table into README.md"
