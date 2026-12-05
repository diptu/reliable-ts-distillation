from pathlib import Path


def test_project_root_exists() -> None:
    assert Path("pyproject.toml").is_file()
