from pathlib import Path

import pytest

from talent_scout.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(None, "openai/gpt-oss-120b", None, None, "gb", False, tmp_path / "checkpoints.sqlite", 2, 3, report_directory=tmp_path / "reports", cache_db=tmp_path / "cache.sqlite", preference_db=tmp_path / "preferences.sqlite", history_db=tmp_path / "history.sqlite")
