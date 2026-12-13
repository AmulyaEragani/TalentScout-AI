import pytest
from langchain_core.tools import tool

from talent_scout.config import Settings
from talent_scout.llm import LLMConfigurationError, get_chat_model


def test_live_mode_is_required_before_chatgroq_is_constructed(settings: Settings) -> None:
    with pytest.raises(LLMConfigurationError, match="disabled"):
        get_chat_model(settings)


def test_chatgroq_binds_a_tool_without_network_access(tmp_path) -> None:
    settings = Settings("test-key-not-used", "openai/gpt-oss-120b", None, None, "gb", True, tmp_path / "db.sqlite", 2, 3)

    @tool
    def sample_tool(query: str) -> str:
        """Testing-only tool."""
        return query

    assert get_chat_model(settings).bind_tools([sample_tool]) is not None
