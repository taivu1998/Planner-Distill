import sys
import os
import pytest

sys.path.append(os.getcwd())

from src.constants import (
    SYSTEM_PROMPT,
    VALID_TOOLS,
    RESPONSE_TEMPLATE_FALLBACK,
    get_response_template,
    get_assistant_start_token,
)


class TestSystemPrompt:
    """Tests for SYSTEM_PROMPT constant."""

    def test_system_prompt_exists(self):
        """SYSTEM_PROMPT should exist and be non-empty."""
        assert SYSTEM_PROMPT is not None
        assert len(SYSTEM_PROMPT) > 0

    def test_system_prompt_contains_key_phrases(self):
        """SYSTEM_PROMPT should contain key phrases."""
        assert "Principal Research Architect" in SYSTEM_PROMPT
        assert "Directed Acyclic Graph" in SYSTEM_PROMPT
        assert "web_search" in SYSTEM_PROMPT


class TestValidTools:
    """Tests for VALID_TOOLS constant."""

    def test_valid_tools_are_defined(self):
        """VALID_TOOLS should contain expected tools."""
        assert "web_search" in VALID_TOOLS
        assert "read_doc" in VALID_TOOLS
        assert "code_interpreter" in VALID_TOOLS

    def test_valid_tools_is_tuple(self):
        """VALID_TOOLS should be a tuple (immutable)."""
        assert isinstance(VALID_TOOLS, tuple)


class TestGetResponseTemplate:
    """Tests for get_response_template function."""

    def test_fallback_when_no_chat_template(self):
        """Should return fallback when tokenizer has no chat_template."""

        class MockTokenizer:
            chat_template = None

        result = get_response_template(MockTokenizer())
        assert result == RESPONSE_TEMPLATE_FALLBACK

    def test_fallback_when_chat_template_is_none(self):
        """Should return fallback when chat_template is explicitly None."""

        class MockTokenizer:
            chat_template = None

        result = get_response_template(MockTokenizer())
        assert result == RESPONSE_TEMPLATE_FALLBACK


class TestGetAssistantStartToken:
    """Tests for get_assistant_start_token function."""

    def test_returns_string(self):
        """Should return a string."""

        class MockTokenizer:
            pass

        # Should still return fallback
        result = get_assistant_start_token(MockTokenizer())
        assert isinstance(result, str)
        assert len(result) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
