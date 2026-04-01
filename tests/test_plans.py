import os
import sys

import pytest

sys.path.append(os.getcwd())

from src.plans import (
    build_planner_messages,
    extract_assistant_response,
    generate_planner_response,
    parse_plan_json,
    plan_to_mermaid,
)


class FakeTensor:
    def to(self, device):
        return self


class FakeTokenizer:
    eos_token_id = 0

    def __init__(self, decoded_text):
        self.decoded_text = decoded_text

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False, return_tensors=None
    ):
        if tokenize:
            return FakeTensor()
        if add_generation_prompt:
            return "Prompt<|im_start|>assistant\n"
        return "Prompt"

    def batch_decode(self, outputs):
        return [self.decoded_text]


class FakeModel:
    device = "cpu"

    def generate(self, *args, **kwargs):
        return ["unused"]


class TestPlans:
    def test_build_planner_messages(self):
        messages = build_planner_messages("test query")
        assert messages[0]["role"] == "system"
        assert messages[1]["content"] == "test query"

    def test_extract_assistant_response_qwen_format(self):
        tokenizer = FakeTokenizer('<|im_start|>assistant\n{"analysis":"x","steps":[]}<|im_end|>')
        result = extract_assistant_response(tokenizer.decoded_text, tokenizer)
        assert result == '{"analysis":"x","steps":[]}'

    def test_extract_assistant_response_handles_assistant_prefix(self):
        response = 'Prompt Assistant:\n{"analysis":"x","steps":[]}'
        result = extract_assistant_response(response)
        assert result == '{"analysis":"x","steps":[]}'

    def test_extract_assistant_response_strips_code_fences(self):
        response = '```json\n{"analysis":"x","steps":[]}\n```'
        result = extract_assistant_response(response)
        assert result == '{"analysis":"x","steps":[]}'

    def test_generate_planner_response_uses_shared_extraction(self):
        model = FakeModel()
        tokenizer = FakeTokenizer(
            '<|im_start|>assistant\n{"analysis":"x","steps":[]}<|im_end|>'
        )
        result = generate_planner_response(model, tokenizer, "test query")
        assert result == '{"analysis":"x","steps":[]}'

    def test_parse_plan_json_returns_error_for_invalid_json(self):
        plan_json, error = parse_plan_json("not json")
        assert plan_json is None
        assert "JSON parse error" in error

    def test_plan_to_mermaid_includes_edges_and_styles(self):
        mermaid = plan_to_mermaid(
            {
                "steps": [
                    {
                        "id": 1,
                        "step_name": 'Collect "docs"',
                        "tool": "web_search",
                        "dependencies": [],
                    },
                    {
                        "id": 2,
                        "step_name": "Analyze\nresults",
                        "tool": "code_interpreter",
                        "dependencies": [1],
                    },
                ]
            }
        )
        assert '1["1. Collect' in mermaid
        assert "1 --> 2" in mermaid
        assert "style 1" in mermaid


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
