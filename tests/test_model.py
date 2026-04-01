import os
import sys

import pytest

sys.path.append(os.getcwd())

from src.model import get_model_load_kwargs


def make_config(load_in_4bit=False):
    return {
        "project": {"output_dir": "outputs/checkpoints"},
        "model": {
            "base_model": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
            "max_seq_length": 4096,
            "dtype": None,
            "load_in_4bit": load_in_4bit,
        },
    }


class TestModelLoadingConfig:
    def test_get_model_load_kwargs_uses_config_quantization_flag(self):
        kwargs = get_model_load_kwargs(
            make_config(load_in_4bit=False), model_name="outputs/checkpoints"
        )
        assert kwargs["load_in_4bit"] is False

    def test_get_model_load_kwargs_allows_explicit_override(self):
        kwargs = get_model_load_kwargs(
            make_config(load_in_4bit=False),
            model_name="base-model",
            load_in_4bit=True,
        )
        assert kwargs["load_in_4bit"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
