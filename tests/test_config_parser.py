import os
import sys
import tempfile

import pytest
import yaml

sys.path.append(os.getcwd())

from src.config_parser import (
    ConfigValidationError,
    check_environment,
    load_config,
    merge_config,
    parse_args,
    validate_config,
)


def make_minimal_config():
    return {
        "project": {"name": "test", "seed": 42, "output_dir": "outputs"},
        "data": {"train_path": "data/train.jsonl"},
        "model": {"base_model": "test/model", "max_seq_length": 2048},
        "lora": {"r": 64, "target_modules": ["q_proj"]},
        "training": {"batch_size": 2, "num_epochs": 1, "learning_rate": 1e-4},
    }


class TestConfigValidation:
    def test_valid_config(self):
        assert validate_config(make_minimal_config()) == []

    def test_missing_section(self):
        config = {"project": {"name": "test", "seed": 42, "output_dir": "outputs"}}
        missing = validate_config(config)
        assert any("section 'data'" in item.lower() for item in missing)

    def test_missing_keys_in_section(self):
        config = make_minimal_config()
        config["project"] = {"name": "test"}
        missing = validate_config(config)
        assert any("project.seed" in item.lower() for item in missing)
        assert any("project.output_dir" in item.lower() for item in missing)

    def test_validate_config_include_optional_is_stateless(self):
        config = make_minimal_config()
        assert validate_config(config) == []
        optional_errors = validate_config(config, include_optional=True)
        assert any("project.logging_dir" in item for item in optional_errors)
        assert validate_config(config) == []

    def test_invalid_type_is_reported(self):
        config = make_minimal_config()
        config["model"]["load_in_4bit"] = "false"
        errors = validate_config(config)
        assert any("model.load_in_4bit" in item for item in errors)

    def test_invalid_list_value_is_reported(self):
        config = make_minimal_config()
        config["lora"]["target_modules"] = []
        errors = validate_config(config)
        assert any("lora.target_modules" in item for item in errors)


class TestLoadConfig:
    def test_load_valid_yaml(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(make_minimal_config(), f)
            temp_path = f.name

        try:
            config = load_config(temp_path)
            assert config["project"]["name"] == "test"
            assert config["project"]["seed"] == 42
        finally:
            os.unlink(temp_path)

    def test_load_nonexistent_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")

    def test_load_empty_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("")
            temp_path = f.name

        try:
            with pytest.raises(ConfigValidationError):
                load_config(temp_path)
        finally:
            os.unlink(temp_path)

    def test_load_invalid_value_type(self):
        config = make_minimal_config()
        config["training"]["batch_size"] = "large"

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config, f)
            temp_path = f.name

        try:
            with pytest.raises(ConfigValidationError):
                load_config(temp_path)
        finally:
            os.unlink(temp_path)


class TestParseArgsAndMerge:
    def test_required_override_is_registered(self):
        args = parse_args(["--config", "test.yaml", "--training.batch_size", "8"])
        assert vars(args)["training.batch_size"] == 8

    def test_boolean_override_preserves_type(self):
        args = parse_args(
            ["--config", "test.yaml", "--model.load_in_4bit", "false"]
        )
        merged = merge_config(make_minimal_config(), args)
        assert merged["model"]["load_in_4bit"] is False

    def test_list_override_supports_repeated_and_csv_values(self):
        args = parse_args(
            [
                "--config",
                "test.yaml",
                "--lora.target_modules",
                "q_proj,k_proj",
                "--lora.target_modules",
                "v_proj",
            ]
        )
        merged = merge_config(make_minimal_config(), args)
        assert merged["lora"]["target_modules"] == ["q_proj", "k_proj", "v_proj"]

    def test_nullable_override_supports_none(self):
        args = parse_args(["--config", "test.yaml", "--model.dtype", "none"])
        merged = merge_config(make_minimal_config(), args)
        assert merged["model"]["dtype"] is None

    def test_invalid_override_is_rejected_when_validation_enabled(self):
        args = parse_args(["--config", "test.yaml", "--training.batch_size", "0"])
        with pytest.raises(ConfigValidationError):
            merge_config(make_minimal_config(), args, validate_result=True)

    def test_invalid_list_override_is_rejected_when_validation_enabled(self):
        args = parse_args(["--config", "test.yaml", "--lora.target_modules", ""])
        with pytest.raises(ConfigValidationError):
            merge_config(make_minimal_config(), args, validate_result=True)

    def test_merge_legacy_double_underscore_args(self):
        config = make_minimal_config()

        class MockArgs:
            def __init__(self):
                self.config = "test.yaml"
                self.training__batch_size = 8
                self.training__num_epochs = None
                self.training__learning_rate = None

        merged = merge_config(config, MockArgs())
        assert merged["training"]["batch_size"] == 8

    def test_merge_learning_rate(self):
        config = {"training": {"batch_size": 2, "num_epochs": 1, "learning_rate": 1e-4}}

        class MockArgs:
            def __init__(self):
                self.config = "test.yaml"
                self.training__batch_size = None
                self.training__num_epochs = None
                self.training__learning_rate = 5e-5

        merged = merge_config(config, MockArgs())
        assert merged["training"]["learning_rate"] == 5e-5


class TestCheckEnvironment:
    def test_all_vars_present(self):
        original = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = "test-key"

        try:
            missing = check_environment()
            assert missing == []
        finally:
            if original is None:
                del os.environ["OPENAI_API_KEY"]
            else:
                os.environ["OPENAI_API_KEY"] = original

    def test_missing_vars(self):
        original = os.environ.get("OPENAI_API_KEY")
        if "OPENAI_API_KEY" in os.environ:
            del os.environ["OPENAI_API_KEY"]

        try:
            missing = check_environment()
            assert "OPENAI_API_KEY" in missing
        finally:
            if original is not None:
                os.environ["OPENAI_API_KEY"] = original


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
