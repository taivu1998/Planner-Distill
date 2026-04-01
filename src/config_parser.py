import argparse
import copy
import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger("Planner")


@dataclass(frozen=True)
class ConfigFieldSpec:
    required: bool
    value_type: Any
    parser: Optional[Callable[[str], Any]] = None
    is_list: bool = False
    item_type: Optional[type] = None
    allow_none: bool = False
    non_empty: bool = False
    min_value: Optional[float] = None
    allowed_values: Optional[Tuple[Any, ...]] = None


def parse_bool(value: str) -> bool:
    """Parse a boolean CLI value with strict validation."""
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(
        f"Invalid boolean value '{value}'. Use true/false, yes/no, or 1/0."
    )


def parse_nullable_string(value: str) -> Optional[str]:
    """Parse a string that can also be explicitly set to null."""
    normalized = value.strip().lower()
    if normalized in {"none", "null"}:
        return None
    return value


def parse_gradient_checkpointing(value: str) -> Any:
    """Parse gradient checkpointing CLI input."""
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    return value


CONFIG_SCHEMA: Dict[str, Dict[str, ConfigFieldSpec]] = {
    "project": {
        "name": ConfigFieldSpec(required=True, value_type=str, non_empty=True),
        "seed": ConfigFieldSpec(required=True, value_type=int),
        "output_dir": ConfigFieldSpec(required=True, value_type=str, non_empty=True),
        "logging_dir": ConfigFieldSpec(required=False, value_type=str, non_empty=True),
    },
    "data": {
        "train_path": ConfigFieldSpec(required=True, value_type=str, non_empty=True),
        "num_samples": ConfigFieldSpec(required=False, value_type=int, min_value=1),
    },
    "model": {
        "base_model": ConfigFieldSpec(required=True, value_type=str, non_empty=True),
        "max_seq_length": ConfigFieldSpec(
            required=True, value_type=int, min_value=1
        ),
        "dtype": ConfigFieldSpec(
            required=False,
            value_type=str,
            parser=parse_nullable_string,
            allow_none=True,
        ),
        "load_in_4bit": ConfigFieldSpec(
            required=False, value_type=bool, parser=parse_bool
        ),
    },
    "lora": {
        "r": ConfigFieldSpec(required=True, value_type=int, min_value=1),
        "target_modules": ConfigFieldSpec(
            required=True,
            value_type=list,
            is_list=True,
            item_type=str,
            non_empty=True,
        ),
        "lora_alpha": ConfigFieldSpec(required=False, value_type=float, min_value=0),
        "lora_dropout": ConfigFieldSpec(required=False, value_type=float, min_value=0),
        "bias": ConfigFieldSpec(required=False, value_type=str, non_empty=True),
        "use_gradient_checkpointing": ConfigFieldSpec(
            required=False,
            value_type=(bool, str),
            parser=parse_gradient_checkpointing,
            non_empty=True,
        ),
    },
    "training": {
        "batch_size": ConfigFieldSpec(required=True, value_type=int, min_value=1),
        "num_epochs": ConfigFieldSpec(required=True, value_type=int, min_value=1),
        "learning_rate": ConfigFieldSpec(
            required=True, value_type=float, min_value=0
        ),
        "gradient_accumulation_steps": ConfigFieldSpec(
            required=False, value_type=int, min_value=1
        ),
        "warmup_steps": ConfigFieldSpec(required=False, value_type=int, min_value=0),
        "logging_steps": ConfigFieldSpec(required=False, value_type=int, min_value=1),
        "optim": ConfigFieldSpec(required=False, value_type=str, non_empty=True),
        "weight_decay": ConfigFieldSpec(required=False, value_type=float, min_value=0),
        "lr_scheduler_type": ConfigFieldSpec(
            required=False, value_type=str, non_empty=True
        ),
    },
}

REQUIRED_KEYS = {
    section: [key for key, spec in fields.items() if spec.required]
    for section, fields in CONFIG_SCHEMA.items()
}
OPTIONAL_KEYS = {
    section: [key for key, spec in fields.items() if not spec.required]
    for section, fields in CONFIG_SCHEMA.items()
}


class ConfigValidationError(Exception):
    """Raised when config validation fails."""

    pass


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool)) or isinstance(
        value, float
    )


def _build_keys_to_check(include_optional: bool) -> Dict[str, List[str]]:
    keys_to_check: Dict[str, List[str]] = {}
    for section, fields in CONFIG_SCHEMA.items():
        keys_to_check[section] = [
            key
            for key, spec in fields.items()
            if spec.required or include_optional
        ]
    return keys_to_check


def _validate_scalar_type(field_name: str, value: Any, spec: ConfigFieldSpec) -> List[str]:
    if value is None:
        if spec.allow_none:
            return []
        return [f"Key '{field_name}' cannot be null"]

    expected_type = spec.value_type
    if expected_type is int:
        if not _is_int(value):
            return [f"Key '{field_name}' must be an integer"]
    elif expected_type is float:
        if not _is_number(value):
            return [f"Key '{field_name}' must be a number"]
    elif expected_type is bool:
        if not isinstance(value, bool):
            return [f"Key '{field_name}' must be a boolean"]
    elif isinstance(expected_type, tuple):
        validators = []
        for item_type in expected_type:
            if item_type is int:
                validators.append(_is_int(value))
            elif item_type is float:
                validators.append(_is_number(value))
            else:
                validators.append(isinstance(value, item_type))
        if not any(validators):
            type_names = ", ".join(t.__name__ for t in expected_type)
            return [f"Key '{field_name}' must be one of: {type_names}"]
    elif not isinstance(value, expected_type):
        return [f"Key '{field_name}' must be of type {expected_type.__name__}"]

    return []


def _validate_value(field_name: str, value: Any, spec: ConfigFieldSpec) -> List[str]:
    errors: List[str] = []

    if spec.is_list:
        if not isinstance(value, list):
            return [f"Key '{field_name}' must be a list"]
        if spec.non_empty and len(value) == 0:
            errors.append(f"Key '{field_name}' must not be empty")
        for item in value:
            if spec.item_type and not isinstance(item, spec.item_type):
                errors.append(
                    f"Key '{field_name}' must contain only {spec.item_type.__name__} values"
                )
        return errors

    errors.extend(_validate_scalar_type(field_name, value, spec))
    if errors or value is None:
        return errors

    if spec.non_empty and isinstance(value, str) and not value.strip():
        errors.append(f"Key '{field_name}' must not be empty")

    if spec.min_value is not None and _is_number(value) and value < spec.min_value:
        comparator = "greater than or equal to" if spec.min_value == 0 else "at least"
        errors.append(f"Key '{field_name}' must be {comparator} {spec.min_value}")

    if spec.allowed_values and value not in spec.allowed_values:
        allowed = ", ".join(str(item) for item in spec.allowed_values)
        errors.append(f"Key '{field_name}' must be one of: {allowed}")

    return errors


def validate_config(
    config: Dict[str, Any], include_optional: bool = False
) -> List[str]:
    """
    Validate configuration shape and known value types.

    Args:
        config: The configuration dictionary to validate.
        include_optional: Whether optional keys should be required too.

    Returns:
        List of validation errors.
    """
    if not isinstance(config, dict):
        return ["Config must be a dictionary"]

    errors: List[str] = []
    keys_to_check = _build_keys_to_check(include_optional)

    for section, keys in keys_to_check.items():
        if section not in config:
            errors.append(f"Section '{section}' is missing")
            continue

        section_value = config[section]
        if not isinstance(section_value, dict):
            errors.append(f"Section '{section}' must be a dictionary")
            continue

        for key in keys:
            if key not in section_value:
                errors.append(f"Key '{section}.{key}' is missing")

        for key, value in section_value.items():
            spec = CONFIG_SCHEMA.get(section, {}).get(key)
            if spec is None:
                continue
            errors.extend(_validate_value(f"{section}.{key}", value, spec))

    return errors


def load_config(config_path: str, validate: bool = True) -> Dict[str, Any]:
    """
    Load and optionally validate a YAML config file.

    Args:
        config_path: Path to the YAML config file
        validate: Whether to validate config keys and types

    Returns:
        Parsed config dictionary
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            f"Please ensure the config file exists at the specified path."
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ConfigValidationError(f"Config file is empty or invalid: {config_path}")

    if validate:
        validation_errors = validate_config(config)
        if validation_errors:
            raise ConfigValidationError(
                "Config validation failed. Issues:\n  - "
                + "\n  - ".join(validation_errors)
            )

    return config


def _get_argparse_type(spec: ConfigFieldSpec) -> Callable[[str], Any]:
    if spec.parser is not None:
        return spec.parser
    if spec.value_type is bool:
        return parse_bool
    if spec.value_type is int:
        return int
    if spec.value_type is float:
        return float
    return str


def parse_args(extra_args: Optional[List[str]] = None) -> argparse.Namespace:
    """
    Allows CLI overrides for any known config value using dotted notation.

    Example:
        python train.py --config config.yaml --training.batch_size 4
        python train.py --config config.yaml --model.max_seq_length 2048
        python train.py --config config.yaml --lora.r 32
    """
    parser = argparse.ArgumentParser(description="Planner Distillation")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")

    for section, fields in CONFIG_SCHEMA.items():
        for key, spec in fields.items():
            arg_name = f"--{section}.{key}"
            kwargs: Dict[str, Any] = {
                "dest": f"{section}.{key}",
                "default": argparse.SUPPRESS,
                "help": f"Override {section}.{key}",
            }

            if spec.is_list:
                kwargs["action"] = "append"
                kwargs["type"] = str
            else:
                kwargs["type"] = _get_argparse_type(spec)

            parser.add_argument(arg_name, **kwargs)

    return parser.parse_args(extra_args)


def _split_cli_list_value(raw_value: str) -> List[str]:
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def _normalize_override_value(spec: ConfigFieldSpec, value: Any) -> Any:
    if value is None:
        return None

    if spec.is_list:
        items: List[str] = []
        for raw_item in value:
            if isinstance(raw_item, str):
                items.extend(_split_cli_list_value(raw_item))
            else:
                items.append(raw_item)
        return items

    return value


def merge_config(
    config: Dict[str, Any],
    args: argparse.Namespace,
    validate_result: bool = False,
) -> Dict[str, Any]:
    """
    Merge CLI overrides into a config dictionary.

    Args:
        config: Base configuration dictionary.
        args: Parsed CLI arguments or compatible object.
        validate_result: Whether to validate the merged config before returning.
    """
    merged = copy.deepcopy(config)
    args_dict = vars(args)
    namespace_args = isinstance(args, argparse.Namespace)

    for key, value in args_dict.items():
        if key == "config":
            continue

        if value is None and not namespace_args:
            continue

        if "." in key:
            section, subkey = key.split(".", 1)
        elif "__" in key:
            section, subkey = key.split("__", 1)
        else:
            continue

        spec = CONFIG_SCHEMA.get(section, {}).get(subkey)
        if spec is None:
            logger.warning(f"Unknown CLI override '{key}', ignoring")
            continue

        if section not in merged or not isinstance(merged[section], dict):
            merged[section] = {}

        normalized_value = _normalize_override_value(spec, value)
        old_value = merged[section].get(subkey)
        merged[section][subkey] = normalized_value

        logger.info(
            "Config override: %s.%s = %r -> %r",
            section,
            subkey,
            old_value,
            normalized_value,
        )

    if validate_result:
        validation_errors = validate_config(merged)
        if validation_errors:
            raise ConfigValidationError(
                "Config validation failed after applying CLI overrides. Issues:\n  - "
                + "\n  - ".join(validation_errors)
            )

    return merged


def check_environment() -> List[str]:
    """
    Check if required environment variables are set.

    Returns:
        List of missing variables.
    """
    required_vars = ["OPENAI_API_KEY"]
    missing = []

    for var in required_vars:
        if not os.environ.get(var):
            missing.append(var)

    return missing
