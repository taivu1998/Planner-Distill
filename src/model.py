import logging
from typing import Any, Dict, Tuple

logger = logging.getLogger("Planner")


def _get_fast_language_model():
    try:
        from unsloth import FastLanguageModel
    except ImportError as exc:
        raise RuntimeError(
            "Unsloth is required for model loading but is not installed in this environment."
        ) from exc

    return FastLanguageModel


def get_model_load_kwargs(
    config: Dict[str, Any], model_name: str, load_in_4bit: Any = None
) -> Dict[str, Any]:
    """Build consistent model-loading kwargs from config."""
    if load_in_4bit is None:
        load_in_4bit = config["model"].get("load_in_4bit", True)

    return {
        "model_name": model_name,
        "max_seq_length": config["model"].get("max_seq_length", 4096),
        "dtype": config["model"].get("dtype"),
        "load_in_4bit": load_in_4bit,
    }


def load_inference_model(
    config: Dict[str, Any], model_name: str
) -> Tuple[Any, Any]:
    """Load a model/tokenizer pair and enable inference mode."""
    fast_language_model = _get_fast_language_model()
    model, tokenizer = fast_language_model.from_pretrained(
        **get_model_load_kwargs(config, model_name=model_name)
    )
    fast_language_model.for_inference(model)
    return model, tokenizer


class StudentModel:
    @staticmethod
    def load(config: Dict[str, Any]) -> Tuple[Any, Any]:
        """
        Initializes Qwen-2.5-7B with Unsloth optimization and QLoRA adapters.

        Args:
            config: Configuration dictionary containing model, lora, and project settings.

        Returns:
            Tuple of (model, tokenizer)

        Raises:
            RuntimeError: If model loading or PEFT configuration fails.
        """
        try:
            fast_language_model = _get_fast_language_model()
            logger.info(f"Loading base model: {config['model']['base_model']}")
            model, tokenizer = fast_language_model.from_pretrained(
                **get_model_load_kwargs(
                    config, model_name=config["model"]["base_model"]
                )
            )
            logger.info("Base model loaded successfully")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load base model '{config['model']['base_model']}': {e}"
            ) from e

        try:
            logger.info("Configuring QLoRA adapters...")
            model = fast_language_model.get_peft_model(
                model,
                r=config["lora"]["r"],
                target_modules=config["lora"]["target_modules"],
                lora_alpha=config["lora"]["lora_alpha"],
                lora_dropout=config["lora"]["lora_dropout"],
                bias=config["lora"]["bias"],
                use_gradient_checkpointing=config["lora"]["use_gradient_checkpointing"],
                random_state=config["project"]["seed"],
            )
            logger.info("QLoRA adapters configured successfully")
        except Exception as e:
            raise RuntimeError(f"Failed to configure PEFT/QLoRA adapters: {e}") from e

        return model, tokenizer
