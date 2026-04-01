import os
import json
import logging
from datasets import Dataset
from typing import List, Dict, Optional
from src.constants import SYSTEM_PROMPT, RESPONSE_TEMPLATE_FALLBACK

logger = logging.getLogger("Planner")


class PlannerDataset:
    def __init__(self, data_path: str, tokenizer):
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.system_prompt = SYSTEM_PROMPT
        self._check_tokenizer()

    def _check_tokenizer(self):
        """Check if tokenizer has chat template support, fallback if not."""
        has_chat_template = (
            hasattr(self.tokenizer, "chat_template")
            and self.tokenizer.chat_template is not None
        )

        if not has_chat_template:
            logger.warning(
                "Tokenizer does not have chat_template defined. "
                "Using manual formatting fallback."
            )
            self._use_fallback = True
        else:
            self._use_fallback = False

    def _format_with_template(self, messages: List[Dict[str, str]]) -> str:
        """Format messages using tokenizer's chat template."""
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

    def _format_manual(self, messages: List[Dict[str, str]]) -> str:
        """Manual formatting fallback when tokenizer lacks chat template."""
        text = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if role == "system":
                text += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                text += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                text += f"<|im_start|>assistant\n{content}<|im_end|>\n"

        return text

    def load_data(self) -> Dataset:
        """
        Loads JSONL data and applies ChatML formatting.

        If tokenizer lacks chat_template, falls back to manual formatting.
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(
                f"Training data not found at: {self.data_path}\n"
                f"Please run 'make gen-data' first to generate training data."
            )

        with open(self.data_path, "r") as f:
            raw_data = [json.loads(line) for line in f]

        if len(raw_data) == 0:
            raise ValueError(
                f"Training data file is empty: {self.data_path}\n"
                f"Please run 'make gen-data' to generate training data."
            )

        dataset = Dataset.from_list(raw_data)

        # Choose formatting method
        if self._use_fallback:
            formatter = self._format_manual
            logger.info("Using manual message formatting (fallback)")
        else:
            formatter = self._format_with_template
            logger.info("Using tokenizer chat template")

        def format_chat(example):
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": example["instruction"]},
                {"role": "assistant", "content": example["plan_json"]},
            ]

            text = formatter(messages)
            return {"text": text}

        return dataset.map(format_chat)
