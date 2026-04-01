import argparse
import asyncio
import json
import os
import sys

import pytest

sys.path.append(os.getcwd())

from scripts import generate_data


def make_config(train_path: str):
    return {
        "project": {"name": "test", "seed": 42, "output_dir": "outputs"},
        "data": {"train_path": train_path, "num_samples": 4},
        "model": {
            "base_model": "test/model",
            "max_seq_length": 2048,
            "dtype": None,
            "load_in_4bit": False,
        },
        "lora": {
            "r": 64,
            "target_modules": ["q_proj"],
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "bias": "none",
            "use_gradient_checkpointing": "unsloth",
        },
        "training": {
            "batch_size": 2,
            "gradient_accumulation_steps": 4,
            "warmup_steps": 10,
            "num_epochs": 1,
            "learning_rate": 1e-4,
            "logging_steps": 1,
            "optim": "adamw_8bit",
            "weight_decay": 0.01,
            "lr_scheduler_type": "linear",
        },
    }


class TestGenerateDataConfigOverrides:
    def test_main_applies_merged_cli_overrides(self, monkeypatch, tmp_path):
        base_train_path = tmp_path / "train_base.jsonl"
        override_train_path = tmp_path / "train_override.jsonl"

        monkeypatch.setattr(generate_data, "check_prerequisites", lambda: None)
        monkeypatch.setattr(
            generate_data,
            "parse_args",
            lambda: argparse.Namespace(
                config="configs/config.yaml",
                **{
                    "data.train_path": str(override_train_path),
                    "data.num_samples": 1,
                },
            ),
        )
        monkeypatch.setattr(
            generate_data,
            "load_config",
            lambda _: make_config(str(base_train_path)),
        )
        monkeypatch.setattr(generate_data, "load_gaia_questions", lambda num_samples=0: [])
        monkeypatch.setattr(
            generate_data,
            "generate_synthetic_queries",
            lambda num_samples=1: ["synthetic query"],
        )
        monkeypatch.setattr(generate_data.random, "shuffle", lambda items: None)

        async def fake_process_batch(client, queries, batch_size=10, desc="Generating"):
            assert queries == ["synthetic query"]
            return [
                {
                    "instruction": "synthetic query",
                    "plan_json": json.dumps(
                        {
                            "analysis": "test",
                            "steps": [
                                {
                                    "id": 1,
                                    "step_name": "Step 1",
                                    "tool": "web_search",
                                    "query": "q",
                                    "dependencies": [],
                                    "rationale": "r",
                                }
                            ],
                        }
                    ),
                }
            ]

        monkeypatch.setattr(generate_data, "process_batch", fake_process_batch)
        monkeypatch.setattr(generate_data, "AsyncOpenAI", lambda: object())

        asyncio.run(generate_data.main())

        assert override_train_path.exists()
        assert not base_train_path.exists()

        eval_path = override_train_path.parent / override_train_path.name.replace(
            "train_", "eval_"
        )
        assert eval_path.exists()

        with open(override_train_path, "r", encoding="utf-8") as f:
            train_rows = [json.loads(line) for line in f if line.strip()]
        assert len(train_rows) == 0

        with open(eval_path, "r", encoding="utf-8") as f:
            eval_rows = [json.loads(line) for line in f if line.strip()]
        assert len(eval_rows) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
