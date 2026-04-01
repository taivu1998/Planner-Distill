import sys
import os
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from transformers import TrainingArguments

sys.path.append(os.getcwd())
from src.utils import setup_logging, seed_everything
from src.config_parser import parse_args, load_config, merge_config
from src.model import StudentModel
from src.dataset import PlannerDataset
from src.constants import get_assistant_start_token


def main():
    from unsloth import is_bfloat16_supported

    # 1. Setup
    args = parse_args()
    config = merge_config(load_config(args.config), args, validate_result=True)
    logger = setup_logging()
    seed_everything(config["project"]["seed"])

    logger.info("Initializing Unsloth Model...")
    model, tokenizer = StudentModel.load(config)

    # 2. Data
    logger.info("Loading Dataset...")
    dataset_handler = PlannerDataset(config["data"]["train_path"], tokenizer)
    train_dataset = dataset_handler.load_data()

    # 3. Masking Strategy (Key Research Detail)
    # We only train on the PLAN, not the instruction.
    # Derive response template dynamically from tokenizer
    response_template = get_assistant_start_token(tokenizer)
    logger.info(f"Using response template: {repr(response_template)}")
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template, tokenizer=tokenizer
    )

    # 4. Training Config
    training_args = TrainingArguments(
        output_dir=config["project"]["output_dir"],
        per_device_train_batch_size=config["training"]["batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        warmup_steps=config["training"]["warmup_steps"],
        num_train_epochs=config["training"]["num_epochs"],
        learning_rate=config["training"]["learning_rate"],
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=config["training"]["logging_steps"],
        optim=config["training"]["optim"],
        weight_decay=config["training"]["weight_decay"],
        lr_scheduler_type=config["training"]["lr_scheduler_type"],
        seed=config["project"]["seed"],
        report_to="none",
    )

    # 5. Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        dataset_text_field="text",
        max_seq_length=config["model"]["max_seq_length"],
        data_collator=collator,  # Enforces strict masking
        dataset_num_proc=2,
        packing=False,
        args=training_args,
    )

    # 6. Train & Save
    logger.info("Starting QLoRA Training...")
    trainer.train()

    logger.info(f"Saving artifacts to {config['project']['output_dir']}")
    # Use trainer.save_model() for proper checkpoint handling with gradient checkpointing
    trainer.save_model()
    model.save_pretrained(config["project"]["output_dir"])
    tokenizer.save_pretrained(config["project"]["output_dir"])
    logger.info("Model and tokenizer saved successfully.")


if __name__ == "__main__":
    main()
