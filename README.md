# Planner-Distill

LLM planning distillation for structured research workflows.

Planner-Distill is a research-oriented codebase for teaching a smaller model to generate execution plans instead of final answers. The system learns to produce JSON plans shaped as directed acyclic graphs (DAGs), where each step has a tool choice, dependencies, and a rationale. The goal is to make model behavior more inspectable, more modular, and easier to validate than free-form reasoning traces.

## Why This Project Exists

Most LLM pipelines optimize for direct answer quality. This project takes a different angle:

1. Ask a stronger model to produce structured plans for difficult research queries.
2. Distill that behavior into a smaller model using supervised fine-tuning.
3. Validate outputs programmatically instead of relying only on subjective inspection.
4. Evaluate both structural correctness and judged coherence.

That makes Planner-Distill useful for:

- planning-focused model experiments
- structured-agent research
- DAG-based orchestration prototypes
- studies of decomposition quality, parallelism, and tool selection

## What The Model Produces

The target output is a JSON object like this:

```json
{
  "analysis": "Brief analysis of constraints and likely bottlenecks.",
  "steps": [
    {
      "id": 1,
      "step_name": "Identify key entities",
      "tool": "web_search",
      "query": "Search query or analysis instruction",
      "dependencies": [],
      "rationale": "Why this step is needed"
    }
  ]
}
```

Each plan is expected to be:

- valid JSON
- structurally valid
- a valid DAG
- reasonably coherent for the input query

## Core Capabilities

### Distillation pipeline

- Generates plan supervision data using OpenAI models
- Fine-tunes a student model with QLoRA
- Trains on assistant output only via completion masking
- Saves checkpoints for inference, evaluation, and demo use

### Planning validation

- Validates required step fields
- Verifies tool names
- Checks dependency references
- Rejects cyclic graphs
- Computes simple graph metrics such as step count, parallelism, and critical path length

### Evaluation workflow

- Compares baseline and fine-tuned models
- Measures JSON validity
- Measures DAG validity
- Uses an LLM judge for logical coherence
- Saves machine-readable evaluation results

### Interactive demo

- Runs a Streamlit UI for manual inspection
- Renders plans as Mermaid flowcharts
- Shows validity and graph metrics
- Supports JSON export

## Repository Structure

```text
Planner-Distill/
├── configs/
│   └── config.yaml
├── scripts/
│   ├── app.py
│   ├── evaluate.py
│   ├── generate_data.py
│   ├── inference.py
│   └── train.py
├── src/
│   ├── config_parser.py
│   ├── constants.py
│   ├── dataset.py
│   ├── model.py
│   ├── plans.py
│   └── utils.py
├── tests/
├── Makefile
├── requirements.txt
└── requirements-gpu.txt
```

## Architecture Overview

```text
Research Query
    ↓
Teacher-Generated Planning Data
    ↓
Chat-Formatted Training Dataset
    ↓
QLoRA Fine-Tuning
    ↓
Student Planner Model
    ↓
Inference / Evaluation / Demo
```

The current codebase is organized around four runtime concerns:

1. `src/config_parser.py`
   Configuration schema, validation, and dotted CLI override handling.

2. `src/model.py`
   Model-loading helpers for training and inference.

3. `src/plans.py`
   Shared planner prompt assembly, assistant-response extraction, JSON parsing, and Mermaid generation.

4. `src/utils.py`
   Seeding, logging, and DAG validation utilities.

## Requirements

### Python

- Python 3.10 or newer

### For data generation and judged evaluation

- `OPENAI_API_KEY` must be set

### For training or model-backed inference/demo

- A working installation of `unsloth`
- For 4-bit QLoRA training, a Linux CUDA environment is strongly recommended

### Important environment note

`requirements.txt` includes the general Python stack, but `unsloth` lives in [requirements-gpu.txt](/Users/vuductai/Documents/Projects/llm/Planner-Distill/requirements-gpu.txt). If you want to run training, inference, evaluation against checkpoints, or the Streamlit demo with the student model, you will typically need the GPU requirements installed as well.

## Installation

### 1. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install base dependencies

```bash
pip install -r requirements.txt
```

### 3. Install GPU / Unsloth dependencies when needed

```bash
pip install -r requirements-gpu.txt
```

This is the recommended path when you want to:

- fine-tune the planner
- load checkpoints with Unsloth
- run inference with the trained model
- use the Streamlit demo

### 4. Set your OpenAI API key

```bash
export OPENAI_API_KEY="your-api-key-here"
```

You can also start from the sample environment file:

```bash
cp .env.example .env
```

## Quickstart

### End-to-end flow

```bash
make install
make gen-data
make train
make infer
make evaluate
make demo
```

### What each step does

#### `make gen-data`

Runs:

```bash
venv/bin/python scripts/generate_data.py --config configs/config.yaml
```

This:

- loads GAIA questions when available
- generates additional synthetic queries
- asks OpenAI for structured research plans
- validates the generated plans
- writes train and eval JSONL files

Expected outputs:

- `data/train_plans.jsonl`
- `data/eval_plans.jsonl`

#### `make train`

Runs:

```bash
venv/bin/python scripts/train.py --config configs/config.yaml
```

This:

- loads the student model
- formats the dataset as chat examples
- applies completion-only masking
- fine-tunes with QLoRA
- saves the resulting checkpoint

Expected output:

- `outputs/checkpoints/`

#### `make infer`

Runs:

```bash
venv/bin/python scripts/inference.py --config configs/config.yaml --query "Design a new protein folding experiment."
```

This:

- loads the configured checkpoint
- generates a plan
- validates the output
- prints metrics and Mermaid text

#### `make evaluate`

Runs:

```bash
venv/bin/python scripts/evaluate.py --config configs/config.yaml --num-samples 50
```

This:

- evaluates a baseline model
- evaluates the fine-tuned model
- computes structural metrics
- calls an LLM judge for coherence
- writes evaluation artifacts

Expected output directory:

- `outputs/eval/`

#### `make demo`

Runs:

```bash
venv/bin/streamlit run scripts/app.py
```

This opens a local Streamlit app where you can:

- enter a query
- generate a plan
- inspect JSON validity and DAG validity
- view graph metrics
- visualize the plan as Mermaid
- download the plan as JSON

## Configuration

The main configuration lives in [configs/config.yaml](/Users/vuductai/Documents/Projects/llm/Planner-Distill/configs/config.yaml).

Current default configuration:

```yaml
project:
  name: "planner-distillation"
  seed: 3407
  output_dir: "outputs/checkpoints"
  logging_dir: "logs"

data:
  num_samples: 500
  train_path: "data/train_plans.jsonl"

model:
  base_model: "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
  max_seq_length: 4096
  dtype: null
  load_in_4bit: true

lora:
  r: 64
  target_modules:
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"
  lora_alpha: 16
  lora_dropout: 0
  bias: "none"
  use_gradient_checkpointing: "unsloth"

training:
  batch_size: 2
  gradient_accumulation_steps: 4
  warmup_steps: 10
  num_epochs: 1
  learning_rate: 2.0e-4
  logging_steps: 1
  optim: "adamw_8bit"
  weight_decay: 0.01
  lr_scheduler_type: "linear"
```

### High-impact config knobs

#### `data.num_samples`

How many planning examples to generate.

#### `data.train_path`

Path where the training JSONL dataset will be written. The evaluation file path is derived automatically by replacing `train_` with `eval_`.

#### `model.base_model`

Base model identifier to fine-tune or evaluate against.

#### `model.max_seq_length`

Sequence length used for training and inference.

#### `model.dtype`

Optional dtype override. `null` means auto-detect.

#### `model.load_in_4bit`

Controls quantized model loading. This is now respected across training, inference, evaluation, and demo loading paths.

#### `lora.target_modules`

Modules targeted by QLoRA adapters.

#### `training.batch_size`

Per-device train batch size.

## CLI Overrides

Shared dotted config overrides are currently supported by:

- `scripts/train.py`
- `scripts/generate_data.py`

Examples:

```bash
python scripts/train.py \
  --config configs/config.yaml \
  --training.batch_size 4 \
  --training.learning_rate 1e-4
```

```bash
python scripts/generate_data.py \
  --config configs/config.yaml \
  --data.num_samples 100 \
  --data.train_path data/train_small.jsonl
```

List-valued overrides are supported too:

```bash
python scripts/train.py \
  --config configs/config.yaml \
  --lora.target_modules q_proj,k_proj \
  --lora.target_modules v_proj
```

Nullable values can be set explicitly:

```bash
python scripts/train.py \
  --config configs/config.yaml \
  --model.dtype none
```

Invalid override values now fail fast during config validation instead of breaking later during execution.

## Data Generation Details

The generation pipeline combines two sources:

1. GAIA questions, when available
2. synthetic templated research queries

The teacher model is prompted to produce plans matching the target JSON schema. Generated outputs are validated before being written to disk.

Each JSONL row looks like:

```json
{
  "instruction": "Compare the AI strategies of two companies.",
  "plan_json": "{\"analysis\": \"...\", \"steps\": [...]}"
}
```

The training dataset is then reformatted into chat-style text by [src/dataset.py](/Users/vuductai/Documents/Projects/llm/Planner-Distill/src/dataset.py).

## Training Details

Training uses:

- `trl.SFTTrainer`
- Unsloth model loading
- QLoRA adapters
- completion-only masking via `DataCollatorForCompletionOnlyLM`

The masking strategy is important: the model is trained on the planner response, not on reproducing the input question text.

## Inference Details

Inference uses the same shared planner utilities as the app and evaluation flow:

- planner messages are constructed consistently
- assistant output extraction is centralized
- JSON parsing behavior is shared
- Mermaid generation is reusable

This reduces drift across entry points and makes evaluation more trustworthy.

## Evaluation Details

The evaluation script reports:

1. JSON validity percentage
2. DAG validity percentage
3. average coherence score

The coherence score is judged by an OpenAI model and cached in:

- `outputs/eval/coherence_cache.json`

The main evaluation artifact is:

- `outputs/eval/evaluation_results.json`

If baseline evaluation is enabled, the script also produces:

- `outputs/eval/radar_chart.png`

## Demo Details

The Streamlit app:

- loads the configured fine-tuned checkpoint
- generates a plan for a user query
- renders plan validity and graph metrics
- displays Mermaid code
- offers JSON download

Because model loading now respects `model.load_in_4bit`, the demo can be configured for non-4bit environments when the underlying checkpoint and runtime support it.

## Validation And Testing

The repository includes tests for:

- config validation and override handling
- constants and assistant-prefix helpers
- DAG validation and graph metrics
- shared planner parsing helpers
- model-loading config behavior
- generate-data override integration

Run the suite with:

```bash
venv/bin/pytest tests -q
```

At the time of the latest code update, the suite passes with:

```text
57 passed
```

## Output Locations

Common outputs:

- training data: `data/train_plans.jsonl`
- eval data: `data/eval_plans.jsonl`
- logs: `logs/`
- checkpoints: `outputs/checkpoints/`
- evaluation artifacts: `outputs/eval/`

## Troubleshooting

### `OPENAI_API_KEY` is missing

You will hit this in:

- `scripts/generate_data.py`
- `scripts/evaluate.py`

Fix:

```bash
export OPENAI_API_KEY="your-api-key-here"
```

### `unsloth` is not installed

You will hit this in model-backed flows such as:

- training
- inference
- evaluation
- demo

Fix:

```bash
pip install -r requirements-gpu.txt
```

### 4-bit loading fails

Possible causes:

- unsupported environment
- missing quantization dependencies
- checkpoint/runtime mismatch

Try:

1. install the GPU requirements
2. set `model.load_in_4bit: false` in [configs/config.yaml](/Users/vuductai/Documents/Projects/llm/Planner-Distill/configs/config.yaml) if your environment and checkpoint are intended for full precision

### CLI override is rejected

This usually means:

- the field name is unsupported
- the value has the wrong type
- the resulting config would be invalid

Examples:

- `--training.batch_size 0` is rejected
- `--lora.target_modules ""` is rejected

### Evaluation reports low JSON validity unexpectedly

Planner-Distill now centralizes assistant-response extraction, but low validity can still happen if:

- the checkpoint is undertrained
- the model is not instruction-aligned for the target schema
- generation settings produce unstable outputs

## Limitations

Current limitations of the repository:

1. The project is built around a planning-only objective, not answer execution.
2. The student model path is currently centered on the Unsloth + QLoRA workflow.
3. Judged evaluation depends on external API calls.
4. The demo is designed for interactive inspection, not production serving.

## Recommended Next Steps

If you are starting fresh, the most useful sequence is:

1. generate a small dataset with `--data.num_samples`
2. verify the JSONL outputs
3. train a checkpoint
4. run inference on a few custom prompts
5. evaluate on a subset
6. launch the demo for qualitative inspection

## License

No license file is currently present in the workspace. If you plan to distribute the project publicly, add an explicit license file at the repository root.
