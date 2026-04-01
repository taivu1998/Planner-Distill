"""
LLM-as-a-Judge Evaluation Pipeline

Evaluates the fine-tuned planner model against baseline using:
1. Syntactic Validity (%) - Is the output valid JSON?
2. DAG Validity (%) - Is the output a cycle-free graph?
3. Logical Coherence (1-5) - LLM-judged dependency logic quality
"""

import sys
import os
import json
import asyncio
import argparse
import hashlib
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
import matplotlib.pyplot as plt
import numpy as np
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

sys.path.append(os.getcwd())
from src.config_parser import load_config, check_environment
from src.constants import SYSTEM_PROMPT
from src.model import load_inference_model
from src.plans import generate_planner_response
from src.utils import DAGValidator, setup_logging

logger = setup_logging()

# Cache for coherence evaluations to avoid redundant LLM calls
COHERENCE_CACHE: Dict[str, tuple[float, str]] = {}
CACHE_FILE = "outputs/eval/coherence_cache.json"


def load_coherence_cache() -> Dict[str, tuple]:
    """Load coherence evaluation cache from file."""
    global COHERENCE_CACHE
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r") as f:
                data = json.load(f)
                # Convert stored format back to tuple
                COHERENCE_CACHE = {k: tuple(v) for k, v in data.items()}
                logger.info(
                    f"Loaded {len(COHERENCE_CACHE)} cached coherence evaluations"
                )
        except Exception as e:
            logger.warning(f"Failed to load coherence cache: {e}")
            COHERENCE_CACHE = {}
    return COHERENCE_CACHE


def save_coherence_cache():
    """Save coherence evaluation cache to file."""
    try:
        os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
        # Convert tuples to lists for JSON serialization
        data = {k: list(v) for k, v in COHERENCE_CACHE.items()}
        with open(CACHE_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        logger.warning(f"Failed to save coherence cache: {e}")


def get_cache_key(query: str, plan_json: dict) -> str:
    """Generate a cache key from query and plan."""
    content = json.dumps({"query": query, "plan": plan_json}, sort_keys=True)
    return hashlib.md5(content.encode()).hexdigest()


def check_prerequisites():
    """Check all prerequisites before running evaluation."""
    missing_env = check_environment()
    if missing_env:
        logger.error("Missing required environment variables:")
        for var in missing_env:
            logger.error(f"  - {var}")
        logger.error("\nTo fix this, run:")
        logger.error("  export OPENAI_API_KEY='your-api-key-here'")
        sys.exit(1)


# --- Evaluation Prompt for LLM Judge ---
JUDGE_SYSTEM_PROMPT = """You are an expert evaluator assessing the quality of research execution plans.

You will be given a research query and a generated execution plan. Evaluate the plan's logical coherence.

Consider:
1. Do dependencies make sense? (e.g., if Step 3 depends on Step 1, does Step 3 actually need Step 1's output?)
2. Is the plan complete? Does it cover all necessary steps to answer the query?
3. Is parallelism used appropriately? (Steps that don't depend on each other should be parallelizable)
4. Are the tools appropriate for each step?

Respond with ONLY a JSON object:
{
  "score": <1-5>,
  "reasoning": "<brief explanation>"
}

Scoring:
- 5: Excellent - Dependencies are perfectly logical, plan is complete and efficient
- 4: Good - Minor issues but overall sound logic
- 3: Acceptable - Some questionable dependencies or missing steps
- 2: Poor - Multiple logical errors or significant gaps
- 1: Very Poor - Dependencies make no sense or plan is incoherent"""


@dataclass
class EvalResult:
    query: str
    model_name: str
    json_valid: bool
    dag_valid: bool
    coherence_score: Optional[float]
    coherence_reasoning: Optional[str]
    num_steps: Optional[int]
    parallelism: Optional[int]
    raw_output: str


async def evaluate_coherence(
    client: AsyncOpenAI, query: str, plan_json: dict, max_retries: int = 3
) -> tuple[float, str]:
    """Use GPT-4o-mini to evaluate logical coherence of a plan.

    Results are cached to avoid redundant LLM calls for identical query-plan pairs.
    """

    # Check cache first
    cache_key = get_cache_key(query, plan_json)
    if cache_key in COHERENCE_CACHE:
        logger.debug(f"Using cached coherence score for query: {query[:30]}...")
        return COHERENCE_CACHE[cache_key]

    plan_str = json.dumps(plan_json, indent=2)
    user_prompt = f"""Research Query: {query}

Generated Plan:
{plan_str}

Evaluate the logical coherence of this plan."""

    for attempt in range(max_retries):
        try:
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=256,
            )

            result_text = response.choices[0].message.content.strip()

            if result_text.startswith("```"):
                result_text = result_text.split("```")[1]
                if result_text.startswith("json"):
                    result_text = result_text[4:]

            result = json.loads(result_text)
            score = float(result["score"])
            reasoning = result.get("reasoning", "")

            # Cache the result
            COHERENCE_CACHE[cache_key] = (score, reasoning)

            return score, reasoning

        except Exception as e:
            if attempt < max_retries - 1:
                await asyncio.sleep(1)
            else:
                logger.warning(f"Failed to evaluate coherence: {e}")
                return 0.0, f"Evaluation failed: {e}"

    return 0.0, "Max retries exceeded"


def generate_with_model(model, tokenizer, query: str, system_prompt: str) -> str:
    """Generate a plan using the given model."""
    return generate_planner_response(
        model,
        tokenizer,
        query,
        system_prompt=system_prompt,
        max_new_tokens=1024,
    )


async def evaluate_single(
    client: AsyncOpenAI, query: str, raw_output: str, model_name: str
) -> EvalResult:
    """Evaluate a single model output."""

    result = EvalResult(
        query=query,
        model_name=model_name,
        json_valid=False,
        dag_valid=False,
        coherence_score=None,
        coherence_reasoning=None,
        num_steps=None,
        parallelism=None,
        raw_output=raw_output,
    )

    try:
        plan_json = json.loads(raw_output)
        result.json_valid = True

        if DAGValidator.is_valid_dag(plan_json):
            result.dag_valid = True
            metrics = DAGValidator.get_metrics(plan_json)
            result.num_steps = metrics["num_steps"]
            result.parallelism = metrics["parallelism"]

            score, reasoning = await evaluate_coherence(client, query, plan_json)
            result.coherence_score = score
            result.coherence_reasoning = reasoning

    except json.JSONDecodeError:
        pass

    return result


def compute_aggregate_metrics(results: List[EvalResult]) -> Dict:
    """Compute aggregate metrics from evaluation results."""
    n = len(results)
    if n == 0:
        return {}

    json_valid = sum(1 for r in results if r.json_valid) / n * 100
    dag_valid = sum(1 for r in results if r.dag_valid) / n * 100

    coherence_scores = [
        r.coherence_score for r in results if r.coherence_score is not None
    ]
    avg_coherence = np.mean(coherence_scores) if coherence_scores else 0.0

    return {
        "n_samples": n,
        "json_validity_pct": round(json_valid, 1),
        "dag_validity_pct": round(dag_valid, 1),
        "avg_coherence": round(avg_coherence, 2),
    }


def create_radar_chart(
    baseline_metrics: Dict, finetuned_metrics: Dict, output_path: str
):
    """Create a radar chart comparing baseline vs fine-tuned model."""

    categories = [
        "JSON Validity\n(%)",
        "DAG Validity\n(%)",
        "Logical Coherence\n(scaled to 100)",
    ]

    baseline_values = [
        baseline_metrics.get("json_validity_pct", 0),
        baseline_metrics.get("dag_validity_pct", 0),
        baseline_metrics.get("avg_coherence", 0) * 20,
    ]

    finetuned_values = [
        finetuned_metrics.get("json_validity_pct", 0),
        finetuned_metrics.get("dag_validity_pct", 0),
        finetuned_metrics.get("avg_coherence", 0) * 20,
    ]

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    baseline_values += baseline_values[:1]
    finetuned_values += finetuned_values[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    ax.plot(
        angles,
        baseline_values,
        "o-",
        linewidth=2,
        label="Base Qwen-2.5-7B",
        color="#ff7f0e",
    )
    ax.fill(angles, baseline_values, alpha=0.25, color="#ff7f0e")

    ax.plot(
        angles,
        finetuned_values,
        "o-",
        linewidth=2,
        label="Fine-tuned Model",
        color="#1f77b4",
    )
    ax.fill(angles, finetuned_values, alpha=0.25, color="#1f77b4")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=12)
    ax.set_ylim(0, 100)

    plt.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.title("Planner Model Evaluation\nBaseline vs Fine-tuned", size=14, y=1.08)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info(f"Radar chart saved to: {output_path}")


async def run_evaluation(
    eval_queries: List[str],
    model,
    tokenizer,
    model_name: str,
    system_prompt: str,
    client: AsyncOpenAI,
) -> List[EvalResult]:
    """Run evaluation on a set of queries."""

    results = []

    for query in tqdm_asyncio(eval_queries, desc=f"Evaluating {model_name}"):
        raw_output = generate_with_model(model, tokenizer, query, system_prompt)
        result = await evaluate_single(client, query, raw_output, model_name)
        results.append(result)

    return results


def load_eval_queries(eval_path: str, num_samples: int = 50) -> List[str]:
    """Load evaluation queries from JSONL file."""
    queries = []

    if os.path.exists(eval_path):
        with open(eval_path, "r") as f:
            for line in f:
                data = json.loads(line)
                queries.append(data["instruction"])
                if len(queries) >= num_samples:
                    break
    else:
        logger.warning(f"Eval file not found: {eval_path}. Using default queries.")
        queries = [
            "Compare the AI research strategies of Google DeepMind vs OpenAI.",
            "Design an evaluation framework for autonomous vehicle safety.",
            "Analyze the impact of interest rate changes on tech startup valuations.",
            "Create a competitive analysis of cloud computing providers.",
            "Develop a risk assessment for supply chain disruptions in semiconductors.",
        ]

    return queries[:num_samples]


async def main():
    # Check prerequisites
    check_prerequisites()

    # Load coherence cache at start
    load_coherence_cache()

    parser = argparse.ArgumentParser(
        description="Evaluate planner models with LLM-as-a-Judge"
    )
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument(
        "--eval-file", type=str, default=None, help="Path to evaluation JSONL"
    )
    parser.add_argument(
        "--num-samples", type=int, default=50, help="Number of samples to evaluate"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs/eval", help="Output directory"
    )
    parser.add_argument(
        "--skip-baseline", action="store_true", help="Skip baseline evaluation"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    os.makedirs(args.output_dir, exist_ok=True)

    eval_path = args.eval_file or config["data"]["train_path"].replace(
        "train_", "eval_"
    )
    eval_queries = load_eval_queries(eval_path, args.num_samples)
    logger.info(f"Loaded {len(eval_queries)} evaluation queries")

    client = AsyncOpenAI()

    system_prompt = SYSTEM_PROMPT

    baseline_results = []
    if not args.skip_baseline:
        logger.info("Loading baseline model (Qwen-2.5-7B-Instruct)...")
        baseline_model, baseline_tokenizer = load_inference_model(
            config,
            model_name=config["model"]["base_model"],
        )

        logger.info("Evaluating baseline model...")
        baseline_results = await run_evaluation(
            eval_queries,
            baseline_model,
            baseline_tokenizer,
            "Qwen-2.5-7B-Base",
            system_prompt,
            client,
        )

        del baseline_model
        import torch

        torch.cuda.empty_cache()

    logger.info("Loading fine-tuned model...")
    finetuned_model, finetuned_tokenizer = load_inference_model(
        config,
        model_name=config["project"]["output_dir"],
    )

    logger.info("Evaluating fine-tuned model...")
    finetuned_results = await run_evaluation(
        eval_queries,
        finetuned_model,
        finetuned_tokenizer,
        "Qwen-2.5-7B-Finetuned",
        system_prompt,
        client,
    )

    baseline_metrics = (
        compute_aggregate_metrics(baseline_results)
        if baseline_results
        else {
            "n_samples": 0,
            "json_validity_pct": 0,
            "dag_validity_pct": 0,
            "avg_coherence": 0,
        }
    )
    finetuned_metrics = compute_aggregate_metrics(finetuned_results)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    if baseline_results:
        print(f"\nBaseline (Qwen-2.5-7B Zero-shot):")
        print(f"  - JSON Validity:    {baseline_metrics['json_validity_pct']}%")
        print(f"  - DAG Validity:     {baseline_metrics['dag_validity_pct']}%")
        print(f"  - Avg Coherence:    {baseline_metrics['avg_coherence']}/5.0")

    print(f"\nFine-tuned Model:")
    print(f"  - JSON Validity:    {finetuned_metrics['json_validity_pct']}%")
    print(f"  - DAG Validity:     {finetuned_metrics['dag_validity_pct']}%")
    print(f"  - Avg Coherence:    {finetuned_metrics['avg_coherence']}/5.0")

    if baseline_results:
        print(f"\nImprovement:")
        print(
            f"  - JSON Validity:    +{finetuned_metrics['json_validity_pct'] - baseline_metrics['json_validity_pct']:.1f}%"
        )
        print(
            f"  - DAG Validity:     +{finetuned_metrics['dag_validity_pct'] - baseline_metrics['dag_validity_pct']:.1f}%"
        )
        print(
            f"  - Avg Coherence:    +{finetuned_metrics['avg_coherence'] - baseline_metrics['avg_coherence']:.2f}"
        )

    results_data = {
        "baseline": {
            "metrics": baseline_metrics,
            "results": [asdict(r) for r in baseline_results],
        }
        if baseline_results
        else None,
        "finetuned": {
            "metrics": finetuned_metrics,
            "results": [asdict(r) for r in finetuned_results],
        },
    }

    results_path = os.path.join(args.output_dir, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(results_data, f, indent=2)
    logger.info(f"Full results saved to: {results_path}")

    # Save coherence cache for future runs
    save_coherence_cache()
    logger.info(f"Coherence cache saved with {len(COHERENCE_CACHE)} entries")

    if baseline_results:
        chart_path = os.path.join(args.output_dir, "radar_chart.png")
        create_radar_chart(baseline_metrics, finetuned_metrics, chart_path)


if __name__ == "__main__":
    asyncio.run(main())
