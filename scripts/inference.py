import sys
import os
import json
import argparse

sys.path.append(os.getcwd())
from src.config_parser import load_config
from src.model import load_inference_model
from src.plans import generate_planner_response, parse_plan_json, plan_to_mermaid
from src.utils import DAGValidator, setup_logging

logger = setup_logging()


def generate_plan(model, tokenizer, query: str, max_new_tokens: int = 1024) -> dict:
    """Generate a plan from a query and return parsed result with metadata."""
    assistant_response = generate_planner_response(
        model,
        tokenizer,
        query,
        max_new_tokens=max_new_tokens,
    )

    result = {
        "query": query,
        "raw_response": assistant_response,
        "json_valid": False,
        "dag_valid": False,
        "plan_json": None,
        "metrics": None,
        "mermaid": None,
        "error": None,
    }

    plan_json, error = parse_plan_json(assistant_response)
    if error is None and plan_json is not None:
        result["json_valid"] = True
        result["plan_json"] = plan_json

        if DAGValidator.is_valid_dag(plan_json):
            result["dag_valid"] = True
            result["metrics"] = DAGValidator.get_metrics(plan_json)
            result["mermaid"] = plan_to_mermaid(plan_json, include_styles=False)
    else:
        result["error"] = error

    return result


def print_result(result: dict):
    """Pretty print the generation result."""
    print("\n" + "=" * 60)
    print(f"Query: {result['query']}")
    print("=" * 60)

    print(f"\nJSON Valid: {result['json_valid']}")
    print(f"DAG Valid:  {result['dag_valid']}")

    if result["metrics"]:
        metrics = result["metrics"]
        print(f"\nMetrics:")
        print(f"  - Number of steps: {metrics['num_steps']}")
        print(f"  - Parallelism (antichains): {metrics['parallelism']}")
        print(f"  - Longest path (critical): {metrics['longest_path']}")

    if result["plan_json"]:
        print(f"\n--- Generated Plan ---")
        print(json.dumps(result["plan_json"], indent=2))

    if result["mermaid"]:
        print(f"\n--- Mermaid Code ---")
        print(result["mermaid"])

    if result.get("error"):
        print(f"\nError: {result['error']}")
        print(f"Raw response: {result['raw_response'][:500]}...")


def main():
    parser = argparse.ArgumentParser(
        description="Run inference with trained planner model"
    )
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument(
        "--query", required=True, help="Research query to generate plan for"
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Override checkpoint path"
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Save result to JSON file"
    )
    args = parser.parse_args()

    config = load_config(args.config)

    checkpoint_path = args.checkpoint or config["project"]["output_dir"]

    logger.info(f"Loading model from: {checkpoint_path}")
    model, tokenizer = load_inference_model(config, model_name=checkpoint_path)
    logger.info("Model loaded successfully")

    result = generate_plan(model, tokenizer, args.query)

    print_result(result)

    if args.output:
        output_data = {
            "query": result["query"],
            "json_valid": result["json_valid"],
            "dag_valid": result["dag_valid"],
            "metrics": result["metrics"],
            "plan_json": result["plan_json"],
            "mermaid": result["mermaid"],
        }
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        logger.info(f"Result saved to: {args.output}")


if __name__ == "__main__":
    main()
