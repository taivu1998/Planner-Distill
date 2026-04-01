import os
import random
import json
import logging
import torch
import numpy as np
import networkx as nx
from typing import Dict, Any, Tuple, List
from src.constants import VALID_TOOLS


def seed_everything(seed: int):
    """Ensures reproducibility across the entire stack."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(log_file: str = "logs/train.log") -> logging.Logger:
    """Configures console and file logging."""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    return logging.getLogger("Planner")


class DAGValidator:
    """
    The Hiring Signal: Rigorous programmatic verification of graph topology.
    Does not rely on LLM 'vibes'—uses graph theory to prove correctness.
    """

    REQUIRED_STEP_FIELDS = ["id", "step_name", "tool", "query", "dependencies"]

    @staticmethod
    def validate_step_fields(plan_json: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validate required fields in each step of the plan.

        Args:
            plan_json: The plan dictionary to validate.

        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        errors = []

        if "steps" not in plan_json:
            return False, ["Plan is missing 'steps' field"]

        steps = plan_json["steps"]

        if not steps:
            return False, ["Plan has no steps"]

        if not isinstance(steps, list):
            return False, ["'steps' must be a list"]

        # Check step IDs are sequential from 1
        step_ids = set()
        for step in steps:
            if not isinstance(step, dict):
                errors.append("Each step must be a dictionary")
                continue
            if "id" in step:
                step_ids.add(step["id"])

        # Validate ID sequencing
        expected_ids = set(range(1, len(steps) + 1))
        if step_ids != expected_ids:
            missing_ids = expected_ids - step_ids
            extra_ids = step_ids - expected_ids
            if missing_ids:
                errors.append(f"Missing step IDs: {sorted(missing_ids)}")
            if extra_ids:
                errors.append(f"Extra step IDs: {sorted(extra_ids)}")

        # Validate each step's fields
        for i, step in enumerate(steps):
            if not isinstance(step, dict):
                errors.append(f"Step {i + 1}: not a dictionary")
                continue

            step_id = step.get("id", i + 1)

            # Check required fields
            for field in DAGValidator.REQUIRED_STEP_FIELDS:
                if field not in step:
                    errors.append(f"Step {step_id}: missing required field '{field}'")

            # Validate tool value
            tool = step.get("tool")
            if tool is not None and tool not in VALID_TOOLS:
                errors.append(
                    f"Step {step_id}: invalid tool '{tool}'. "
                    f"Must be one of: {VALID_TOOLS}"
                )

            # Validate dependencies
            deps = step.get("dependencies", [])
            if not isinstance(deps, list):
                errors.append(f"Step {step_id}: 'dependencies' must be a list")
            else:
                for dep in deps:
                    if dep not in step_ids:
                        errors.append(
                            f"Step {step_id}: dependency {dep} references non-existent step"
                        )

        return len(errors) == 0, errors

    @staticmethod
    def is_valid_dag(plan_json: Dict[str, Any]) -> bool:
        """
        Parses a plan dictionary and checks if it forms a valid Directed Acyclic Graph.
        Performs both field validation and graph topology validation.
        """
        try:
            # First validate step fields
            is_valid, errors = DAGValidator.validate_step_fields(plan_json)
            if not is_valid:
                return False

            steps = plan_json.get("steps", [])
            if not steps:
                return False

            G = nx.DiGraph()

            # 1. Add Nodes
            valid_ids = {s["id"] for s in steps}
            for step in steps:
                G.add_node(step["id"])

            # 2. Add Edges & Validate References
            for step in steps:
                for dep in step.get("dependencies", []):
                    if dep not in valid_ids:
                        return False
                    G.add_edge(dep, step["id"])

            # 3. Check for Cycles
            if not nx.is_directed_acyclic_graph(G):
                return False

            return True
        except Exception:
            return False

    @staticmethod
    def get_metrics(plan_json: Dict[str, Any]) -> Dict[str, float]:
        """Calculates graph complexity metrics."""
        try:
            steps = plan_json.get("steps", [])
            if not steps:
                return {"num_steps": 0, "parallelism": 0, "longest_path": 0}

            G = nx.DiGraph()
            for step in steps:
                G.add_node(step["id"])
                for dep in step.get("dependencies", []):
                    G.add_edge(dep, step["id"])

            # Calculate parallelism using topological generations (layers)
            # This gives us the maximum number of steps that can run in parallel
            try:
                layers = list(nx.topological_generations(G))
                max_layer_size = max(len(layer) for layer in layers) if layers else 1
            except Exception:
                # Fallback if topological_generations fails
                max_layer_size = 1

            # Calculate longest path (critical path length)
            try:
                longest_path = nx.dag_longest_path_length(G) + 1
            except Exception:
                longest_path = len(steps)

            return {
                "num_steps": len(steps),
                "parallelism": max_layer_size,
                "longest_path": longest_path,
            }
        except Exception:
            return {"num_steps": 0, "parallelism": 0, "longest_path": 0}
