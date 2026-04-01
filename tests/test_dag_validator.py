import sys
import os
import pytest

sys.path.append(os.getcwd())

from src.utils import DAGValidator


class TestDAGValidatorFieldValidation:
    """Tests for field validation in DAGValidator."""

    def test_valid_plan_passes_validation(self):
        """A valid plan with all required fields should pass."""
        plan = {
            "analysis": "Test analysis",
            "steps": [
                {
                    "id": 1,
                    "step_name": "Step 1",
                    "tool": "web_search",
                    "query": "test query",
                    "dependencies": [],
                    "rationale": "Test",
                }
            ],
        }
        is_valid, errors = DAGValidator.validate_step_fields(plan)
        assert is_valid is True
        assert len(errors) == 0

    def test_missing_steps_field(self):
        """Plan without steps field should fail."""
        plan = {"analysis": "Test"}
        is_valid, errors = DAGValidator.validate_step_fields(plan)
        assert is_valid is False
        assert "steps" in str(errors).lower()

    def test_empty_steps(self):
        """Plan with empty steps should fail."""
        plan = {"analysis": "Test", "steps": []}
        is_valid, errors = DAGValidator.validate_step_fields(plan)
        assert is_valid is False

    def test_missing_required_field(self):
        """Plan with missing required field should fail."""
        plan = {
            "analysis": "Test",
            "steps": [
                {
                    "id": 1,
                    "step_name": "Step 1",
                    # Missing: tool, query, dependencies, rationale
                }
            ],
        }
        is_valid, errors = DAGValidator.validate_step_fields(plan)
        assert is_valid is False
        assert len(errors) > 0

    def test_invalid_tool_value(self):
        """Plan with invalid tool should fail."""
        plan = {
            "analysis": "Test",
            "steps": [
                {
                    "id": 1,
                    "step_name": "Step 1",
                    "tool": "invalid_tool",
                    "query": "test",
                    "dependencies": [],
                    "rationale": "test",
                }
            ],
        }
        is_valid, errors = DAGValidator.validate_step_fields(plan)
        assert is_valid is False
        assert any("invalid tool" in e.lower() for e in errors)

    def test_valid_tools_are_accepted(self):
        """All valid tool types should be accepted."""
        valid_tools = ["web_search", "read_doc", "code_interpreter"]
        for tool in valid_tools:
            plan = {
                "analysis": "Test",
                "steps": [
                    {
                        "id": 1,
                        "step_name": "Step 1",
                        "tool": tool,
                        "query": "test",
                        "dependencies": [],
                        "rationale": "test",
                    }
                ],
            }
            is_valid, errors = DAGValidator.validate_step_fields(plan)
            assert is_valid is True, f"Tool {tool} should be valid"

    def test_invalid_step_id_sequence(self):
        """Plan with non-sequential IDs should fail."""
        plan = {
            "analysis": "Test",
            "steps": [
                {
                    "id": 1,
                    "step_name": "S1",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [],
                    "rationale": "r",
                },
                {
                    "id": 3,
                    "step_name": "S3",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [],
                    "rationale": "r",
                },
            ],
        }
        is_valid, errors = DAGValidator.validate_step_fields(plan)
        assert is_valid is False
        assert any("missing" in e.lower() for e in errors)

    def test_invalid_dependency_reference(self):
        """Plan with dependency to non-existent step should fail."""
        plan = {
            "analysis": "Test",
            "steps": [
                {
                    "id": 1,
                    "step_name": "Step 1",
                    "tool": "web_search",
                    "query": "test",
                    "dependencies": [2],  # Step 2 doesn't exist
                    "rationale": "test",
                }
            ],
        }
        is_valid, errors = DAGValidator.validate_step_fields(plan)
        assert is_valid is False


class TestDAGValidatorIsValidDAG:
    """Tests for DAG structure validation."""

    def test_valid_linear_dag(self):
        """A linear DAG (1->2->3) should be valid."""
        plan = {
            "analysis": "Test",
            "steps": [
                {
                    "id": 1,
                    "step_name": "S1",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [],
                    "rationale": "r",
                },
                {
                    "id": 2,
                    "step_name": "S2",
                    "tool": "read_doc",
                    "query": "q",
                    "dependencies": [1],
                    "rationale": "r",
                },
                {
                    "id": 3,
                    "step_name": "S3",
                    "tool": "code_interpreter",
                    "query": "q",
                    "dependencies": [2],
                    "rationale": "r",
                },
            ],
        }
        assert DAGValidator.is_valid_dag(plan) is True

    def test_valid_parallel_dag(self):
        """A DAG with parallel branches should be valid."""
        plan = {
            "analysis": "Test",
            "steps": [
                {
                    "id": 1,
                    "step_name": "S1",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [],
                    "rationale": "r",
                },
                {
                    "id": 2,
                    "step_name": "S2",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [],
                    "rationale": "r",
                },
                {
                    "id": 3,
                    "step_name": "S3",
                    "tool": "code_interpreter",
                    "query": "q",
                    "dependencies": [1, 2],
                    "rationale": "r",
                },
            ],
        }
        assert DAGValidator.is_valid_dag(plan) is True

    def test_cycle_detection(self):
        """A plan with a cycle should be invalid."""
        plan = {
            "analysis": "Test",
            "steps": [
                {
                    "id": 1,
                    "step_name": "S1",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [3],
                    "rationale": "r",
                },
                {
                    "id": 2,
                    "step_name": "S2",
                    "tool": "read_doc",
                    "query": "q",
                    "dependencies": [1],
                    "rationale": "r",
                },
                {
                    "id": 3,
                    "step_name": "S3",
                    "tool": "code_interpreter",
                    "query": "q",
                    "dependencies": [2],
                    "rationale": "r",
                },
            ],
        }
        assert DAGValidator.is_valid_dag(plan) is False

    def test_self_dependency(self):
        """A step depending on itself should be invalid."""
        plan = {
            "analysis": "Test",
            "steps": [
                {
                    "id": 1,
                    "step_name": "S1",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [1],
                    "rationale": "r",
                },
            ],
        }
        assert DAGValidator.is_valid_dag(plan) is False


class TestDAGValidatorMetrics:
    """Tests for DAG metrics calculation."""

    def test_num_steps(self):
        """Should correctly count number of steps."""
        plan = {
            "analysis": "Test",
            "steps": [
                {
                    "id": 1,
                    "step_name": "S1",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [],
                    "rationale": "r",
                },
                {
                    "id": 2,
                    "step_name": "S2",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [],
                    "rationale": "r",
                },
                {
                    "id": 3,
                    "step_name": "S3",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [],
                    "rationale": "r",
                },
            ],
        }
        metrics = DAGValidator.get_metrics(plan)
        assert metrics["num_steps"] == 3

    def test_parallelism_linear(self):
        """Linear DAG should have parallelism of 1."""
        plan = {
            "analysis": "Test",
            "steps": [
                {
                    "id": 1,
                    "step_name": "S1",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [],
                    "rationale": "r",
                },
                {
                    "id": 2,
                    "step_name": "S2",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [1],
                    "rationale": "r",
                },
                {
                    "id": 3,
                    "step_name": "S3",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [2],
                    "rationale": "r",
                },
            ],
        }
        metrics = DAGValidator.get_metrics(plan)
        assert metrics["parallelism"] == 1

    def test_parallelism_parallel_branches(self):
        """Parallel DAG should have correct parallelism."""
        plan = {
            "analysis": "Test",
            "steps": [
                {
                    "id": 1,
                    "step_name": "S1",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [],
                    "rationale": "r",
                },
                {
                    "id": 2,
                    "step_name": "S2",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [],
                    "rationale": "r",
                },
                {
                    "id": 3,
                    "step_name": "S3",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [1, 2],
                    "rationale": "r",
                },
            ],
        }
        metrics = DAGValidator.get_metrics(plan)
        # First layer has 2 nodes (1, 2)
        assert metrics["parallelism"] == 2

    def test_longest_path(self):
        """Should correctly calculate longest path (critical path)."""
        plan = {
            "analysis": "Test",
            "steps": [
                {
                    "id": 1,
                    "step_name": "S1",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [],
                    "rationale": "r",
                },
                {
                    "id": 2,
                    "step_name": "S2",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [1],
                    "rationale": "r",
                },
                {
                    "id": 3,
                    "step_name": "S3",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [2],
                    "rationale": "r",
                },
            ],
        }
        metrics = DAGValidator.get_metrics(plan)
        # Path: 1 -> 2 -> 3 = 3 steps
        assert metrics["longest_path"] == 3

    def test_empty_plan_metrics(self):
        """Empty plan should return zeros."""
        plan = {"analysis": "Test", "steps": []}
        metrics = DAGValidator.get_metrics(plan)
        assert metrics["num_steps"] == 0
        assert metrics["parallelism"] == 0
        assert metrics["longest_path"] == 0


class TestDAGValidatorEdgeCases:
    """Edge case tests."""

    def test_none_input(self):
        """None input should return False."""
        assert DAGValidator.is_valid_dag(None) is False

    def test_empty_dict(self):
        """Empty dict should return False."""
        assert DAGValidator.is_valid_dag({}) is False

    def test_nonexistent_key_in_dependencies(self):
        """Dependency on non-existent key should fail validation."""
        plan = {
            "analysis": "Test",
            "steps": [
                {
                    "id": 1,
                    "step_name": "S1",
                    "tool": "web_search",
                    "query": "q",
                    "dependencies": [99],
                    "rationale": "r",
                },
            ],
        }
        assert DAGValidator.is_valid_dag(plan) is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
