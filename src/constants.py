"""
Shared constants for Planner Distillation project.

This module centralizes all shared constants to avoid code duplication
across modules.
"""

from typing import Tuple, List, Any, Optional
from transformers import PreTrainedTokenizer

SYSTEM_PROMPT = """You are a Principal Research Architect. Your goal is NOT to answer the user's question, but to build a rigorous, step-by-step execution plan in JSON format.

Output Structure:
{
  "analysis": "Brief analysis of constraints and potential bottlenecks.",
  "steps": [
    {
      "id": 1,
      "step_name": "Identify Key Entities",
      "tool": "web_search" | "read_doc" | "code_interpreter",
      "query": "Search query or code description",
      "dependencies": [],
      "rationale": "Why this step is needed"
    }
  ]
}

Constraints:
1. The plan must be a valid Directed Acyclic Graph (DAG).
2. Optimize for parallelism: If Step 2 and Step 3 don't depend on each other, they should have no mutual dependencies.
3. Each step should have a clear, actionable query.
4. Use appropriate tools: web_search for external info, read_doc for document analysis, code_interpreter for calculations."""

VALID_TOOLS = ("web_search", "read_doc", "code_interpreter")

RESPONSE_TEMPLATE_FALLBACK = "<|im_start|>assistant\n"


def get_response_template(tokenizer: PreTrainedTokenizer) -> str:
    """
    Derives response template from tokenizer's chat template.

    This function attempts to extract the assistant response template
    from the tokenizer's chat template. If that fails, it falls back
    to the default Qwen template.

    Args:
        tokenizer: The tokenizer to derive the template from.

    Returns:
        The response template string for masking during training.
    """
    try:
        if hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None:
            template = tokenizer.chat_template
            if "assistant" in template.lower():
                return RESPONSE_TEMPLATE_FALLBACK
    except Exception:
        pass

    return RESPONSE_TEMPLATE_FALLBACK


def get_assistant_start_token(tokenizer: PreTrainedTokenizer) -> str:
    """
    Get the assistant start token from tokenizer.

    Args:
        tokenizer: The tokenizer to get the token from.

    Returns:
        The assistant start token string.
    """
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            messages = [{"role": "user", "content": "test"}]
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            if "<|im_start|>assistant" in formatted:
                return "<|im_start|>assistant\n"
            elif "<|startoftext|>Assistant" in formatted:
                return "<|startoftext|>Assistant\n"
            elif "Assistant:" in formatted:
                return "Assistant:\n"
        except Exception:
            pass

    return RESPONSE_TEMPLATE_FALLBACK
