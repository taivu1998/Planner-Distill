import json
from typing import Any, Dict, List, Optional

from src.constants import (
    RESPONSE_TEMPLATE_FALLBACK,
    SYSTEM_PROMPT,
    get_assistant_start_token,
)

KNOWN_ASSISTANT_PREFIXES = (
    RESPONSE_TEMPLATE_FALLBACK,
    "<|startoftext|>Assistant\n",
    "Assistant:\n",
)
KNOWN_END_MARKERS = ("<|im_end|>", "</s>", "<|endoftext|>")


def build_planner_messages(
    query: str, system_prompt: str = SYSTEM_PROMPT
) -> List[Dict[str, str]]:
    """Build the standard planner chat payload."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped

    parts = stripped.split("```")
    if len(parts) < 3:
        return stripped

    fenced_body = parts[1].strip()
    if fenced_body.lower().startswith("json"):
        fenced_body = fenced_body[4:].strip()

    return fenced_body.strip()


def _clean_response_text(text: str) -> str:
    cleaned = text
    for marker in KNOWN_END_MARKERS:
        cleaned = cleaned.replace(marker, "")
    return _strip_code_fences(cleaned).strip()


def extract_assistant_response(response_text: str, tokenizer: Optional[Any] = None) -> str:
    """Extract assistant content from a raw decoded generation."""
    candidate_prefixes: List[str] = []

    if tokenizer is not None:
        candidate_prefixes.append(get_assistant_start_token(tokenizer))

    for prefix in KNOWN_ASSISTANT_PREFIXES:
        if prefix not in candidate_prefixes:
            candidate_prefixes.append(prefix)

    for prefix in candidate_prefixes:
        if prefix and prefix in response_text:
            return _clean_response_text(response_text.split(prefix)[-1])

    return _clean_response_text(response_text)


def generate_assistant_response(
    model,
    tokenizer,
    messages: List[Dict[str, str]],
    max_new_tokens: int = 1024,
    temperature: float = 0.1,
    do_sample: bool = True,
) -> str:
    """Generate and extract the assistant response for a chat payload."""
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=do_sample,
        pad_token_id=tokenizer.eos_token_id,
    )

    response_text = tokenizer.batch_decode(outputs)[0]
    return extract_assistant_response(response_text, tokenizer)


def generate_planner_response(
    model,
    tokenizer,
    query: str,
    system_prompt: str = SYSTEM_PROMPT,
    max_new_tokens: int = 1024,
    temperature: float = 0.1,
    do_sample: bool = True,
) -> str:
    """Generate the planner assistant payload for a query."""
    messages = build_planner_messages(query, system_prompt=system_prompt)
    return generate_assistant_response(
        model,
        tokenizer,
        messages,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=do_sample,
    )


def parse_plan_json(raw_response: str) -> tuple[Optional[dict], Optional[str]]:
    """Parse plan JSON from a cleaned assistant response."""
    try:
        return json.loads(raw_response), None
    except json.JSONDecodeError as exc:
        return None, f"JSON parse error: {exc}"


def _escape_mermaid_label(label: str) -> str:
    return (
        label.replace('"', "'")
        .replace("\n", " ")
        .replace("[", "(")
        .replace("]", ")")
    )


def plan_to_mermaid(plan_json: dict, include_styles: bool = True) -> str:
    """Convert plan JSON to Mermaid flowchart syntax."""
    mermaid = "graph TD\n"
    tool_styles = {
        "web_search": "fill:#e1f5fe,stroke:#0288d1",
        "read_doc": "fill:#fff3e0,stroke:#f57c00",
        "code_interpreter": "fill:#f3e5f5,stroke:#7b1fa2",
    }

    for step in plan_json.get("steps", []):
        step_id = step["id"]
        step_name = _escape_mermaid_label(step["step_name"])
        if len(step_name) > 30:
            step_name = step_name[:27] + "..."

        mermaid += f'    {step_id}["{step_id}. {step_name}"]\n'

        for dep in step.get("dependencies", []):
            mermaid += f"    {dep} --> {step_id}\n"

    if include_styles:
        for step in plan_json.get("steps", []):
            tool = step.get("tool", "unknown")
            if tool in tool_styles:
                mermaid += f"    style {step['id']} {tool_styles[tool]}\n"

    return mermaid
