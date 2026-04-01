"""
Streamlit Demo: Research Planner with DAG Visualization

Features:
- Left Column: Chat interface for research queries
- Right Column: Live Mermaid.js flowchart of the execution plan
- Plan metrics: steps, parallelism, critical path
- JSON export functionality
"""

import sys
import os
import json

sys.path.append(os.getcwd())

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Research Planner",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.config_parser import load_config
from src.model import load_inference_model
from src.plans import generate_planner_response, parse_plan_json, plan_to_mermaid
from src.utils import DAGValidator


def render_mermaid(mermaid_code: str, height: int = 400):
    """Render Mermaid diagram using HTML component."""
    html_content = f"""
    <html>
    <head>
        <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
        <script>
            mermaid.initialize({{
                startOnLoad: true,
                theme: 'default',
                flowchart: {{
                    useMaxWidth: true,
                    htmlLabels: true,
                    curve: 'basis'
                }}
            }});
        </script>
        <style>
            body {{
                background-color: #f0f2f6;
                display: flex;
                justify-content: center;
                align-items: center;
                min-height: 100%;
                margin: 0;
                padding: 20px;
            }}
            .mermaid {{
                background-color: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
        </style>
    </head>
    <body>
        <div class="mermaid">
            {mermaid_code}
        </div>
    </body>
    </html>
    """
    components.html(html_content, height=height, scrolling=True)

@st.cache_resource
def load_model(config_path: str):
    """Load the fine-tuned model (cached)."""
    config = load_config(config_path)
    model, tokenizer = load_inference_model(
        config,
        model_name=config["project"]["output_dir"],
    )

    return model, tokenizer, config


def generate_plan(model, tokenizer, query: str) -> dict:
    """Generate a plan from a research query."""
    assistant_response = generate_planner_response(model, tokenizer, query)

    result = {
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
            result["mermaid"] = plan_to_mermaid(plan_json)
        else:
            result["error"] = (
                "Generated plan is not a valid DAG (contains cycles or invalid references)"
            )
    else:
        result["error"] = error

    return result


def main():
    st.title("Research Planner")
    st.markdown("*Distilled Planning Architecture - Qwen-2.5-7B Fine-tuned*")

    with st.sidebar:
        st.header("Configuration")

        config_path = st.text_input(
            "Config Path",
            value="configs/config.yaml",
            help="Path to the YAML configuration file",
        )

        st.markdown("---")
        st.header("About")
        st.markdown("""
        This demo showcases a fine-tuned Qwen-2.5-7B model that generates
        **Directed Acyclic Graph (DAG)** execution plans for complex research queries.

        **Features:**
        - Structured JSON output
        - DAG validation with NetworkX
        - Parallelism optimization
        - Visual flowchart rendering
        """)

        st.markdown("---")
        st.markdown("**Tool Legend:**")
        st.markdown("- 🔵 **web_search**: External information retrieval")
        st.markdown("- 🟠 **read_doc**: Document analysis")
        st.markdown("- 🟣 **code_interpreter**: Calculations/analysis")

    try:
        with st.spinner("Loading model..."):
            model, tokenizer, config = load_model(config_path)
        model_loaded = True
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.info("Make sure you have trained the model first using `make train`")
        model_loaded = False

    col1, col2 = st.columns([1, 1])

    with col1:
        st.header("Research Query")

        example_queries = [
            "Compare the battery supply chain risks of Tesla vs. BYD using 2024 reports.",
            "Design a clinical trial protocol for a new mRNA vaccine targeting rare diseases.",
            "Analyze the impact of AI regulations on European tech startups.",
            "Create a competitive analysis of cloud computing providers in 2024.",
            "Evaluate the market potential for solid-state batteries in electric vehicles.",
        ]

        selected_example = st.selectbox(
            "Example Queries", ["Custom query..."] + example_queries, index=0
        )

        if selected_example == "Custom query...":
            query = st.text_area(
                "Enter your research query:",
                height=100,
                placeholder="e.g., Analyze the competitive landscape of LLM providers...",
            )
        else:
            query = st.text_area(
                "Enter your research query:", value=selected_example, height=100
            )

        generate_button = st.button(
            "Generate Plan",
            type="primary",
            disabled=not model_loaded or not query,
            use_container_width=True,
        )

    with col2:
        st.header("Execution Plan Visualization")
        viz_placeholder = st.empty()

    if "result" not in st.session_state:
        st.session_state.result = None

    if generate_button and query and model_loaded:
        with st.spinner("Generating execution plan..."):
            result = generate_plan(model, tokenizer, query)
            st.session_state.result = result

    result = st.session_state.result

    if result:
        with col2:
            if result["mermaid"]:
                render_mermaid(result["mermaid"], height=450)
            elif result["error"]:
                st.error(result["error"])
            else:
                st.warning("Could not generate visualization")

        with col1:
            st.markdown("---")

            status_col1, status_col2 = st.columns(2)
            with status_col1:
                if result["json_valid"]:
                    st.success("JSON Valid")
                else:
                    st.error("JSON Invalid")

            with status_col2:
                if result["dag_valid"]:
                    st.success("DAG Valid")
                else:
                    st.error("DAG Invalid")

            if result["metrics"]:
                st.subheader("Plan Metrics")
                metric_col1, metric_col2, metric_col3 = st.columns(3)

                with metric_col1:
                    st.metric("Total Steps", result["metrics"]["num_steps"])

                with metric_col2:
                    st.metric("Parallelism", result["metrics"]["parallelism"])

                with metric_col3:
                    st.metric("Critical Path", result["metrics"]["longest_path"])

            if result["plan_json"]:
                with st.expander("View Analysis", expanded=False):
                    st.markdown(result["plan_json"].get("analysis", "N/A"))

                with st.expander("View Steps Detail", expanded=False):
                    for step in result["plan_json"].get("steps", []):
                        st.markdown(f"**Step {step['id']}: {step['step_name']}**")
                        st.markdown(f"- Tool: `{step.get('tool', 'N/A')}`")
                        st.markdown(f"- Query: {step.get('query', 'N/A')}")
                        st.markdown(f"- Dependencies: {step.get('dependencies', [])}")
                        st.markdown(f"- Rationale: {step.get('rationale', 'N/A')}")
                        st.markdown("---")

                with st.expander("View Raw JSON", expanded=False):
                    st.code(json.dumps(result["plan_json"], indent=2), language="json")

                with st.expander("View Mermaid Code", expanded=False):
                    st.code(result["mermaid"], language="text")

                st.download_button(
                    "Download Plan (JSON)",
                    data=json.dumps(result["plan_json"], indent=2),
                    file_name="research_plan.json",
                    mime="application/json",
                    use_container_width=True,
                )

            elif result["error"]:
                with st.expander("View Raw Response", expanded=True):
                    st.code(result["raw_response"], language="text")


if __name__ == "__main__":
    main()
