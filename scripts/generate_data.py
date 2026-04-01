import os
import sys
import json
import asyncio
import random
from typing import List, Optional
from pydantic import BaseModel
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

sys.path.append(os.getcwd())
from src.utils import setup_logging, DAGValidator
from src.config_parser import parse_args, load_config, merge_config, check_environment
from src.constants import SYSTEM_PROMPT

logger = setup_logging()


def check_prerequisites():
    """Check all prerequisites before running data generation."""
    missing_env = check_environment()
    if missing_env:
        logger.error("Missing required environment variables:")
        for var in missing_env:
            logger.error(f"  - {var}")
        logger.error("\nTo fix this, run:")
        logger.error("  export OPENAI_API_KEY='your-api-key-here'")
        logger.error("\nOr copy .env.example to .env and fill in your values.")
        sys.exit(1)


# --- Pydantic Schema for Structured Output ---
class PlanStep(BaseModel):
    id: int
    step_name: str
    tool: str  # "web_search" | "read_doc" | "code_interpreter"
    query: str
    dependencies: List[int]
    rationale: str


class ResearchPlan(BaseModel):
    analysis: str
    steps: List[PlanStep]


def load_gaia_questions(num_samples: int = 300) -> List[str]:
    """Load questions from GAIA dataset (HuggingFace)."""
    try:
        from datasets import load_dataset

        logger.info("Loading GAIA dataset from HuggingFace...")

        dataset = load_dataset(
            "gaia-benchmark/GAIA", "2023_all", trust_remote_code=True
        )

        questions = []
        for split in ["validation", "test"]:
            if split in dataset:
                for item in dataset[split]:
                    level = item.get("Level", item.get("level", 1))
                    if level >= 2:
                        questions.append(item["Question"])

        if len(questions) > num_samples:
            questions = random.sample(questions, num_samples)

        logger.info(f"Loaded {len(questions)} GAIA questions (Level 2+)")
        return questions
    except Exception as e:
        logger.warning(f"Could not load GAIA dataset: {e}. Using fallback queries.")
        return []


# --- Synthetic Query Templates ---
SYNTHETIC_TEMPLATES = [
    "Compare the {metric} of {company1} vs. {company2} using {year} {report_type} reports.",
    "Analyze the {aspect} strategy of {company} and identify key risks for {year}.",
    "Design a {type} protocol for {subject} targeting {target}.",
    "Evaluate the market potential for {product} in {region} by {year}.",
    "Create a competitive analysis of {company1}, {company2}, and {company3} in the {industry} sector.",
    "Develop a risk assessment framework for {topic} considering {factors}.",
    "Research the regulatory landscape for {technology} in {region} as of {year}.",
    "Build a financial model to evaluate {scenario} for {company}.",
    "Investigate the impact of {event} on {industry} supply chains.",
    "Synthesize research findings on {topic} from the past {timeframe}.",
]

TEMPLATE_FILLERS = {
    "metric": [
        "battery supply chain risks",
        "market share growth",
        "R&D spending efficiency",
        "carbon footprint",
        "revenue diversification",
    ],
    "company1": ["Tesla", "Apple", "Microsoft", "Amazon", "Google", "NVIDIA", "Meta"],
    "company2": ["BYD", "Samsung", "OpenAI", "Anthropic", "SpaceX", "Intel", "AMD"],
    "company3": ["Huawei", "IBM", "Oracle", "Salesforce", "Adobe"],
    "year": ["2024", "2023", "2024 Q3", "2024 Q2"],
    "report_type": ["quarterly", "annual", "ESG", "investor"],
    "aspect": [
        "AI integration",
        "sustainability",
        "talent acquisition",
        "M&A",
        "cloud computing",
    ],
    "company": ["OpenAI", "Anthropic", "DeepMind", "Tesla", "SpaceX", "Stripe"],
    "type": ["clinical trial", "A/B testing", "user research", "safety evaluation"],
    "subject": [
        "a new mRNA vaccine",
        "an LLM-based diagnostic tool",
        "autonomous vehicle software",
        "a novel drug delivery system",
    ],
    "target": [
        "rare diseases",
        "mental health conditions",
        "pediatric patients",
        "elderly populations",
    ],
    "product": [
        "humanoid robots",
        "solid-state batteries",
        "quantum computers",
        "brain-computer interfaces",
    ],
    "region": ["North America", "Southeast Asia", "European Union", "LATAM"],
    "industry": [
        "semiconductor",
        "pharmaceutical",
        "renewable energy",
        "fintech",
        "autonomous vehicles",
    ],
    "topic": [
        "AI safety",
        "climate adaptation",
        "gene therapy",
        "fusion energy",
        "space commercialization",
    ],
    "factors": [
        "regulatory changes",
        "technological disruptions",
        "geopolitical tensions",
        "market volatility",
    ],
    "technology": [
        "generative AI",
        "CRISPR",
        "autonomous drones",
        "digital currencies",
    ],
    "scenario": [
        "a potential acquisition",
        "market expansion",
        "product pivot",
        "IPO readiness",
    ],
    "event": [
        "chip shortages",
        "interest rate hikes",
        "new EU regulations",
        "a major cyberattack",
    ],
    "timeframe": ["5 years", "3 years", "12 months"],
}


def generate_synthetic_queries(num_samples: int = 500) -> List[str]:
    """Generate synthetic research queries using templates."""
    queries = []

    for _ in range(num_samples):
        template = random.choice(SYNTHETIC_TEMPLATES)

        filled = template
        for key, values in TEMPLATE_FILLERS.items():
            placeholder = "{" + key + "}"
            if placeholder in filled:
                filled = filled.replace(placeholder, random.choice(values), 1)

        queries.append(filled)

    unique_queries = list(set(queries))
    logger.info(f"Generated {len(unique_queries)} unique synthetic queries")
    return unique_queries


async def generate_entry_with_retry(
    client: AsyncOpenAI, instruction: str, max_retries: int = 3, base_delay: float = 1.0
) -> Optional[dict]:
    """Generates a plan using GPT-4o with exponential backoff retry."""

    for attempt in range(max_retries):
        try:
            completion = await client.beta.chat.completions.parse(
                model="gpt-4o-2024-08-06",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": instruction},
                ],
                response_format=ResearchPlan,
            )
            plan_obj = completion.choices[0].message.parsed.model_dump()

            # First check DAG structure
            if not DAGValidator.is_valid_dag(plan_obj):
                # Get detailed validation errors for debugging
                is_valid, errors = DAGValidator.validate_step_fields(plan_obj)
                if not is_valid:
                    logger.debug(
                        f"Invalid plan fields for: {instruction[:50]}... Errors: {errors[:3]}"
                    )
                else:
                    logger.debug(f"Invalid DAG structure for: {instruction[:50]}...")
                return None

            return {"instruction": instruction, "plan_json": json.dumps(plan_obj)}

        except Exception as e:
            delay = base_delay * (2**attempt) + random.uniform(0, 1)
            if attempt < max_retries - 1:
                logger.warning(
                    f"Attempt {attempt + 1} failed: {e}. Retrying in {delay:.1f}s..."
                )
                await asyncio.sleep(delay)
            else:
                logger.error(
                    f"All retries failed for: {instruction[:50]}... Error: {e}"
                )
                return None

    return None


async def process_batch(
    client: AsyncOpenAI,
    queries: List[str],
    batch_size: int = 10,
    desc: str = "Generating",
) -> List[dict]:
    """Process queries in batches with progress tracking."""
    results = []

    semaphore = asyncio.Semaphore(batch_size)

    async def limited_generate(query):
        async with semaphore:
            return await generate_entry_with_retry(client, query)

    tasks = [limited_generate(q) for q in queries]

    for coro in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc=desc):
        result = await coro
        if result is not None:
            results.append(result)

    return results


async def main():
    # Check prerequisites before starting
    check_prerequisites()

    args = parse_args()
    config = merge_config(load_config(args.config), args, validate_result=True)

    num_samples = config["data"].get("num_samples", 500)
    num_gaia = int(num_samples * 0.4)
    num_synthetic = num_samples - num_gaia

    all_queries = []

    gaia_questions = load_gaia_questions(num_samples=num_gaia)
    all_queries.extend(gaia_questions)

    if len(gaia_questions) < num_gaia:
        num_synthetic += num_gaia - len(gaia_questions)

    synthetic_queries = generate_synthetic_queries(num_samples=num_synthetic)
    all_queries.extend(synthetic_queries)

    random.shuffle(all_queries)

    logger.info(f"Total queries to process: {len(all_queries)}")
    logger.info(f"  - GAIA questions: {len(gaia_questions)}")
    logger.info(f"  - Synthetic queries: {len(synthetic_queries)}")

    client = AsyncOpenAI()

    logger.info("Generating plans with GPT-4o...")
    valid_data = await process_batch(
        client, all_queries, batch_size=10, desc="Generating plans"
    )

    os.makedirs(os.path.dirname(config["data"]["train_path"]), exist_ok=True)

    train_size = int(len(valid_data) * 0.9)
    train_data = valid_data[:train_size]
    eval_data = valid_data[train_size:]

    with open(config["data"]["train_path"], "w") as f:
        for entry in train_data:
            f.write(json.dumps(entry) + "\n")

    eval_path = config["data"]["train_path"].replace("train_", "eval_")
    with open(eval_path, "w") as f:
        for entry in eval_data:
            f.write(json.dumps(entry) + "\n")

    logger.info(f"Results:")
    logger.info(
        f"  - Total generated: {len(valid_data)} valid samples ({len(valid_data) / len(all_queries) * 100:.1f}% success rate)"
    )
    logger.info(
        f"  - Training set: {len(train_data)} samples -> {config['data']['train_path']}"
    )
    logger.info(f"  - Evaluation set: {len(eval_data)} samples -> {eval_path}")


if __name__ == "__main__":
    asyncio.run(main())
