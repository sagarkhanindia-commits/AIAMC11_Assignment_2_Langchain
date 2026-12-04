"""Startup Idea Validator Agent — a LangChain agent that stress-tests a startup
idea, analyzes competitors & unit economics, and lays out a low-cost 2-week plan
with ready-to-use outreach assets before building anything.

Setup: pip install -r requirements.txt, copy .env.example to .env, add your key.
Run:   python startup_idea_validator_agent.py
"""

import logging
import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# ----------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("startup_validator")

load_dotenv()
if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY").startswith("sk-your"):
    logger.error("OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
    sys.exit(1)

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.7)

# ----------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------

COMPETITOR_PROMPT = PromptTemplate(
    input_variables=["idea", "target_customer"],
    template="""You are a market research analyst. Identify the competitive landscape for this startup.

Startup Idea: {idea}
Target Customer: {target_customer}

Return ONLY a concise breakdown in this exact format:
COMPETITIVE LANDSCAPE:
- Direct Competitors: <2-3 existing tools/companies solving this exact problem>
- Indirect Alternatives: <what customers currently do instead, e.g., Excel, manual hiring, agencies>
- Key Wedge / Differentiation Opportunity: <1-2 sentences on how a new entrant can win>""",
)

ECONOMICS_PROMPT = PromptTemplate(
    input_variables=["idea", "target_customer", "monetization"],
    template="""You are a SaaS and startup financial strategist. Provide a quick, realistic sanity check on market size and unit economics.

Startup Idea: {idea}
Target Customer: {target_customer}
Proposed Monetization: {monetization}

Return ONLY a concise breakdown in this exact format:
MARKET & UNIT ECONOMICS SANITY CHECK:
- Realistic Beachhead Market (SOM): <estimated initial addressable customers & revenue potential>
- Pricing & Willingness-to-Pay: <critique of proposed monetization + suggested price point>
- Primary Cost Driver / Margin Risk: <biggest operational or customer acquisition cost risk>""",
)

STRESS_TEST_PROMPT = PromptTemplate(
    input_variables=["idea", "target_customer", "monetization", "market_context"],
    template="""You are a candid, experienced early-stage startup investor and mentor.
Stress-test the following startup concept objectively using the provided market context.

Startup Idea: {idea}
Target Customer: {target_customer}
Monetization Model: {monetization}

Market Context:
{market_context}

Evaluate:
- Problem severity (hair-on-fire problem vs. nice-to-have)
- Target market clarity and accessibility
- Existing alternatives and switching friction
- The riskiest assumptions this business depends on to survive

Return ONLY the idea scorecard in this exact format:
IDEA SCORECARD:
- Problem Severity: <1-10>/10 — <1-2 sentence explanation>
- Market & Alternatives: <1-2 sentence assessment of competition and switching costs>
- Strengths:
  1. <strength 1>
  2. <strength 2>
- Weaknesses:
  1. <weakness 1>
  2. <weakness 2>
- Top 3 Riskiest Assumptions:
  1. <assumption 1>
  2. <assumption 2>
  3. <assumption 3>""",
)

VALIDATION_PLAN_PROMPT = PromptTemplate(
    input_variables=["scorecard"],
    template="""You are a lean startup mentor who helps founders validate ideas cheaply before writing code or spending money.

Based on the following Idea Scorecard, design a practical, low-cost 2-week validation plan.

Idea Scorecard:
{scorecard}

Rules:
- Create one cheap, fast experiment for each of the Top 3 Riskiest Assumptions (no building full software; use landing pages, manual concierge work, cold outreach, etc.).
- Write 5 non-leading customer discovery interview questions (Mom Test style: focus on past behavior and real pain, never pitch the solution).
- Define clear quantitative pass/fail signals so the founder knows whether to proceed, pivot, or drop the idea after 14 days.

Return ONLY the validation plan in this exact format:
2-WEEK VALIDATION PLAN:
- Experiments (1 per Riskiest Assumption):
  1. Assumption 1 Test: <experiment steps + cost/time>
  2. Assumption 2 Test: <experiment steps + cost/time>
  3. Assumption 3 Test: <experiment steps + cost/time>
- 5 Customer Interview Questions:
  1. <question 1>
  2. <question 2>
  3. <question 3>
  4. <question 4>
  5. <question 5>
- Clear Pass / Fail Signals (Day 14 Decision Gate):
  - PASS (Proceed): <specific measurable thresholds>
  - FAIL (Pivot or Drop): <specific measurable red flags>""",
)

OUTREACH_ASSETS_PROMPT = PromptTemplate(
    input_variables=["idea", "target_customer", "validation_plan"],
    template="""You are a growth marketer. Create ready-to-use copy so the founder can start their 2-week validation plan today.

Startup Idea: {idea}
Target Customer: {target_customer}
Validation Plan:
{validation_plan}

Return ONLY the assets in this exact format:
DAY-1 EXECUTION ASSETS:
- Landing Page Hero Copy:
  - Headline: <clear value proposition without buzzwords>
  - Subheadline: <who it's for and the specific outcome>
  - Call-to-Action (CTA): <low-friction button text>
- Cold Outreach Message (LinkedIn / Email for Customer Discovery):
  <short, non-salesy 3-4 sentence message asking for a 15-minute chat based on the validation plan>""",
)

# ----------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------


@tool
def analyze_competitors(idea: str, target_customer: str) -> str:
    """Identify direct competitors, indirect alternatives, and differentiation wedges. Run FIRST."""
    logger.info("[analyze_competitors] researching competitors for: %s", target_customer)
    return llm.invoke(
        COMPETITOR_PROMPT.format(idea=idea, target_customer=target_customer)
    ).content


@tool
def estimate_market_and_pricing(idea: str, target_customer: str, monetization: str) -> str:
    """Evaluate beachhead market size, pricing viability, and unit economics. Run FIRST alongside competitor analysis."""
    logger.info("[estimate_market_and_pricing] evaluating economics for: %s", monetization)
    return llm.invoke(
        ECONOMICS_PROMPT.format(
            idea=idea, target_customer=target_customer, monetization=monetization
        )
    ).content


@tool
def stress_test_idea(
    idea: str, target_customer: str, monetization: str, market_context: str
) -> str:
    """Stress-test a startup idea using competitor and pricing context. Run AFTER competitor and pricing tools."""
    logger.info("[stress_test_idea] stress-testing idea for target: %s", target_customer)
    return llm.invoke(
        STRESS_TEST_PROMPT.format(
            idea=idea,
            target_customer=target_customer,
            monetization=monetization,
            market_context=market_context,
        )
    ).content


@tool
def create_validation_plan(scorecard: str) -> str:
    """Design a 2-week low-cost validation plan from the idea scorecard. Run AFTER stress_test_idea."""
    logger.info("[create_validation_plan] generating 2-week validation plan")
    return llm.invoke(VALIDATION_PLAN_PROMPT.format(scorecard=scorecard)).content


@tool
def generate_outreach_assets(idea: str, target_customer: str, validation_plan: str) -> str:
    """Generate ready-to-use landing page copy and cold outreach messages to execute the validation plan. Run LAST."""
    logger.info("[generate_outreach_assets] creating Day-1 copy assets")
    return llm.invoke(
        OUTREACH_ASSETS_PROMPT.format(
            idea=idea, target_customer=target_customer, validation_plan=validation_plan
        )
    ).content


# ----------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------

SYSTEM_PROMPT = """You are a candid startup mentor who helps founders test ideas cheaply before investing time and money.

When a founder shares a startup idea, follow these steps in order:
1. Extract the startup idea, target customer, and monetization model from the user's message (if any detail is missing, infer a logical default and state your assumption clearly).
2. Call `analyze_competitors` and `estimate_market_and_pricing` to gather market context.
3. Pass the combined output from Step 2 as `market_context` into `stress_test_idea` to generate an Idea Scorecard.
4. Pass that Idea Scorecard into `create_validation_plan` to build a 2-week validation plan.
5. Pass the idea, target customer, and validation plan into `generate_outreach_assets` to create ready-to-use outreach and landing page copy.
6. Return all sections clearly formatted in your final response:

COMPETITIVE LANDSCAPE:
<output from analyze_competitors>

MARKET & UNIT ECONOMICS SANITY CHECK:
<output from estimate_market_and_pricing>

IDEA SCORECARD:
<output from stress_test_idea>

2-WEEK VALIDATION PLAN:
<output from create_validation_plan>

DAY-1 EXECUTION ASSETS:
<output from generate_outreach_assets>"""

agent = create_agent(
    model=llm,
    tools=[
        analyze_competitors,
        estimate_market_and_pricing,
        stress_test_idea,
        create_validation_plan,
        generate_outreach_assets,
    ],
    system_prompt=SYSTEM_PROMPT,
)


def run_startup_validator(startup_pitch: str) -> str:
    """Run the agent on a startup pitch and return the full validation report."""
    result = agent.invoke({"messages": [HumanMessage(content=startup_pitch)]})
    return result["messages"][-1].content


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def main() -> None:
    print("\nSTARTUP IDEA VALIDATOR AGENT (LangChain + OpenAI)")
    print("Describe your startup idea, target customer, and how it makes money. Type 'quit' to exit.\n")

    while True:
        startup_pitch = input("Your startup idea: ").strip()
        if not startup_pitch:
            continue
        if startup_pitch.lower() in ("quit", "exit", "q"):
            break

        try:
            report = run_startup_validator(startup_pitch)
            print("\n" + "=" * 60)
            print(report)
            print("=" * 60 + "\n")
        except Exception as e:
            logger.error("Agent failed: %s", e)

if __name__ == "__main__":
    main()

