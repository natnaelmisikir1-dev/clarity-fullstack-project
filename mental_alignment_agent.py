# clarity_api/mental_agent.py
"""
Role → Keep operator state aligned with plan quality.
Task → Output a cue matched to conviction / clarity.
"""
from ..pydantic_models import AgentInputs, MentalAlignmentAdvice
from ..agent_config import CFG

def run(_: AgentInputs) -> MentalAlignmentAdvice:
    return MentalAlignmentAdvice(state=CFG.mental.default_state,
                                 cue="Breathe. Define invalidation & size to the plan.")



