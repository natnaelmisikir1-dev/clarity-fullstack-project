# clarity_api/decision_agent.py
"""
Role → Synthesize agents into a single near-term call.
Task → Determine bias/conviction with a simple, tunable voting system.
"""
from ..pydantic_models import (
    DecisionRecommendation, MarketContextAnalysis, PriceActionVolumeAnalysis,
    OrderbookTimeSalesAnalysis, MentalAlignmentAdvice
)
from ..agent_config import CFG

def run_decision(mc: MarketContextAnalysis,
                 pav: PriceActionVolumeAnalysis,
                 obts: OrderbookTimeSalesAnalysis,
                 mental: MentalAlignmentAdvice) -> DecisionRecommendation:
    votes = [mc.bias, pav.bias, obts.bias]
    bull = votes.count("Bullish"); bear = votes.count("Bearish")

    if bull == 3 or bear == 3:
        bias = "Bullish" if bull == 3 else "Bearish"
        conviction = "High"
        why = "Unanimous agreement"
    elif bull > bear:
        bias, conviction, why = "Bullish", "Medium", "Majority vote"
    elif bear > bull:
        bias, conviction, why = "Bearish", "Medium", "Majority vote"
    else:
        # tie-breaker
        pref = CFG.dec.tie_breaker_priority
        tie_agent = obts if pref == "Orderflow" else pav
        bias = tie_agent.bias
        conviction = "Low" if bias == "Neutral" else "Medium"
        why = f"Tie → {pref}"

    reason = f"{why}; votes={votes}; mental={mental.state}"
    return DecisionRecommendation(bias=bias, conviction=conviction, reason=reason, time_horizon_min=20)




