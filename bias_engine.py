from pydantic import BaseModel, Field
from typing import Literal, List
from datetime import datetime

from schemas.pydantic_models import AgentInputs
from agents.market_context_agent import market_context_agent
from agents.order_book_ts_agent import order_book_ts_agent
from agents.priceaction_volume_agent import priceaction_volume_agent

# === Output Schema for Bias Engine ===

class BiasEngineOutput(BaseModel):
    """
    Synthesized bias decision based on multiple agents without mental or emotional filters.
    """
    aggregated_bias: Literal["Bullish", "Bearish", "Neutral"] = Field(..., description="Synthesized directional bias from core agents")
    bias_confidence: Literal["Low", "Medium", "High"] = Field(..., description="Confidence in this bias outcome based on agreement strength")
    supporting_reasons: List[str] = Field(..., description="Agent-specific reasons that contributed to the final bias")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Timestamp of bias synthesis")


# === Bias Engine Logic ===

async def bias_engine_agent(input_data: AgentInputs) -> BiasEngineOutput:
    """
    Aggregates and evaluates bias outputs from market context, order book, and price action agents.
    """

    # Run agents in parallel or sequentially
    market_ctx = await market_context_agent(input_data=input_data)
    orderflow_ctx = await order_book_ts_agent(input_data=input_data)
    priceaction_ctx = await priceaction_volume_agent(input_data=input_data)

    # Collect individual biases
    orderflow_bias = orderflow_ctx.detected_bias  # Bullish, Bearish, Neutral
    priceaction_bias = priceaction_ctx.potential_signals[0]  # First signal, assumed most prominent
    market_phase = market_ctx.market_bias  # Seeking Value, Establishing Value, Unknown

    # Convert market phase to directional bias
    if market_phase == "Seeking Value":
        market_bias = "Bullish" if input_data.current_price > input_data.current_open else "Bearish"
    elif market_phase == "Establishing Value":
        market_bias = "Neutral"
    else:
        market_bias = "Neutral"

    bias_votes = [orderflow_bias, priceaction_bias, market_bias]

    # Count votes
    count = {
        "Bullish": bias_votes.count("Bullish"),
        "Bearish": bias_votes.count("Bearish"),
        "Neutral": bias_votes.count("Neutral"),
    }

    # Decide majority bias
    if count["Bullish"] > count["Bearish"]:
        aggregated_bias = "Bullish"
    elif count["Bearish"] > count["Bullish"]:
        aggregated_bias = "Bearish"
    else:
        aggregated_bias = "Neutral"

    # Confidence scoring
    vote_strength = max(count.values())
    if vote_strength == 3:
        bias_confidence = "High"
    elif vote_strength == 2:
        bias_confidence = "Medium"
    else:
        bias_confidence = "Low"

    # Supporting reasons
    supporting_reasons = [
        f"Market Context indicates: {market_phase} → {market_bias}",
        f"Order Flow Agent: {orderflow_ctx.flow_summary} → {orderflow_bias}",
        f"Price Action Agent: {priceaction_ctx.signal_summary} → {priceaction_bias}",
    ]

    return BiasEngineOutput(
        aggregated_bias=aggregated_bias,
        bias_confidence=bias_confidence,
        supporting_reasons=supporting_reasons,
        timestamp=datetime.utcnow()
    )
