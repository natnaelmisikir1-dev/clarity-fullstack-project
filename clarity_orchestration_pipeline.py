# clarity_api/clarity_orchestration_pipeline.py
from __future__ import annotations
from typing import Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime

# ---- IO MODELS (mirror what you have in pydantic_models.py; adapt names/fields) ----
class OHLCV(BaseModel):
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

class Trades(BaseModel):
    ts: datetime
    price: float
    size: float
    side: str  # 'buy'|'sell' or exchange native

class MBO(BaseModel):
    ts: datetime
    bid_px: float
    bid_sz: float
    ask_px: float
    ask_sz: float

class AgentInputs(BaseModel):
    ohlcv: list[OHLCV] = Field(default_factory=list)
    trades: list[Trades] = Field(default_factory=list)
    mbo: list[MBO] = Field(default_factory=list)
    symbol: str
    timeframe: str  # e.g., "1m", "5m"
    user_profile: Dict[str, Any] = Field(default_factory=dict)

class MarketContextOut(BaseModel):
    trend: str            # "up"|"down"|"sideways"
    regime: str           # "trend"|"range"|"volatile"
    confidence: float     # 0..1
    notes: str = ""

class OrderflowOut(BaseModel):
    imbalance: float      # negative to positive
    absorption: bool
    aggression: str       # "buy"|"sell"|"mixed"
    confidence: float
    notes: str = ""

class PriceActionOut(BaseModel):
    level_bias: str       # "bullish"|"bearish"|"neutral"
    key_levels: list[float]
    patterns: list[str]
    confidence: float
    notes: str = ""

class MentalOut(BaseModel):
    risk: str             # "low"|"med"|"high"
    posture: str          # "patient"|"active"|"standby"
    notes: str = ""

class DecisionOut(BaseModel):
    bias: str             # "long"|"short"|"neutral"
    conviction: float     # 0..1
    entry_hint: str
    invalidation_hint: str
    next_actions: list[str]
    rationale: str

# ---- IMPORT YOUR REAL AGENTS / LOADERS HERE ----
# from clarity_api.chart_input_loader import load_all_chart_inputs
# from clarity_api.agents.market_context_agent import run as run_market_context_agent
# from clarity_api.agents.orderbook_timesales_agent import run as run_orderbook_agent
# from clarity_api.agents.price_action_volume_agent import run as run_price_action_agent
# from clarity_api.agents.mental_agent import run as run_mental_agent
# from clarity_api.agents.decision_agent import run as run_decision_agent

# ---- TEMP STUBS (delete once you wire real imports) ----
def load_all_chart_inputs() -> AgentInputs:
    # Replace with your real CSV/Parquet decoding.
    # Minimal synthetic payload to prove the orchestration works.
    now = datetime.utcnow()
    ohlcv = [OHLCV(ts=now, open=100, high=101, low=99.5, close=100.8, volume=15000)]
    trades = [Trades(ts=now, price=100.75, size=250, side="buy")]
    mbo = [MBO(ts=now, bid_px=100.7, bid_sz=800, ask_px=100.8, ask_sz=900)]
    return AgentInputs(ohlcv=ohlcv, trades=trades, mbo=mbo, symbol="SPY", timeframe="1m")

def run_market_context_agent(inp: AgentInputs) -> MarketContextOut:
    return MarketContextOut(trend="up", regime="trend", confidence=0.72, notes="Higher highs; rising vol.")

def run_orderbook_agent(inp: AgentInputs) -> OrderflowOut:
    return OrderflowOut(imbalance=0.18, absorption=False, aggression="buy", confidence=0.65, notes="Lift bias")

def run_price_action_agent(inp: AgentInputs) -> PriceActionOut:
    return PriceActionOut(level_bias="bullish", key_levels=[100.2, 100.9, 101.4], patterns=["pullback"], confidence=0.6)

def run_mental_agent(inp: AgentInputs) -> MentalOut:
    return MentalOut(risk="med", posture="patient", notes="Wait for pullback to level")

def run_decision_agent(mc: MarketContextOut, of: OrderflowOut, pa: PriceActionOut, mn: MentalOut) -> DecisionOut:
    bias = "long" if mc.trend == "up" and of.aggression == "buy" and pa.level_bias == "bullish" else "neutral"
    conviction = round((mc.confidence + of.confidence + pa.confidence)/3, 2)
    return DecisionOut(
        bias=bias,
        conviction=conviction,
        entry_hint=f"Enter near {pa.key_levels[0]} if tape stays bid",
        invalidation_hint=f"Below {pa.key_levels[0]-0.4}",
        next_actions=["Set alert at key level", "Monitor imbalance", "Trail if > key level 2"],
        rationale=f"{mc.regime}, tape {of.aggression}, PA {pa.level_bias}, posture {mn.posture}"
    )

# ---- ORCHESTRATION ----
def run_pipeline() -> Dict[str, Any]:
    inputs = load_all_chart_inputs()
    market = run_market_context_agent(inputs)
    orderf = run_orderbook_agent(inputs)
    pricea = run_price_action_agent(inputs)
    mental = run_mental_agent(inputs)
    decision = run_decision_agent(market, orderf, pricea, mental)
    return {
        "symbol": inputs.symbol,
        "timeframe": inputs.timeframe,
        "market": market.dict(),
        "orderflow": orderf.dict(),
        "price_action": pricea.dict(),
        "mental": mental.dict(),
        "decision": decision.dict(),
    }

if __name__ == "__main__":
    out = run_pipeline()
    from json import dumps
    print(dumps(out, indent=2, default=str))



