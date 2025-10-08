# clarity_api/orderbook_timesales_agent.py
"""
Role → Read immediate flow: prints vs micro-VWAP, top-of-book tilt, and follow-through.
Task → Detect which side is pressing *now* and if price respects that pressure.
"""
from ..pydantic_models import AgentInputs, OrderbookTimeSalesAnalysis
from ..agent_config import CFG

def _micro_vwap(trades):
    if not trades: return 0.0
    num = sum(t.price*t.size for t in trades)
    den = sum(t.size for t in trades) or 1e-9
    return num/den

def run(inputs: AgentInputs) -> OrderbookTimeSalesAnalysis:
    trades = inputs.raw_trades
    had_mbo = len(inputs.raw_mbo) > 0

    if not trades:
        return OrderbookTimeSalesAnalysis(bias="Neutral", conviction="Low", reason="No prints", had_mbo=had_mbo)

    window = trades[-CFG.obts.vwap_window_trades:] if len(trades) > CFG.obts.vwap_window_trades else trades
    vwap = _micro_vwap(window)
    last_px = window[-1].price

    # Basic bias: last vs micro-VWAP
    bias = "Bullish" if last_px >= vwap else "Bearish"
    reasons = [f"Last {last_px:.2f} vs micro-VWAP {vwap:.2f}"]

    # If we have any top-of-book snapshots, estimate 5-level imbalance (coarse)
    if had_mbo:
        depth = inputs.raw_mbo[-5:] if len(inputs.raw_mbo) >= 5 else inputs.raw_mbo
        bid_sz = sum(l.size for s in depth for l in s.bids[:1]) # top-level proxy
        ask_sz = sum(l.size for s in depth for l in s.asks[:1])
        denom = max(1e-9, bid_sz+ask_sz)
        imb = (bid_sz - ask_sz)/denom
        if abs(imb) >= CFG.obts.imbalance_thresh_pct:
            reasons.append(f"Top-of-book imbalance {'bid' if imb>0 else 'ask'} {abs(imb):.2%}")

    # Follow-through: crude test vs prior bests from snapshots
    # (If no MBO, skip; we already have VWAP signal)
    conviction = "Medium" if had_mbo else "Low"
    return OrderbookTimeSalesAnalysis(bias=bias, conviction=conviction, reason="; ".join(reasons), had_mbo=had_mbo)



