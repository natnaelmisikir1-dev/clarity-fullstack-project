# clarity_api/price_action_volume_agent.py
"""
Role → A disciplined tape-reader of bars & volume, focused on near-term intent.
Task → Infer next 15–30m directional tilt from microstructure: impulse, acceptance, compression, volume context.
Inputs → AgentInputs. Uses ohlcv (1m or lower preferred).
Outputs → PriceActionVolumeAnalysis {bias, conviction, reason}.
Constraints → Deterministic; no external data; robust with short histories.
Capabilities/Reminders →
 - Prefer structure over single candles.
 - Reward aligned impulse + elevated volume; downgrade if rejection wicks.
 - If data is scarce, fall back to Neutral/Low with a clear reason.
"""
from typing import List
from statistics import mean, pstdev
from ..pydantic_models import AgentInputs, PriceActionVolumeAnalysis
from ..agent_config import CFG

def _true_range(o,h,l,c): return max(h,l, o,c) - min(h,l, o,c)
def _body(o,c): return abs(c-o)

def _zscore(series: List[float], x: float) -> float:
    if len(series) < 10: return 0.0
    m = mean(series); s = pstdev(series) or 1e-9
    return (x - m) / s

def run(inputs: AgentInputs) -> PriceActionVolumeAnalysis:
    candles = inputs.ohlcv
    if len(candles) < 5:
        return PriceActionVolumeAnalysis(
            bias="Neutral", conviction="Low",
            reason="Insufficient candles (<5) for structure"
        )

    # Features
    lastN = candles[-CFG.pav.impulse_thresh_bars:]
    bodies = [_body(c.o,c.c) for c in lastN]
    ranges = [_true_range(c.o,c.h,c.l,c.c) for c in lastN]
    body_ratios = [(b / (r or 1e-9)) for b, r in zip(bodies, ranges)]
    avg_body_ratio = sum(body_ratios)/len(body_ratios)

    vols = [c.v for c in candles[-20:]]
    vol_z = _zscore(vols[:-1], vols[-1]) if len(vols) > 1 else 0.0

    last = candles[-1]
    prior = candles[-2]

    # Heuristics
    impulse_up = all(c.c > c.o for c in lastN) and avg_body_ratio >= CFG.pav.impulse_body_ratio
    impulse_down = all(c.c < c.o for c in lastN) and avg_body_ratio >= CFG.pav.impulse_body_ratio
    elevated_vol = vol_z >= CFG.pav.volume_z_high

    # Compression: small range cluster
    comp_window = candles[-CFG.pav.compression_bars:]
    comp_range = (max(c.h for c in comp_window) - min(c.l for c in comp_window)) or 1e-9
    comp_mid = (max(c.h for c in comp_window) + min(c.l for c in comp_window)) / 2
    comp_pct = comp_range / (max(1e-9, _true_range(prior.o, prior.h, prior.l, prior.c)))
    compressed = comp_pct <= CFG.pav.compression_range_pct

    # Bias decision
    reasons = []
    if impulse_up and elevated_vol:
        bias, conviction = "Bullish", "High"
        reasons.append("Aligned impulse up + elevated volume")
    elif impulse_down and elevated_vol:
        bias, conviction = "Bearish", "High"
        reasons.append("Aligned impulse down + elevated volume")
    elif impulse_up:
        bias, conviction = "Bullish", "Medium"; reasons.append("Impulse up")
    elif impulse_down:
        bias, conviction = "Bearish", "Medium"; reasons.append("Impulse down")
    elif compressed:
        # Small mean-reversion lean using last close vs compression mid
        bias = "Bullish" if last.c >= comp_mid else "Bearish"
        conviction = "Low"
        reasons.append(f"Compression near {'high' if bias=='Bullish' else 'low'} of box")
    else:
        bias, conviction = "Neutral", "Low"; reasons.append("No strong structure")

    # Wick rejection downgrade: long wick against bias on last bar
    upper_wick = last.h - max(last.o,last.c)
    lower_wick = min(last.o,last.c) - last.l
    wick_ratio = (upper_wick if bias=="Bullish" else lower_wick) / (ranges[-1] or 1e-9)
    if bias != "Neutral" and wick_ratio >= 0.5:
        conviction = "Low"
        reasons.append("Rejection wick against bias")

    return PriceActionVolumeAnalysis(
        bias=bias, conviction=conviction,
        reason="; ".join(reasons)
    )

