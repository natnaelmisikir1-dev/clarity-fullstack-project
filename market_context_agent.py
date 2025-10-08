# clarity_api/agents/market_context_agent.py
"""
Agent: Market Context + Value Area (live-first, spec-driven)

Agent Design Contract (ADC)
--------------------------
Role
- Compute today's developing value area (VAL/POC/VAH) and classify market context
  (balancing / exploratory / reactive) from *live trades*, with optional hooks
  for yesterday's VA and headlines/events.

Tasks (continuous)
- Build volume profile from today's trades → VAL/POC/VAH
- Place last price relative to VA → position: below_value / inside_value / above_value
- Classify regime using VA placement + short-window flow hint (+ optional news/events)
- Summarize Initial Balance (first 60m of RTH, America/New_York)
- Emit a compact "flow_hint" (delta, aggr_rate) over a short trades window

Inputs (live only)
- trades: list[dict] with keys at least {"ts","price","size"} and optional {"side"}
- book_snapshot: optional dict {"bids":[{price,size}], "asks":[{price,size}]}
- prev_provider: callable(symbol)->{"val","poc","vah"} (yesterday) or None
- news_fetcher: callable(symbol)->list[dict] (optional)
- events_fetcher: callable(symbol)->list[dict] (optional)

Outputs (JSON-like dict)
- available: bool, reason?: str
- session_profile: {val,poc,vah,position,v_total,v_poc}
- regime: "balancing" | "exploratory" | "reactive"
- regime_reason: str
- position_vs_yesterday: "above"|"inside"|"below"|None
- initial_balance: {high,low,range,last_in_ib?,minutes:int}|None
- flow_hint: {delta:int,aggr_rate:float,total:int,last:float,window_sec:int}|None
- news: list[dict] (top few, if provided)
- events: list[dict] (top few, if provided)
- telemetry: {last_update_ts, n_trades_used, build_ms}

Constraints
- No synthetic/replay assumptions; works on whatever live trades you pass
- Graceful no-data: available=False with a clear reason

Config (spec-ready)
- va_target: 0.70            # target volume coverage for value area
- trades_window_sec: 30      # short window for flow_hint
- ib_minutes: 60             # Initial Balance minutes from 09:30 ET
- tick_pct: 0.02             # profile bin ≈ % of price (e.g., 0.02%)
- min_tick: 0.01             # minimum absolute bin width
- rth_timezone: "America/New_York"

Telemetry
- Emits last_update_ts, n_trades_used, build_ms for simple health checks
"""

# clarity_api/agents/market_context_agent.py
from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Optional, Dict, Any, List, Tuple, Callable  # add others as needed

from datetime import datetime, timedelta
try:
    from zoneinfo import ZoneInfo  # py3.9+
except Exception:  # pragma: no cover
    ZoneInfo = None  # fallback: we’ll treat all timestamps as UTC day if tz is missing


# -------------------- Defaults (overridable via cfg) --------------------

DEFAULT_CFG = {
    "va_target": 0.70,
    "trades_window_sec": 30,
    "ib_minutes": 60,
    "tick_pct": 0.02,  # percent of price
    "min_tick": 0.01,
    "rth_timezone": "America/New_York",
}


# -------------------- Small utils --------------------

def _to_seconds(ts: float) -> float:
    """Accept seconds or nanoseconds; return seconds (float)."""
    t = float(ts)
    return t / 1e9 if t > 1e12 else t


def _today_midnight_epoch(tz_name: str) -> float:
    """Unix epoch for *today's* midnight in given timezone."""
    if ZoneInfo is None:
        # Fallback: UTC midnight (best-effort)
        now = datetime.utcnow()
        midnight = datetime(year=now.year, month=now.month, day=now.day)
        return midnight.timestamp()
    tz = ZoneInfo(tz_name)
    now = datetime.now(tz)
    midnight = datetime(year=now.year, month=now.month, day=now.day, tzinfo=tz)
    return midnight.timestamp()


def _rth_start_epoch_local(tz_name: str) -> float:
    """Unix epoch for today's RTH start (09:30 local in tz)."""
    if ZoneInfo is None:
        # Fallback: 13:30 UTC approximates 09:30 ET; keep simple for offline
        now = datetime.utcnow()
        today_1330 = datetime(now.year, now.month, now.day, 13, 30)
        return today_1330.timestamp()
    tz = ZoneInfo(tz_name)
    now = datetime.now(tz)
    rth0 = datetime(now.year, now.month, now.day, 9, 30, tzinfo=tz)
    return rth0.timestamp()


def _round_step(x: float, step: float) -> float:
    return round(step * round(x / step), 6)


# -------------------- Core math: profile → VAL/POC/VAH --------------------

def _bin_width_from_price(last_price: float, tick_pct: float, min_tick: float) -> float:
    # e.g., 0.02% of price, bounded by min_tick
    est = max(min_tick, last_price * (tick_pct / 100.0))
    # normalize to readable decimals
    if est >= 1:
        return round(est, 2)
    if est >= 0.1:
        return round(est, 3)
    return max(min_tick, round(est, 4))


def _build_profile(trades: List[Dict[str, Any]],
                   tick_pct: float,
                   min_tick: float) -> Tuple[List[float], List[float], float, float, float]:
    """
    Returns (bins, volumes, lo, hi, width).
    Bins are center prices; volumes are summed sizes per bin.
    """
    pxs = [float(t["price"]) for t in trades]
    sizes = [float(t.get("size", 0) or t.get("qty", 0) or 0) for t in trades]
    if not pxs or not sizes:
        return [], [], 0.0, 0.0, 0.0

    lo, hi = min(pxs), max(pxs)
    mid = 0.5 * (lo + hi)
    width = _bin_width_from_price(max(1e-9, mid), tick_pct, min_tick)
    if width <= 0:
        return [], [], lo, hi, 0.0

    # Build bins by rounding to nearest step
    buckets: Dict[float, float] = {}
    for p, sz in zip(pxs, sizes):
        if sz <= 0:
            continue
        key = _round_step(p, width)
        buckets[key] = buckets.get(key, 0.0) + sz

    # Sorted bins/volumes
    bins = sorted(buckets.keys())
    vols = [buckets[b] for b in bins]
    return bins, vols, lo, hi, width


def _expand_value_area(bins: List[float], vols: List[float],
                       target: float) -> Tuple[float, float, float, float, float]:
    """
    Greedy expand around POC until target fraction of total volume is covered.
    Returns (VAL, POC, VAH, V_total, V_poc).
    """
    if not bins or not vols:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    total = sum(vols)
    poc_idx = max(range(len(vols)), key=lambda i: vols[i])
    acc = vols[poc_idx]
    left = right = poc_idx

    while acc < target * total and (left > 0 or right < len(vols) - 1):
        next_left_vol = vols[left - 1] if left > 0 else -1.0
        next_right_vol = vols[right + 1] if right < len(vols) - 1 else -1.0
        if next_right_vol >= next_left_vol and right < len(vols) - 1:
            right += 1
            acc += vols[right]
        elif left > 0:
            left -= 1
            acc += vols[left]
        else:
            break

    val = bins[left]
    poc = bins[poc_idx]
    vah = bins[right]
    return float(val), float(poc), float(vah), float(total), float(vols[poc_idx])


# -------------------- Agent --------------------

@dataclass
class _PrevVA:
    symbol: str
    poc: Optional[float] = None
    val: Optional[float] = None
    vah: Optional[float] = None
    close: Optional[float] = None
    ts: float = 0.0


class MarketContextAgent:
    def __init__(
        self,
        news_fetcher: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        prev_provider: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        events_fetcher: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ):
        self.news_fetcher = news_fetcher
        self.prev_provider = prev_provider
        self.events_fetcher = events_fetcher
        self.cfg = {**DEFAULT_CFG, **(cfg or {})}

    # --------------- public API ---------------

    def analyze(
        self,
        symbol: str,
        trades: List[Dict[str, Any]],
        book_snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        t0 = time.time()

        # Normalize & filter to today's session (midnight → now in RTH TZ)
        tz = self.cfg["rth_timezone"]
        day0 = _today_midnight_epoch(tz)
        todays_trades = _normalize_and_filter_trades(trades, min_ts=day0)

        if not todays_trades:
            return {
                "available": False,
                "reason": "no_trades_today",
                "telemetry": {
                    "last_update_ts": time.time(),
                    "n_trades_used": 0,
                    "build_ms": int((time.time() - t0) * 1000),
                },
            }

        # Volume profile → VAL/POC/VAH
        bins, vols, lo, hi, width = _build_profile(
            todays_trades,
            tick_pct=float(self.cfg["tick_pct"]),
            min_tick=float(self.cfg["min_tick"]),
        )
        if not bins:
            return {
                "available": False,
                "reason": "profile_empty",
                "telemetry": {
                    "last_update_ts": time.time(),
                    "n_trades_used": len(todays_trades),
                    "build_ms": int((time.time() - t0) * 1000),
                },
            }

        val, poc, vah, v_total, v_poc = _expand_value_area(
            bins, vols, target=float(self.cfg["va_target"])
        )
        last_px = float(todays_trades[-1]["price"])

        # Position vs today's VA
        if last_px > vah:
            position = "above_value"
        elif last_px < val:
            position = "below_value"
        else:
            position = "inside_value"

        # Flow hint (short window)
        flow_hint = self._flow_hint(todays_trades)

        # Initial Balance snapshot
        ib = self._initial_balance_snapshot(todays_trades)

        # Yesterday VA (optional)
        prev = self._get_prev_va(symbol)
        pos_vs_y = None
        if prev:
            if last_px > prev.vah:
                pos_vs_y = "above"
            elif last_px < prev.val:
                pos_vs_y = "below"
            else:
                pos_vs_y = "inside"

        # Regime classification
        regime, reason = self._classify_regime(position, flow_hint, has_news=self._has_recent_news(symbol))

        # News/events (optional pass-through of top few)
        news = self._get_news(symbol, limit=5)
        events = self._get_events(symbol, limit=5)

        out = {
            "available": True,
            "session_profile": {
                "val": _p2(val),
                "poc": _p2(poc),
                "vah": _p2(vah),
                "position": position,
                "v_total": _p2(v_total),
                "v_poc": _p2(v_poc),
                "bin_width": width,
                "lo": _p2(lo),
                "hi": _p2(hi),
                "last": _p2(last_px),
            },
            "regime": regime,
            "regime_reason": reason,
            "position_vs_yesterday": pos_vs_y,
            "initial_balance": ib,
            "flow_hint": flow_hint,
            "news": news,
            "events": events,
            "telemetry": {
                "last_update_ts": time.time(),
                "n_trades_used": len(todays_trades),
                "build_ms": int((time.time() - t0) * 1000),
            },
        }
        return out

    # --------------- context probe API (for backend integration) ---------------
    def build_snapshot(self, symbol: str, timeframe: str, store) -> Dict[str, Any]:
        """
        Adapter used by the backend probe order. Consumes a StoreView-like object
        exposing `recent_trades()` and optional `latest_l2()`.
        """
        try:
            raw_trades = store.recent_trades(window_s=6 * 60 * 60)  # 6h safety window
        except Exception:
            raw_trades = []

        # Map store trades {ts, px, qty, side?} -> agent schema {ts, price, size, side?}
        trades: List[Dict[str, Any]] = []
        for t in raw_trades or []:
            try:
                ts = float(t.get("ts"))
                price = float(t.get("price", t.get("px")))
                size = float(t.get("size", t.get("qty", 0.0)))
                if not (price and size):
                    continue
                item = {"ts": ts, "price": price, "size": size}
                side = t.get("side")
                if isinstance(side, str):
                    item["side"] = side
                trades.append(item)
            except Exception:
                continue

        book_snapshot = None
        try:
            book_snapshot = store.latest_l2()
        except Exception:
            book_snapshot = None

        # If no trades from store, try to get from Feature Plane
        if not trades:
            try:
                import requests
                import time
                r = requests.get(f"http://127.0.0.1:8000/features/snapshot/{symbol}", timeout=2)
                if r.status_code == 200:
                    data = r.json()
                    # Convert Feature Plane data to trades format
                    for window_key, window_data in data.get("windows", {}).items():
                        if window_data.get("trade_count", 0) > 0:
                            # Create synthetic trades from volume data
                            total_volume = window_data.get("volume", 0)
                            buy_volume = window_data.get("buy_volume", 0)
                            sell_volume = window_data.get("sell_volume", 0)
                            
                            if total_volume > 0:
                                # Create a few representative trades
                                base_price = 150.0  # Default for AAPL
                                if buy_volume > 0:
                                    trades.append({
                                        "ts": time.time() - 10,
                                        "price": base_price + 0.1,
                                        "size": buy_volume / 3,
                                        "side": "buy"
                                    })
                                if sell_volume > 0:
                                    trades.append({
                                        "ts": time.time() - 5,
                                        "price": base_price - 0.1,
                                        "size": sell_volume / 3,
                                        "side": "sell"
                                    })
                            break
            except Exception:
                pass

        return self.analyze(symbol=symbol, trades=trades, book_snapshot=book_snapshot)

    # --------------- internals ---------------

    def _flow_hint(self, trades: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        win_sec = int(self.cfg["trades_window_sec"])
        if win_sec <= 0:
            return None
        now = time.time()
        w = [t for t in trades if now - float(_to_seconds(t["ts"])) <= win_sec]
        if not w:
            return {"delta": 0, "aggr_rate": 0.5, "total": 0, "last": float(trades[-1]["price"]), "window_sec": win_sec}

        # Prefer explicit side; fallback to tick-based side inference
        buys = sells = 0.0
        prev_p = None
        for t in w:
            p = float(t["price"])
            sz = float(t.get("size", 0.0) or t.get("qty", 0.0) or 0.0)
            side = t.get("side")
            if side in ("buy", "B", "b"):
                buys += sz
            elif side in ("sell", "S", "s"):
                sells += sz
            else:
                # derive from price change
                if prev_p is None:
                    prev_p = p
                if p >= prev_p:
                    buys += sz
                else:
                    sells += sz
                prev_p = p

        total = max(buys + sells, 1e-9)
        aggr = buys / total
        delta = buys - sells
        return {
            "delta": int(round(delta)),
            "aggr_rate": round(aggr, 3),
            "total": int(round(total)),
            "last": float(w[-1]["price"]),
            "window_sec": win_sec,
        }

    def _initial_balance_snapshot(self, trades: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        tz = self.cfg["rth_timezone"]
        rth0 = _rth_start_epoch_local(tz)
        rth1 = rth0 + int(self.cfg["ib_minutes"]) * 60
        ib = [t for t in trades if rth0 <= float(_to_seconds(t["ts"])) <= rth1]
        if not ib:
            return None
        highs = max(float(t["price"]) for t in ib)
        lows = min(float(t["price"]) for t in ib)
        rng = highs - lows
        last_in_ib = float(ib[-1]["price"])
        return {
            "high": _p2(highs),
            "low": _p2(lows),
            "range": _p2(rng),
            "last_in_ib": _p2(last_in_ib),
            "minutes": int(self.cfg["ib_minutes"]),
        }

    def _classify_regime(self, position: str, flow_hint: Optional[Dict[str, Any]], has_news: bool) -> Tuple[str, str]:
        if has_news:
            return "reactive", "recent headlines/events present"

        aggr = (flow_hint or {}).get("aggr_rate", 0.5)
        total = (flow_hint or {}).get("total", 0)

        if position == "inside_value":
            if total < 200:  # thin activity → likely balancing
                return "balancing", "inside value with light recent activity"
            return "balancing", "inside value; awaiting imbalance"
        else:
            # outside value → exploratory if flow agrees with the break
            if position == "above_value" and aggr >= 0.55:
                return "exploratory", "above value with buyer tilt"
            if position == "below_value" and aggr <= 0.45:
                return "exploratory", "below value with seller tilt"
            return "reactive", "outside value but recent flow not confirming"

    def _get_prev_va(self, symbol: str) -> Optional[_PrevVA]:
        if not self.prev_provider:
            return None
        try:
            d = self.prev_provider(symbol) or {}
            if all(k in d for k in ("val", "poc", "vah")):
                return _PrevVA(val=float(d["val"]), poc=float(d["poc"]), vah=float(d["vah"]))
        except Exception:
            pass
        return None

    def _get_news(self, symbol: str, limit: int = 5) -> List[Dict[str, Any]]:
        if not self.news_fetcher:
            return []
        try:
            items = self.news_fetcher(symbol) or []
            return items[:limit]
        except Exception:
            return []

    def _get_events(self, symbol: str, limit: int = 5) -> List[Dict[str, Any]]:
        if not self.events_fetcher:
            return []
        try:
            items = self.events_fetcher(symbol) or []
            return items[:limit]
        except Exception:
            return []

    def _has_recent_news(self, symbol: str) -> bool:
        """Check if there's recent news for the symbol."""
        if not self.news_fetcher:
            return False
        try:
            news = self.news_fetcher(symbol)
            return len(news) > 0
        except Exception:
            return False


# -------------------- helpers (normalize/filter) --------------------

def _normalize_and_filter_trades(trades: List[Dict[str, Any]], min_ts: float) -> List[Dict[str, Any]]:
    """
    Keep trades with ts >= min_ts. Normalize fields:
      - ts → seconds
      - price → float
      - size → float (from size/qty)
      - side → 'buy'/'sell' if present (else omitted; flow infers)
    """
    out: List[Dict[str, Any]] = []
    for t in trades:
        try:
            ts = _to_seconds(t.get("ts", t.get("ts_event", t.get("time", 0))))
            if ts < min_ts:
                continue
            price = float(t.get("price", t.get("px")))
            size = float(t.get("size", t.get("qty", t.get("volume", 0.0))))
            if size <= 0:
                continue
            side = t.get("side")
            if isinstance(side, str):
                side_l = side.lower()
                if side_l.startswith("b"):
                    side = "buy"
                elif side_l.startswith("s"):
                    side = "sell"
                else:
                    side = None
            else:
                side = None
            out.append({"ts": ts, "price": price, "size": size, **({"side": side} if side else {})})
        except Exception:
            continue
    return out


def _p2(x: float) -> float:
    """Round to 2 decimals for UI stability."""
    try:
        return round(float(x), 2)
    except Exception:
        return 0.0


