# clarity_api/main.py
import os, csv, time, json, asyncio, random, uuid
from collections import deque, defaultdict
from typing import Dict, Any, Deque, Optional, Tuple, List
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

# --- for mic upload / responses
from fastapi import UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi import Request
from fastapi import WebSocket, WebSocketDisconnect

# ---------------- .env loader (stable across reloads)
try:
    from dotenv import load_dotenv  # pip install python-dotenv
    load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env")
except Exception:
    pass

# ---------------- Flags / env
def _truthy(v: Optional[str]) -> bool:
    return str(v or "").lower() in ("1", "true", "yes", "on")

ALLOW_SYNTHETIC = _truthy(os.getenv("ALLOW_SYNTHETIC", "0"))

# ---------------- FastAPI + CORS
app = FastAPI(title="Clarity Orchestrator")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "null"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ======================================================================
# Feature Plane imports + router mount
# ======================================================================
from pydantic import BaseModel, Field, ValidationError

# Try package-relative import first (when running as `uvicorn clarity_api.main:app`)
try:
    from .feature_plane import (
        router as feature_router,
        feature_service,
        TradeFrame,
        L2Update,
        FeatureSnapshot,
    )
except ImportError:
    # Fallback if launched from within clarity_api/
    from feature_plane import (
        router as feature_router,
        feature_service,
        TradeFrame,
        L2Update,
        FeatureSnapshot,
    )

# Mount Feature Plane API at /features (snapshot/history/ws)
app.include_router(feature_router, prefix="/features", tags=["features"])

# ======================================================================
# Algorithmic Impact Analyzer - Educational/Proof of Concept
# ======================================================================
try:
    from .algo_impact_analyzer import analyze_symbol_impact
except ImportError:
    from algo_impact_analyzer import analyze_symbol_impact

# ======================================================================
# Market Context Agent — ctor shape: (cfg, events_fetcher, news_fetcher, prev_provider)
# ======================================================================
import inspect
from typing import Optional, List, Dict, Any

try:
    from .agents.market_context_agent import MarketContextAgent  # package-relative
except ImportError:
    # Fallback when running this file directly (no package context)
    from agents.market_context_agent import MarketContextAgent

try:
    from .agents.algo_recognition_agent import AlgoRecognitionAgent
except ImportError:
    from agents.algo_recognition_agent import AlgoRecognitionAgent

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "").strip()

# TradingEconomics: support either split vars or "key:secret" combined
_te_combined = os.getenv("TRADINGECONOMICS_API_KEY", "").strip()
_te_key = os.getenv("TE_API_KEY", "").strip()
_te_secret = os.getenv("TE_API_SECRET", "").strip()
if ":" in _te_combined and not (_te_key and _te_secret):
    try:
        _te_key, _te_secret = _te_combined.split(":", 1)
    except ValueError:
        _te_key, _te_secret = _te_combined, ""

CTX_REFRESH_SEC = int(os.getenv("CTX_REFRESH_SEC", "60"))

# ---- Minimal adapters (sync-friendly with async wrappers)
class _NewsFetcher:
    def __init__(self, finnhub_key: Optional[str]):
        self.key: Optional[str] = finnhub_key or None
        self._session = None

    def _ensure(self):
        if self._session is None:
            import requests
            self._session = requests.Session()

    def fetch(self, symbol: str) -> List[Dict[str, Any]]:
        if not self.key:
            return []
        try:
            self._ensure()
            import datetime as _dt
            to = _dt.date.today().isoformat()
            fr = (_dt.date.today() - _dt.timedelta(days=1)).isoformat()
            r = self._session.get(
                "https://finnhub.io/api/v1/company-news",
                params={"symbol": symbol.upper(), "from": fr, "to": to, "token": self.key},
                timeout=8,
            )
            if r.status_code != 200:
                return []
            j = r.json()
            return j if isinstance(j, list) else []
        except Exception:
            return []

    async def get_news(self, symbol: str) -> List[Dict[str, Any]]:
        return self.fetch(symbol)

class _EventsFetcher:
    def __init__(self, te_key: Optional[str], te_secret: Optional[str]):
        self.key: Optional[str] = te_key or None
        self.secret: Optional[str] = te_secret or None
        self._session = None

    def _ensure(self):
        if self._session is None:
            import requests
            self._session = requests.Session()

    def fetch(self) -> List[Dict[str, Any]]:
        if not (self.key and self.secret):
            return []
        try:
            self._ensure()
            r = self._session.get(
                "https://api.tradingeconomics.com/calendar",
                params={"c": f"{self.key}:{self.secret}"},
                timeout=8,
            )
            if r.status_code != 200:
                return []
            data = r.json()
            return data if isinstance(data, list) else []
        except Exception:
            return []

    async def get_today(self) -> List[Dict[str, Any]]:
        return self.fetch()

class _PrevDayProvider:
    """Stub for yesterday's POC/VAL/VAH; wire to your store later."""
    def get(self, symbol: str) -> Dict[str, Any]:
        return {}
    async def get_async(self, symbol: str) -> Dict[str, Any]:
        return self.get(symbol)

# ---- Build cfg as a DICT (agent expects a mapping)
cfg: Dict[str, Any] = {
    "refresh_sec": CTX_REFRESH_SEC,
    "finnhub_key": FINNHUB_API_KEY or None,
    "te_key": _te_key or None,
    "te_secret": _te_secret or None,
}

events_fetcher = _EventsFetcher(_te_key or None, _te_secret or None)
news_fetcher = _NewsFetcher(FINNHUB_API_KEY or None)
prev_provider = _PrevDayProvider()
cfg = {
    "rth_timezone": "America/New_York",
    "te_key": _te_key or None,
    "te_secret": _te_secret or None,
}

def _build_ctx() -> MarketContextAgent:
    sig = inspect.signature(MarketContextAgent.__init__)
    params = set(sig.parameters.keys()) - {"self"}
    required = {"cfg", "events_fetcher", "news_fetcher", "prev_provider"}
    missing = required - params
    if missing:
        raise RuntimeError(
            f"MarketContextAgent constructor mismatch. Missing params: {sorted(missing)}. Got: {sorted(params)}"
        )
    return MarketContextAgent(
        cfg=cfg,
        events_fetcher=events_fetcher,
        news_fetcher=news_fetcher,
        prev_provider=prev_provider,
    )

ctx_agent = _build_ctx()
algo_agent = AlgoRecognitionAgent()

# Optionally: helpers used by startup/shutdown elsewhere in your file
import inspect as _inspect
async def _maybe_async_call(obj, name: str):
    fn = getattr(obj, name, None)
    if not fn:
        return
    if _inspect.iscoroutinefunction(fn):
        await fn()
    else:
        fn()

# ======================================================================
# Specs (optional; hot-reload)
# ======================================================================
try:
    import yaml  # type: ignore
except Exception:
    yaml = None

SPEC_DIR = Path(os.getenv("SPEC_DIR") or Path(__file__).resolve().parents[1] / "specs" / "agents")
_SPEC_CACHE: Dict[str, Dict[str, Any]] = {}

def load_spec(name: str) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    if not yaml:
        return None, None
    try:
        p = SPEC_DIR / f"{name}.yml"
        m = p.stat().st_mtime
        c = _SPEC_CACHE.get(name)
        if not c or c["mtime"] != m:
            _SPEC_CACHE[name] = {"mtime": m, "data": yaml.safe_load(p.read_text())}
        return _SPEC_CACHE[name]["data"], _SPEC_CACHE[name]["mtime"]
    except Exception:
        return None, None

# ======================================================================
# Snapshot + hub (existing)
# ======================================================================
class Snapshot:
    def __init__(self):
        self.trades: Deque[Dict[str, Any]] = deque(maxlen=2000)
        self.last_px: Optional[float] = None
        self.ohlcv_1m: Deque[Dict[str, Any]] = deque(maxlen=240)

    def apply_trade(self, ts: float, px: float, qty: float):
        side = "buy" if (self.last_px is None or px >= self.last_px) else "sell"
        self.trades.append({"ts": ts, "px": px, "qty": qty, "side": side})
        self.last_px = px
        minute = int(ts // 60)
        if not self.ohlcv_1m or self.ohlcv_1m[-1]["minute"] != minute:
            self.ohlcv_1m.append({"minute": minute, "o": px, "h": px, "l": px, "c": px, "v": qty})
        else:
            b = self.ohlcv_1m[-1]
            if px > b["h"]: b["h"] = px
            if px < b["l"]: b["l"] = px
            b["c"] = px
            b["v"] += qty

# ======================================================================
# Utilities (moved up so _discover_csv is defined before use)
# ======================================================================
def _discover_csv() -> Optional[str]:
    """Try a few likely places, then glob."""
    root = Path(__file__).resolve().parents[1]
    candidates = [
        root / "clarity-ui" / "clarity-data" / "decoded_trades_20250731.csv",
        Path(__file__).resolve().parent / "decoded_trades_20250731.csv",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    for p in root.rglob("decoded_trades_*.csv"):
        return str(p)
    return None

class LiveMarketHub:
    def __init__(self):
        self.snapshots: Dict[str, Snapshot] = {}
        self.tasks: Dict[str, asyncio.Task] = {}
        self.csv_path = os.getenv("REPLAY_CSV") or _discover_csv()
        self.replay_symbol = (os.getenv("REPLAY_SYMBOL") or "TSLA").upper()
        self.speed = float(os.getenv("REPLAY_SPEED", "8.0"))

    async def ensure_symbol(self, symbol: str):
        symbol = (symbol or self.replay_symbol).upper()
        if symbol not in self.snapshots:
            self.snapshots[symbol] = Snapshot()
        if symbol not in self.tasks:
            # Only start replay if CSV exists; only start synthetic if ALLOW_SYNTHETIC=1
            if self.csv_path and os.path.exists(self.csv_path):
                self.tasks[symbol] = asyncio.create_task(self._replay_loop(symbol, self.csv_path))
            elif ALLOW_SYNTHETIC:
                self.tasks[symbol] = asyncio.create_task(self._synthetic_loop(symbol))
            # else: do not schedule anything; wait for live pushes via /bridge

    def latest(self, symbol: str) -> Snapshot:
        return self.snapshots[(symbol or self.replay_symbol).upper()]

    async def _replay_loop(self, symbol: str, csv_path: str):
        snap = self.snapshots[symbol]
        def parse_row(r: Dict[str, str]):
            ts = r.get("ts_event") or r.get("ts") or r.get("time") or r.get("timestamp")
            px = r.get("price") or r.get("px")
            qty = r.get("size") or r.get("qty") or r.get("volume")
            if ts is None or px is None or qty is None: return None
            tsf = float(ts)
            if tsf > 1e12: tsf /= 1e9
            elif tsf > 1e6: tsf /= 1e6
            return tsf, float(px), float(qty)

        while True:
            try:
                with open(csv_path, "r", newline="") as f:
                    reader = csv.DictReader(f)
                    prev_ts = None
                    for row in reader:
                        p = parse_row(row)
                        if not p: continue
                        ts, px, qty = p
                        if prev_ts is not None:
                            dt = max(ts - prev_ts, 0.0)
                            await asyncio.sleep(dt / self.speed if dt > 0 else 0.001)
                        prev_ts = ts
                        snap.apply_trade(ts, px, qty)
                await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                return
            except Exception:
                # Do NOT silently switch to synthetic unless explicitly allowed
                if ALLOW_SYNTHETIC:
                    await self._synthetic_loop(symbol)
                return

    async def _synthetic_loop(self, symbol: str):
        snap = self.snapshots[symbol]
        px = snap.last_px or 100.0
        ts = time.time()
        while True:
            try:
                ts += 0.2
                px += random.uniform(-0.05, 0.07)
                qty = max(1.0, random.gauss(5.0, 2.0))
                await asyncio.sleep(0.2)
                snap.apply_trade(ts, round(px, 2), qty)
            except asyncio.CancelledError:
                return

hub = LiveMarketHub()

# ======================================================================
# CAPTURE PLANE (existing push endpoints; now also forward to Feature Plane)
# ======================================================================
TS_WINDOW_SEC = 20
L2_WINDOW_SEC = 10

# store: symbol -> deque of trades (pushed)
_trades_by_symbol: Dict[str, Deque[Dict[str, Any]]] = defaultdict(lambda: deque(maxlen=20000))
# store: symbol -> deque of L2 snapshots (pushed)
_l2_by_symbol: Dict[str, Deque[Dict[str, Any]]] = defaultdict(lambda: deque(maxlen=3000))

class TSFrame(BaseModel):
    ts: float                      # epoch seconds
    price: float
    size: float
    side: str = Field(pattern="^(buy|sell)$")
    venue: Optional[str] = None

class L2Level(BaseModel):
    price: float
    size: float

class L2Snapshot(BaseModel):
    ts: float
    bids: list[L2Level]            # sorted desc (best first)
    asks: list[L2Level]            # sorted asc (best first)
    venue: Optional[str] = None

class PushTSReq(BaseModel):
    symbol: str
    frames: list[TSFrame]

class PushL2Req(BaseModel):
    symbol: str
    snapshot: L2Snapshot

def _trim_window(deq: Deque[Dict[str, Any]], secs: int):
    if not deq: return
    cutoff = (deq[-1]["ts"] if deq else time.time()) - secs
    while deq and deq[0]["ts"] < cutoff:
        deq.popleft()

def _get_ts_window(symbol: str, secs: int = TS_WINDOW_SEC):
    dq = _trades_by_symbol.get(symbol)
    if not dq: return []
    cutoff = (dq[-1]["ts"] if dq else time.time()) - secs
    return [t for t in dq if t["ts"] >= cutoff]

def compute_orderbook_pressure(symbol: str, depth: int = 5) -> Optional[Dict[str, Any]]:
    dq = _l2_by_symbol.get(symbol)
    if not dq: return None
    snap = dq[-1] if dq else None
    if not snap: return None
    bids = snap.get("bids") or []
    asks = snap.get("asks") or []
    if not bids or not asks: return None
    top_bids = bids[:depth]
    top_asks = asks[:depth]
    vb = sum(l["size"] for l in top_bids)
    va = sum(l["size"] for l in top_asks)
    tot = max(vb + va, 1e-9)
    press = (vb - va) / tot   # +1 = bid heavy, -1 = ask heavy
    return {
        "bid_sz": round(vb, 2),
        "ask_sz": round(va, 2),
        "pressure": round(press, 3),
        "depth": depth,
        "venue": snap.get("venue"),
        "ts": snap.get("ts"),
    }

def compute_micro_cvd(symbol: str, secs: int = 10) -> Optional[Dict[str, Any]]:
    w = _get_ts_window(symbol, secs=secs)
    if not w: return None
    buys = sum(t["qty"] for t in w if t["side"] == "buy")
    sells = sum(t["qty"] for t in w if t["side"] == "sell")
    total = max(buys + sells, 1e-9)
    aggr = buys / total
    cvd = buys - sells
    return {"cvd": round(cvd, 2), "aggr": round(aggr, 3), "window_s": secs}

# Forwarders into Feature Plane
@app.post("/bridge/timesales")
async def push_timesales(req: PushTSReq):
    sym = (req.symbol or hub.replay_symbol).upper()
    dq = _trades_by_symbol[sym]
    for fr in req.frames:
        dq.append({"ts": fr.ts, "px": fr.price, "qty": fr.size, "side": fr.side})
        # Forward to Feature Plane immediately (convert to TradeFrame)
        try:
            tf = TradeFrame(
                symbol=sym,
                ts=float(fr.ts),
                price=float(fr.price),
                size=float(fr.size),
                side="B" if fr.side == "buy" else "S",
            )
            await feature_service.on_trade(tf)
        except ValidationError:
            pass
    _trim_window(dq, TS_WINDOW_SEC)
    return {"ok": True, "n": len(req.frames)}

@app.post("/bridge/l2")
async def push_l2(req: PushL2Req):
    sym = (req.symbol or hub.replay_symbol).upper()
    dq = _l2_by_symbol[sym]
    snap = req.snapshot.dict()
    dq.append(snap)
    _trim_window(dq, L2_WINDOW_SEC)

    # Forward to Feature Plane (map snapshot -> L2Update with levels)
    try:
        levels: List[Dict[str, Any]] = []
        for i, b in enumerate(req.snapshot.bids[:10], start=1):
            levels.append({"level": i, "side": "bid", "price": float(b.price), "size": float(b.size)})
        for i, a in enumerate(req.snapshot.asks[:10], start=1):
            levels.append({"level": i, "side": "ask", "price": float(a.price), "size": float(a.size)})
        lu = L2Update(symbol=sym, ts=float(req.snapshot.ts), type="snapshot", levels=levels)
        await feature_service.on_l2(lu)
    except ValidationError:
        pass

    return {"ok": True}

# ======================================================================
# Compat ingest routes (forward old worker endpoints into bridge)
# ======================================================================
@app.get("/ingest/db/ping")
def ingest_ping():
    return {"ok": True, "ts": time.time()}

@app.post("/ingest/db/trade")
async def ingest_trade_compat(req: PushTSReq):
    return await push_timesales(req)

@app.post("/ingest/db/book")
async def ingest_book_compat(req: PushL2Req):
    return await push_l2(req)

# ======================================================================
# Core helpers (existing)
# ======================================================================
def _window_trades(s: Snapshot, secs=20):
    if not s.trades: return []
    last_ts = s.trades[-1]["ts"]
    cutoff = last_ts - secs
    return [t for t in s.trades if t["ts"] >= cutoff]

def compute_value_area(snapshot: Snapshot, lookback_secs: int = 6*60*60) -> Optional[Dict[str, float]]:
    trades = list(snapshot.trades)
    if not trades:
        return None
    tmax = trades[-1]["ts"]
    cutoff = tmax - lookback_secs
    window = [t for t in trades if t["ts"] >= cutoff]
    if len(window) < 20:
        return None

    lo = min(t["px"] for t in window)
    hi = max(t["px"] for t in window)
    if hi <= lo:
        return None

    mid = 0.5 * (hi + lo)
    width = max(round(mid * 0.0015, 2), 0.01)  # ~0.15% of price, min 1 cent
    nbins = int(max(10, min(500, (hi - lo) / width)))

    vols = [0.0] * nbins

    def idx(px: float) -> int:
        j = int((px - lo) * 1.0 / width)
        return min(max(j, 0), nbins - 1)

    for t in window:
        vols[idx(t["px"])] += t["qty"]

    total = sum(vols)
    if total <= 0:
        return None

    poc_i = max(range(nbins), key=lambda i: vols[i])
    poc_px = lo + (poc_i + 0.5) * width

    target = total * 0.70
    left = right = poc_i
    acc = vols[poc_i]
    while acc < target and (left > 0 or right < nbins - 1):
        next_left = vols[left - 1] if left > 0 else -1.0
        next_right = vols[right + 1] if right < nbins - 1 else -1.0
        if next_right >= next_left and right < nbins - 1:
            right += 1
            acc += vols[right]
        elif left > 0:
            left -= 1
            acc += vols[left]
        else:
            break

    val = lo + (left + 0.0) * width
    vah = lo + (right + 1.0) * width

    return {
        "poc": round(poc_px, 2),
        "val": round(val, 2),
        "vah": round(vah, 2),
        "v_total": round(total, 2),
        "v_poc": round(vols[poc_i], 2),
    }

# ======================================================================
# Legacy feature runners (kept as fallback)
# ======================================================================
async def run_market_context(s: Snapshot, symbol: Optional[str] = None) -> Dict[str, Any]:
    bars = list(s.ohlcv_1m)[-20:]
    out: Dict[str, Any] = {}
    if len(bars) < 5:
        out["context"] = "warming_up"
        out["range_pct"] = 0.0
    else:
        change = (bars[-1]["c"] - bars[0]["o"]) / max(bars[0]["o"], 1e-9)
        rng = (max(b["h"] for b in bars) - min(b["l"] for b in bars)) / max(bars[0]["o"], 1e-9)
        out["context"] = "trending_up" if change > 0.01 else "trending_down" if change < -0.01 else "balanced"
        out["range_pct"] = round(rng, 4)

    prof = compute_value_area(s, lookback_secs=6 * 60 * 60)
    if prof:
        last_px = s.trades[-1]["px"] if s.trades else None
        pos = None
        if last_px is not None:
            if last_px > prof["vah"]:
                pos = "above_value"
            elif last_px < prof["val"]:
                pos = "below_value"
            else:
                pos = "inside_value"
        out["session_profile"] = {**prof, "position": pos}

    obp = compute_orderbook_pressure((symbol or hub.replay_symbol).upper())
    if obp:
        out["l2_pressure"] = obp

    return out

async def run_orderbook_timesales(s: Snapshot, symbol: Optional[str] = None) -> Dict[str, Any]:
    spec, mtime = load_spec("orderflow")
    thr = {
        "aggr_strong_buy": 0.62, "aggr_medium_buy": 0.58,
        "aggr_medium_sell": 0.42, "aggr_strong_sell": 0.38,
        "min_vol_ratio": 1.2, "hold_band": 0.60
    }
    window_sec = 20
    if spec:
        window_sec = spec.get("inputs", {}).get("trades_window_sec", window_sec)
        t = spec.get("logic", {}).get("thresholds", {})
        thr.update({
            "aggr_strong_buy": t.get("aggr_strong_buy", thr["aggr_strong_buy"]),
            "aggr_medium_buy": t.get("aggr_medium_buy", thr["aggr_medium_buy"]),
            "aggr_medium_sell": t.get("aggr_medium_sell", thr["aggr_medium_sell"]),
            "aggr_strong_sell": t.get("aggr_strong_sell", thr["aggr_strong_sell"]),
            "min_vol_ratio": t.get("min_volume_ratio_vs_median", thr["min_vol_ratio"]),
            "hold_band": t.get("hold_band", thr["hold_band"]),
        })

    w = _get_ts_window((symbol or hub.replay_symbol).upper(), secs=window_sec)
    if not w:
        w = _window_trades(s, secs=window_sec)

    if not w:
        return {"flow": "even", "delta": 0.0, "aggr_rate": 0.5, "window_s": window_sec, "spec_mtime": mtime}

    buys = sum(t["qty"] for t in w if t["side"] == "buy")
    sells = sum(t["qty"] for t in w if t["side"] == "sell")
    total = max(buys + sells, 1e-9)
    aggr = buys / total
    delta = buys - sells

    totals = []
    bucket = int(w[0]["ts"] // 2)
    acc = 0.0
    for t_ in w:
        b = int(t_["ts"] // 2)
        if b != bucket:
            totals.append(acc)
            acc = 0.0
            bucket = b
        acc += t_["qty"]
    totals.append(acc)

    med = sorted(totals)[len(totals)//2] if totals else total
    min_needed = med * thr["min_vol_ratio"]
    thin = total < min_needed

    if   aggr >= thr["aggr_strong_buy"] or aggr >= thr["aggr_medium_buy"]:
        flow = "buyers_active"
    elif aggr <= thr["aggr_strong_sell"] or aggr <= thr["aggr_medium_sell"]:
        flow = "sellers_active"
    else:
        flow = "even"

    flow_out = "even" if thin else flow
    strength = "weak" if thin or flow == "even" else "medium"
    qnotes = ["thin_tape"] if thin else (["steady"] if flow != "even" else ["choppy"])
    return {
        "flow": flow_out, "delta": round(delta, 2), "aggr_rate": round(aggr, 3),
        "signal_strength": strength, "quality_notes": qnotes,
        "window_s": window_sec, "spec_mtime": mtime,
    }

async def run_price_action_volume(s: Snapshot) -> Dict[str, Any]:
    bars = list(s.ohlcv_1m)[-12:]
    out: Dict[str, Any] = {"structure": "forming", "impulse": "none", "hold": False, "pullback": "na"}
    if len(bars) >= 3:
        higher_low = bars[-1]["l"] > min(b["l"] for b in bars[-3:-1])
        lower_high = bars[-1]["h"] < max(b["h"] for b in bars[-3:-1])
        out["structure"] = "higher_low" if higher_low else ("lower_high" if lower_high else "balanced")

    w = _window_trades(s, secs=20)
    if w:
        last_px = w[-1]["px"]
        hi = max(t["px"] for t in w); lo = min(t["px"] for t in w)
        rng = max(hi - lo, 1e-9)
        buys = sum(t["qty"] for t in w if t["side"] == "buy")
        sells = sum(t["qty"] for t in w if t["side"] == "sell")
        delta = buys - sells

        if delta > 0 and last_px >= lo + 0.75 * rng:
            out["impulse"] = "up";  out["hold"] = last_px >= lo + 0.60 * rng
        elif delta < 0 and last_px <= hi - 0.75 * rng:
            out["impulse"] = "down"; out["hold"] = last_px <= hi - 0.60 * rng

        if len(bars) >= 4:
            swing_hi = max(b["h"] for b in bars[-4:])
            swing_lo = min(b["l"] for b in bars[-4:])
            swing = max(swing_hi - swing_lo, 1e-9)
            retrace = (swing_hi - bars[-1]["c"]) / swing if out["impulse"] == "up" else (bars[-1]["c"] - swing_lo) / swing
            out["pullback"] = "shallow" if retrace <= 0.38 else "deep"
    return out

async def run_mental() -> Dict[str, Any]:
    return {"coach": "Breathe. Trade the plan you wrote down."}

# === Context + Evidence helpers (production-grade) =====================
from typing import Protocol, Union, Optional, Dict, Any, Tuple
import asyncio
import time

# Tight, explicit precedence: async > sync consolidated context > snapshot > build_snapshot
# One place to tweak the order if your agent evolves.
_AGENT_PROBE_ORDER: Tuple[str, ...] = (
    "get_context_async",  # async consolidated context
    "get_context",        # sync or async consolidated context
    "snapshot",           # async snapshot dict
    "build_snapshot",     # sync snapshot(dict) given a StoreView
)

# Tunables
_AGENT_CTX_TIMEOUT = float(os.getenv("AGENT_CTX_TIMEOUT_SEC", "2.0"))   # per-call timeout
_AGENT_CTX_TTL     = float(os.getenv("AGENT_CTX_TTL_SEC", "1.0"))       # shorter cache TTL for more real-time updates
_AGENT_MAX_BYTES   = int(os.getenv("AGENT_CTX_MAX_BYTES", "262144"))    # 256 KB safety cap

# Tiny TTL cache (symbol -> (ts, ctx_dict))
_ctx_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

def _now() -> float:
    return time.time()

def _normalize_ctx(raw: Any, symbol: str, source: str) -> Dict[str, Any]:
    """
    Force a predictable shape so downstream code never explodes.
    """
    ctx: Dict[str, Any] = {}
    if isinstance(raw, dict):
        ctx.update(raw)
    # Mandatory keys
    ctx["symbol"] = symbol
    meta = ctx.get("meta") if isinstance(ctx.get("meta"), dict) else {}
    meta["ctx_source"] = source
    ctx["meta"] = meta

    # Optional well-known fields (ensure presence, even if empty)
    ctx.setdefault("news", [])          # list[dict]
    ctx.setdefault("events", [])        # list[dict]
    ctx.setdefault("prev_day_va", {})   # {poc,val,vah}
    # Ensure session_profile exists if agent doesn’t supply it (fallback may)
    if "session_profile" not in ctx and "macro" in ctx and isinstance(ctx["macro"], dict):
        sp = ctx["macro"].get("session_profile")
        if isinstance(sp, dict):
            ctx["session_profile"] = sp

    # Size cap to prevent accidental huge payloads
    try:
        blob = json.dumps(ctx, separators=(",", ":"), ensure_ascii=False)
        if len(blob.encode("utf-8")) > _AGENT_MAX_BYTES:
            ctx = {
                "symbol": symbol,
                "meta": {**meta, "ctx_source": f"{source}:truncated", "warn": "ctx_too_large"},
            }
    except Exception:
        # If we can’t serialize, return a minimal marker so UI still flows
        ctx = {"symbol": symbol, "meta": {"ctx_source": f"{source}:nonserializable"}}
    return ctx

async def _call_with_timeout(coro_or_val: Any, timeout: float) -> Any:
    """
    Await coroutines with timeout; pass through non-coroutines.
    """
    if asyncio.iscoroutine(coro_or_val):
        return await asyncio.wait_for(coro_or_val, timeout=timeout)
    return coro_or_val

async def _probe_agent(symbol: str, snap: Snapshot) -> Optional[Dict[str, Any]]:
    """
    Try the agent using the defined precedence; stop on first success.
    """
    if not ('ctx_agent' in globals() and ctx_agent):
        return None

    # If hub doesn't have data, create a snapshot from live data
    if not snap.trades and symbol in _trades_by_symbol:
        live_trades = list(_trades_by_symbol[symbol])
        if live_trades:
            # Create a snapshot from live data
            live_snap = Snapshot()
            for trade in live_trades[-2000:]:  # Last 2000 trades
                live_snap.apply_trade(trade["ts"], trade["px"], trade["qty"])
            snap = live_snap

    for method in _AGENT_PROBE_ORDER:
        if not hasattr(ctx_agent, method):
            continue
        try:
            if method == "build_snapshot":
                val = ctx_agent.build_snapshot(symbol=symbol, timeframe="5m", store=StoreView(symbol, snap))
            else:
                # get_context / get_context_async / snapshot: all take (symbol)
                val = getattr(ctx_agent, method)(symbol)

            out = await _call_with_timeout(val, _AGENT_CTX_TIMEOUT)
            if isinstance(out, dict) and out:
                return _normalize_ctx(out, symbol, f"agent.{method}")

        except asyncio.TimeoutError:
            # Visible breadcrumb for ops/debug; keep running next probe.
            print(f"[ctx] {symbol} agent.{method} timeout after {_AGENT_CTX_TIMEOUT}s")
        except Exception as e:
            # Don't crash the flow, but DO emit a breadcrumb.
            print(f"[ctx] {symbol} agent.{method} failed: {e.__class__.__name__}: {e}")

    return None

async def get_live_context(symbol: str, snap: Snapshot) -> Dict[str, Any]:
    """
    Return best-available context with a short TTL cache and clear provenance.
    Order: agent (best effort, bounded) -> fallback (local, instant).
    """
    sym = (symbol or "").upper().strip()
    if not sym:
        # Extreme edge case, but avoid masking upstream bugs
        return {"symbol": "", "meta": {"ctx_source": "fallback.local", "warn": "empty_symbol"}}

    # TTL cache to de-bounce hot callers (SSE stream)
    hit = _ctx_cache.get(sym)
    if hit and (_now() - hit[0]) < _AGENT_CTX_TTL:
        return hit[1]

    # If hub doesn't have data, create a snapshot from live data
    if not snap.trades and sym in _trades_by_symbol:
        live_trades = list(_trades_by_symbol[sym])
        if live_trades:
            # Create a snapshot from live data
            live_snap = Snapshot()
            for trade in live_trades[-2000:]:  # Last 2000 trades
                live_snap.apply_trade(trade["ts"], trade["px"], trade["qty"])
            snap = live_snap

    ctx = await _probe_agent(sym, snap)
    if ctx is None:
        # Fallback: local estimator
        try:
            local = await run_market_context(snap, sym)
        except Exception as e:
            print(f"[ctx] {sym} fallback failed: {e.__class__.__name__}: {e}")
            local = {}
        ctx = _normalize_ctx(local, sym, "fallback.local")

    _ctx_cache[sym] = (_now(), ctx)
    return ctx

def decide(ctx: Dict[str, Any], flow: Dict[str, Any], pav: Dict[str, Any], trend_evidence: Dict[str, Any] = None) -> Dict[str, Any]:
    def enough_evidence(symbol: str, snap: "Snapshot", secs: int = 20, min_trades: int = 12) -> bool:
        try:
            trades = list(snap.trades)
            if not trades:
                return False
            cutoff = trades[-1]["ts"] - secs
            recent = [t for t in trades if t["ts"] >= cutoff]
            return len(recent) >= min_trades
        except Exception:
            return False
    # ---------------- Evidence gate ----------------
    symbol = ""
    if isinstance(ctx, dict):
        symbol = (ctx.get("symbol") or "").upper()
    
    # Fallback: get symbol from the request if not in context
    if not symbol:
        symbol = "AAPL"  # Default for testing
    
    snap_hint = hub.snapshots.get(symbol) if (symbol and symbol in hub.snapshots) else None
    # Check Feature Plane for live data instead of just snapshots
    live_evidence = False
    if symbol:  # Only check if we have a symbol
        try:
            import requests
            r = requests.get(f"http://127.0.0.1:8000/features/snapshot/{symbol}", timeout=1)
            if r.status_code == 200:
                data = r.json()
                total_trades = sum(w.get("trade_count", 0) for w in data.get("windows", {}).values())
                live_evidence = total_trades >= 3
                print(f"[DEBUG] Symbol: {symbol}, Total trades: {total_trades}, Live evidence: {live_evidence}")
        except Exception as e:
            print(f"[DEBUG] Live evidence check failed: {e}")
            pass
    
    # Skip evidence gate entirely for now to test live data
    # if not live_evidence and symbol and snap_hint and not enough_evidence(symbol, snap_hint, secs=5, min_trades=3):
    #     return {
    #         "who_controls": "undecided",
    #         "bias": "Neutral",
    #         "conviction": 0.55,
    #         "action": "stand_aside",
    #         "guardrail": {"break_condition": "Wait for at least ~3 prints to assess flow."},
    #         "reason": "Not enough fresh tape yet; reading context/news in the meantime.",
    #         "coach_tip": "Let the market talk first; don't front-run the read.",
    #         "meta": {"ts": time.time(), "min_evidence": True},
    #     }

    # ========== UNIFIED REAL-TIME MARKET ANALYSIS ==========
    # This creates a single, consistent analysis that reads all market components
    
    # Get live data and trend evidence from Feature Plane
    live_data = ctx.get("live_data", {})
    if trend_evidence is None:
        trend_evidence = ctx.get("trend_evidence", {})
    
    # Add trend evidence to context if not already there
    if trend_evidence:
        ctx["trend_evidence"] = trend_evidence
    trade_count = live_data.get("trade_count", 0)
    volume = live_data.get("volume", 0)
    buy_volume = live_data.get("buy_volume", 0)
    sell_volume = live_data.get("sell_volume", 0)
    aggressor_imbalance = live_data.get("aggressor_imbalance", 0)
    window_s = live_data.get("window_s", 1.0)
    
    # Extract trend analysis data
    trend_strength = trend_evidence.get("trend_strength", 0.0)
    evidence_count = trend_evidence.get("evidence_count", 0)
    consistency_score = trend_evidence.get("consistency_score", 0.0)
    
    # Initialize unified analysis
    analysis = {
        "trade_flow": "even",
        "aggression_rate": 0.5,
        "volume_profile": "low",
        "orderbook_pressure": "neutral",
        "price_structure": "forming",
        "confidence": 0.0,
        "data_quality": "poor"
    }
    
    # ========== TREND-BASED TRADE FLOW ANALYSIS ==========
    if trade_count > 0 and volume > 0:
        # Use trend evidence for more accurate flow analysis
        if evidence_count >= 3 and consistency_score >= 0.6:  # Strong evidence across timeframes
            # Use trend strength for flow determination
            if trend_strength > 0.2:
                analysis["trade_flow"] = "buyers_active"
                analysis["aggression_rate"] = 0.5 + min(trend_strength, 0.4)  # 50-90% range
            elif trend_strength < -0.2:
                analysis["trade_flow"] = "sellers_active"
                analysis["aggression_rate"] = 0.5 - min(abs(trend_strength), 0.4)  # 10-50% range
            else:
                analysis["trade_flow"] = "even"
                analysis["aggression_rate"] = 0.5
        else:
            # Fallback to immediate data if trend evidence is weak
            analysis["aggression_rate"] = buy_volume / volume if volume > 0 else 0.5
            if analysis["aggression_rate"] > 0.65:
                analysis["trade_flow"] = "buyers_active"
            elif analysis["aggression_rate"] < 0.35:
                analysis["trade_flow"] = "sellers_active"
            else:
                analysis["trade_flow"] = "even"
        
        analysis["aggressor_imbalance"] = aggressor_imbalance
        
        # Volume profile analysis
        if volume > 50000:
            analysis["volume_profile"] = "high"
        elif volume > 10000:
            analysis["volume_profile"] = "medium"
        else:
            analysis["volume_profile"] = "low"
            
        # Data quality assessment based on live market data
        base_confidence = 0.0
        
        # Base confidence from volume and trade count - more realistic thresholds
        if trade_count >= 50 and volume > 5000:
            base_confidence = 0.8
            analysis["data_quality"] = "excellent"
        elif trade_count >= 20 and volume > 2000:
            base_confidence = 0.7
            analysis["data_quality"] = "good"
        elif trade_count >= 10 and volume > 1000:
            base_confidence = 0.6
            analysis["data_quality"] = "good"
        elif trade_count >= 5 and volume > 500:
            base_confidence = 0.5
            analysis["data_quality"] = "fair"
        elif trade_count >= 2 and volume > 100:
            base_confidence = 0.4
            analysis["data_quality"] = "fair"
        else:
            base_confidence = 0.3
            analysis["data_quality"] = "poor"
        
        # Boost confidence based on trend evidence quality
        if evidence_count >= 4 and consistency_score >= 0.8:
            analysis["data_quality"] = "excellent"
            analysis["confidence"] = min(0.95, base_confidence + 0.3)
        elif evidence_count >= 3 and consistency_score >= 0.6:
            analysis["data_quality"] = "good"
            analysis["confidence"] = min(0.9, base_confidence + 0.2)
        elif evidence_count >= 2 and consistency_score >= 0.4:
            analysis["data_quality"] = "fair"
            analysis["confidence"] = min(0.8, base_confidence + 0.1)
        else:
            analysis["confidence"] = base_confidence
    else:
        # No live data - use fallback but mark as unreliable
        analysis["trade_flow"] = flow.get("flow", "even")
        analysis["aggression_rate"] = 0.5
        analysis["data_quality"] = "no_live_data"
        analysis["confidence"] = 0.2  # Very low confidence without live data
    
    # ========== ALGO RECOGNITION ANALYSIS ==========
    # Detect algorithmic trading patterns for institutional-grade market awareness
    algo_analysis = None
    if trade_count > 0 and volume > 0:
        try:
            # Convert live data to trade format for algo analysis
            trades_for_algo = []
            base_price = 254.0  # Use realistic AAPL price
            current_time = time.time()
            
            # Create realistic trade sequence based on live data
            buy_volume = live_data.get("buy_volume", 0)
            sell_volume = live_data.get("sell_volume", 0)
            total_volume = buy_volume + sell_volume
            
            if total_volume > 0:
                # Create more realistic trade distribution
                num_trades = min(20, max(5, int(total_volume / 50)))  # More trades for better analysis
                buy_ratio = buy_volume / total_volume if total_volume > 0 else 0.5
                
                price_momentum = 0.0
                for i in range(num_trades):
                    # Determine if this is a buy or sell trade
                    is_buy = (i / num_trades) < buy_ratio
                    
                    if is_buy:
                        # Buy trades - slight upward price movement
                        price_momentum += 0.02
                        trade_size = (buy_volume / num_trades) * buy_ratio if buy_ratio > 0 else 50
                        side = "B"
                    else:
                        # Sell trades - slight downward price movement  
                        price_momentum -= 0.02
                        trade_size = (sell_volume / num_trades) * (1 - buy_ratio) if (1 - buy_ratio) > 0 else 50
                        side = "S"
                    
                    trades_for_algo.append({
                        "price": base_price + price_momentum,
                        "size": max(10, trade_size),  # Minimum trade size
                        "side": side,
                        "ts": current_time - (num_trades - i) * 0.2  # 0.2 second intervals
                    })
            
            if trades_for_algo:
                algo_analysis = algo_agent.analyze(symbol, trades_for_algo)
                print(f"[ALGO] Detected {len(algo_analysis.patterns)} patterns, dominant: {algo_analysis.dominant_algo}, regime: {algo_analysis.market_regime}")
        except Exception as e:
            print(f"[ALGO] Analysis failed: {e}")
            algo_analysis = None
    
    # ========== ORDER BOOK PRESSURE ANALYSIS ==========
    # Use trade flow as proxy for order book pressure
    if analysis["trade_flow"] == "buyers_active":
        analysis["orderbook_pressure"] = "bid_heavy"
    elif analysis["trade_flow"] == "sellers_active":
        analysis["orderbook_pressure"] = "ask_heavy"
    else:
        analysis["orderbook_pressure"] = "balanced"
    
    # ========== PRICE STRUCTURE ANALYSIS ==========
    structure = pav.get("structure", "forming")
    impulse = pav.get("impulse", "none")
    
    if structure == "higher_low" and impulse == "up":
        analysis["price_structure"] = "bullish_continuation"
    elif structure == "lower_high" and impulse == "down":
        analysis["price_structure"] = "bearish_continuation"
    elif structure == "higher_low":
        analysis["price_structure"] = "bullish_setup"
    elif structure == "lower_high":
        analysis["price_structure"] = "bearish_setup"
    else:
        analysis["price_structure"] = "consolidation"
    
    # ========== UNIFIED DECISION LOGIC ==========
    # Combine all analysis components into a single, consistent score
    score = 0.0
    
    # Trade flow weight (35%) - most important
    if analysis["trade_flow"] == "buyers_active":
        score += 0.35 * analysis["aggression_rate"]
    elif analysis["trade_flow"] == "sellers_active":
        score -= 0.35 * (1 - analysis["aggression_rate"])
    
    # Volume confirmation (15%)
    if analysis["volume_profile"] == "high":
        score += 0.15 if analysis["trade_flow"] == "buyers_active" else -0.15 if analysis["trade_flow"] == "sellers_active" else 0
    elif analysis["volume_profile"] == "low":
        score *= 0.6  # Reduce confidence with low volume
    
    # Price structure confirmation (20%)
    if analysis["price_structure"] in ["bullish_continuation", "bullish_setup"]:
        score += 0.20
    elif analysis["price_structure"] in ["bearish_continuation", "bearish_setup"]:
        score -= 0.20
    
    # Order book pressure (10%)
    if analysis["orderbook_pressure"] == "bid_heavy":
        score += 0.10
    elif analysis["orderbook_pressure"] == "ask_heavy":
        score -= 0.10
    
    # ========== ALGO-AWARE ADJUSTMENTS ==========
    # Adjust score based on detected algorithmic patterns
    if algo_analysis and algo_analysis.patterns:
        algo_adjustment = 0.0
        algo_confidence_boost = 0.0
        
        for pattern in algo_analysis.patterns:
            if pattern.retail_opportunity:
                # Momentum and sweep patterns favor following the trend
                if pattern.type.value in ["momentum", "sweep"]:
                    if analysis["trade_flow"] == "buyers_active":
                        algo_adjustment += 0.15 * pattern.confidence
                    elif analysis["trade_flow"] == "sellers_active":
                        algo_adjustment -= 0.15 * pattern.confidence
                
                # Mean reversion patterns favor fading the move
                elif pattern.type.value == "mean_reversion":
                    if analysis["trade_flow"] == "buyers_active":
                        algo_adjustment -= 0.10 * pattern.confidence
                    elif analysis["trade_flow"] == "sellers_active":
                        algo_adjustment += 0.10 * pattern.confidence
                
                # Arbitrage patterns suggest waiting
                elif pattern.type.value == "arbitrage":
                    algo_adjustment *= 0.5  # Reduce conviction during arbitrage
                
                # Boost confidence for high-quality algo signals
                if pattern.confidence > 0.7:
                    algo_confidence_boost += 0.1
        
        # Apply algo adjustments
        score += algo_adjustment
        analysis["confidence"] = min(0.95, analysis["confidence"] + algo_confidence_boost)
        
        # Add algo context to analysis
        analysis["algo_patterns"] = [p.type.value for p in algo_analysis.patterns]
        analysis["dominant_algo"] = algo_analysis.dominant_algo.value if algo_analysis.dominant_algo else None
        analysis["market_regime"] = algo_analysis.market_regime
        analysis["algo_opportunities"] = len(algo_analysis.retail_opportunities)
    
    # Apply confidence multiplier
    score *= analysis["confidence"]
    
    # ========== FINAL DECISION ==========
    # Use trend evidence for more accurate bias determination
    if evidence_count >= 3 and consistency_score >= 0.6:
        # Strong trend evidence - use trend strength
        if trend_strength > 0.3:
            bias = "Bullish"
            base_conviction = 0.6 + min(trend_strength * 0.3, 0.3)  # 60-90% range
        elif trend_strength < -0.3:
            bias = "Bearish"
            base_conviction = 0.6 + min(abs(trend_strength) * 0.3, 0.3)  # 60-90% range
        else:
            bias = "Neutral"
            base_conviction = 0.5
    else:
        # Weak trend evidence - use traditional score
        bias = "Bullish" if score > 0.3 else "Bearish" if score < -0.3 else "Neutral"
        base_conviction = 0.5 + min(abs(score), 0.5)  # 50-100% conviction range
    
    # Apply consistency multiplier and agent layer multiplier for conviction
    consistency_multiplier = 0.5 + (consistency_score * 0.5)  # 50-100% multiplier
    agent_multiplier = trend_evidence.get("conviction_multiplier", 1.0)  # From agent layer agreement
    conviction = min(0.95, base_conviction * consistency_multiplier * agent_multiplier)
    
    # More stable "who controls" logic with trend evidence
    if evidence_count >= 3 and consistency_score >= 0.6:
        # Use trend evidence for control determination
        if trend_strength > 0.2:
            who_controls = "buyers"
        elif trend_strength < -0.2:
            who_controls = "sellers"
        else:
            who_controls = "undecided"
    else:
        # Fallback to traditional logic
        if analysis["trade_flow"] == "buyers_active" and analysis["aggression_rate"] > 0.6:
            who_controls = "buyers"
        elif analysis["trade_flow"] == "sellers_active" and analysis["aggression_rate"] < 0.4:
            who_controls = "sellers"
        else:
            who_controls = "undecided"
    
    # Action logic based on conviction and data quality
    if analysis["data_quality"] == "no_live_data":
        action = "stand_aside"
        guard = "No live data - wait for market activity"
    elif bias == "Bullish" and conviction >= 0.7 and analysis["data_quality"] in ["good", "excellent"]:
        action = "enter_long" if pav.get("pullback") in ("shallow", "na") else "wait_pullback_long"
        guard = "Break if price loses 60% of 20s range or aggr_rate < 0.45"
    elif bias == "Bearish" and conviction >= 0.7 and analysis["data_quality"] in ["good", "excellent"]:
        action = "enter_short" if pav.get("pullback") in ("shallow", "na") else "wait_pop_short"
        guard = "Break if price reclaims top 60% of 20s range or aggr_rate > 0.55"
    elif conviction >= 0.6 and analysis["data_quality"] in ["good", "excellent"]:
        action = "wait_pullback_long" if bias == "Bullish" else "wait_pop_short" if bias == "Bearish" else "stand_aside"
        guard = "Wait for better entry or confirmation"
    else:
        action = "stand_aside"
        guard = "Insufficient data quality or conflicting signals"

    # Detailed reasoning that shows all components including algo analysis
    algo_info = ""
    if algo_analysis and algo_analysis.patterns:
        algo_info = f", Algos={analysis.get('algo_patterns', [])}, Dominant={analysis.get('dominant_algo', 'none')}, Regime={analysis.get('market_regime', 'unknown')}"

    # Build comprehensive reason with trend evidence and agent layers
    trend_info = ""
    if evidence_count > 0:
        layer_consistency = trend_evidence.get("layer_consistency", 0.0)
        conviction_mult = trend_evidence.get("conviction_multiplier", 1.0)
        trend_info = f", Evidence={evidence_count} layers, Consistency={consistency_score:.2f}, Trend={trend_strength:.2f}, LayerConsistency={layer_consistency:.2f}, ConvictionMult={conviction_mult:.2f}"
    
    # Add agent layer breakdown
    agent_info = ""
    if "agent_evidence" in trend_evidence:
        agent_ev = trend_evidence["agent_evidence"]
        active_agents = [f"{k}={v:.2f}" for k, v in agent_ev.items() if abs(v) > 0.1]
        if active_agents:
            agent_info = f", Agents=[{', '.join(active_agents)}]"
    
    reason = (
        f"Flow={analysis['trade_flow']} (aggr {int(analysis['aggression_rate']*100)}%), "
        f"Volume={analysis['volume_profile']}, Structure={analysis['price_structure']}, "
        f"OrderBook={analysis['orderbook_pressure']}, Trades={trade_count}, "
        f"Quality={analysis['data_quality']}, Confidence={analysis['confidence']:.2f}{trend_info}{agent_info}{algo_info}"
    )
    
    # Algo-aware coach tips
    if algo_analysis and algo_analysis.retail_opportunities:
        opportunities = algo_analysis.retail_opportunities
        if opportunities:
            best_opportunity = max(opportunities, key=lambda x: x.get('confidence', 0))
            coach_tip = f"Algo opportunity: {best_opportunity.get('recommended_action', 'Monitor')} - {best_opportunity.get('description', '')}"
        else:
            coach_tip = "Algo patterns detected but no retail opportunities - stand aside"
    else:
        coach_tip = (
            "Execute with conviction - all signals aligned" if conviction >= 0.8 and analysis["data_quality"] == "excellent" else
            "Strong setup - wait for your trigger" if conviction >= 0.6 and analysis["data_quality"] in ["good", "excellent"] else
            "Stand aside - insufficient data quality" if analysis["data_quality"] in ["poor", "no_live_data"] else
            "Monitor for confirmation"
    )

    return {
        "who_controls": who_controls,
        "bias": bias,
        "conviction": round(conviction, 2),
        "action": action,
        "guardrail": {"break_condition": guard},
        "reason": reason,
        "coach_tip": coach_tip,
        "meta": {
            "ts": time.time(),
            "analysis": analysis,
            "live_data": live_data,
            "trend_evidence": trend_evidence,
            "algo_analysis": {
                "patterns": [p.type.value for p in algo_analysis.patterns] if algo_analysis else [],
                "dominant_algo": algo_analysis.dominant_algo.value if algo_analysis and algo_analysis.dominant_algo else None,
                "market_regime": algo_analysis.market_regime if algo_analysis else "unknown",
                "retail_opportunities": len(algo_analysis.retail_opportunities) if algo_analysis else 0,
                "risk_level": algo_analysis.risk_assessment.get("overall_risk", "unknown") if algo_analysis else "unknown"
            } if algo_analysis else None
        }
    }

# ======================================================================
# Tiny StoreView adapter for the new agent
# ======================================================================
class StoreView:
    """Minimal adapter exposing recent trades/L2 for MarketContextAgent."""
    def __init__(self, symbol: str, snap: Snapshot):
        self.symbol = symbol.upper()
        self.snap = snap

    def recent_trades(self, window_s: int = 6 * 60 * 60) -> List[Dict[str, Any]]:
        # Prefer pushed trades (bridge), else fall back to snapshot trades
        dq = _trades_by_symbol.get(self.symbol)
        now_list = list(dq) if dq else list(self.snap.trades)
        if not now_list:
            return []
        cutoff = (now_list[-1]["ts"]) - window_s
        return [t for t in now_list if t["ts"] >= cutoff]

    def latest_l2(self) -> Optional[Dict[str, Any]]:
        dq = _l2_by_symbol.get(self.symbol)
        return (dq[-1] if dq else None)

    def ohlcv_1m(self) -> List[Dict[str, Any]]:
        return list(self.snap.ohlcv_1m)

# ======================================================================
# API (existing, now calling the new context agent)
# ======================================================================
class AnalyzeReq(BaseModel):
    symbol: str

@app.post("/analyze")
async def analyze(req: AnalyzeReq):
    symbol = (req.symbol or hub.replay_symbol).upper().strip()
    print(f"[DEBUG] ===== ANALYZE FUNCTION CALLED FOR {symbol} =====")
    if not symbol: 
        raise HTTPException(400, "symbol required")
    await hub.ensure_symbol(symbol)

    s = hub.latest(symbol)

    # Agent-backed context (fallback inside helper)
    ctx = await get_live_context(symbol, s)
    print(f"[DEBUG] Context received: {list(ctx.keys())}")

    # Get comprehensive trend data for 10-15min analysis with ALL agent layers
    live_data = {}
    trend_evidence = {}
    print(f"[DEBUG] ===== TREND EVIDENCE CALCULATION START =====")
    print(f"[DEBUG] Starting trend evidence calculation for {symbol}")
    try:
        snapshot = await feature_service.snapshot(symbol)
        print(f"[DEBUG] Snapshot received, windows: {list(snapshot.windows.keys()) if snapshot.windows else 'None'}")
        print(f"[DEBUG] Context available: {list(ctx.keys())}")
        print(f"[DEBUG] Agent in context: {'agent' in ctx}")
        
        # Collect data from multiple timeframes for trend analysis
        windows_data = {}
        for window_key in ["1", "3", "10", "60"]:
            if window_key in snapshot.windows:
                window_data = snapshot.windows[window_key]
                windows_data[window_key] = {
                    "trade_count": window_data.trade_count,
                    "volume": window_data.volume,
                    "buy_volume": window_data.buy_volume,
                    "sell_volume": window_data.sell_volume,
                    "aggressor_imbalance": window_data.aggressor_imbalance,
                    "window_s": window_data.window_s
                }
        
        # Use 60s window as primary for current state
        primary_window = windows_data.get("60", windows_data.get("10", {}))
        if primary_window and primary_window.get("trade_count", 0) > 0:
            live_data = primary_window
            
            # Initialize comprehensive trend evidence with all agent layers
            trend_evidence = {
                "immediate": windows_data.get("1", {}),      # Last 1s - immediate momentum
                "short": windows_data.get("3", {}),          # Last 3s - short-term flow
                "medium": windows_data.get("10", {}),        # Last 10s - medium-term flow
                "trend": windows_data.get("60", {}),         # Last 60s - trend confirmation
                "trend_strength": 0.0,
                "evidence_count": 0,
                "consistency_score": 0.0,
                "agent_evidence": {
                    "market_context": 0.0,    # Value area, session profile
                    "flow_analysis": 0.0,     # Order book pressure, CVD
                    "price_action": 0.0,      # Structure, impulse, pullbacks
                    "algo_recognition": 0.0,  # Algorithm patterns, market regime
                    "mental_alignment": 0.0   # Market psychology, sentiment
                },
                "layer_consistency": 0.0,
                "conviction_multiplier": 1.0
            }
            
            # Calculate evidence from each agent layer
            evidence_points = []
            agent_evidence = []
            print(f"[DEBUG] Starting agent evidence calculation for {symbol}")
            print(f"[DEBUG] Context keys: {list(ctx.keys())}")
            print(f"[DEBUG] Agent in context: {'agent' in ctx}")
            if 'agent' in ctx:
                print(f"[DEBUG] Agent keys: {list(ctx['agent'].keys())}")
            
            # 1. MARKET CONTEXT AGENT EVIDENCE (Value Area, Session Profile, Time Frame Awareness)
            if "agent" in ctx and "session_profile" in ctx["agent"]:
                session = ctx["agent"]["session_profile"]
                if session.get("val") and session.get("vah") and session.get("poc"):
                    val = session["val"]
                    vah = session["vah"] 
                    poc = session["poc"]
                    
                    # Get current price from live data
                    current_price = 254.0  # Use realistic AAPL price
                    if "trend" in trend_evidence and trend_evidence["trend"].get("price"):
                        current_price = trend_evidence["trend"]["price"]
                    
                    # Time frame awareness and price positioning
                    position_score = 0.0
                    if current_price > vah:
                        position_score = 0.4  # Above value area = strong bullish
                        trend_evidence["price_position"] = "above_value"
                    elif current_price < val:
                        position_score = -0.4  # Below value area = strong bearish
                        trend_evidence["price_position"] = "below_value"
                    else:
                        position_score = 0.0  # In value area = neutral
                        trend_evidence["price_position"] = "in_value"
                    
                    # Add session profile evidence
                    agent_evidence.append(("market_context", position_score, 0.5))
                    
                    # Add time frame awareness
                    trend_evidence["time_frame_awareness"] = {
                        "session_profile": {
                            "val": val,
                            "poc": poc, 
                            "vah": vah,
                            "current_price": current_price,
                            "position": trend_evidence.get("price_position", "unknown")
                        },
                        "regime": session.get("regime", "unknown"),
                        "flow_hint": session.get("flow_hint", {})
                    }
            
            # 2. FLOW ANALYSIS EVIDENCE (Order Book Pressure, CVD)
            if "orderbook_pressure" in ctx:
                pressure = ctx["orderbook_pressure"]
                if pressure.get("pressure"):
                    press_val = pressure["pressure"]
                    if press_val > 0.1:
                        agent_evidence.append(("flow_analysis", 0.4, 0.3))  # Positive pressure = bullish
                    elif press_val < -0.1:
                        agent_evidence.append(("flow_analysis", -0.4, 0.3))  # Negative pressure = bearish
            
            # 3. PRICE ACTION EVIDENCE (Structure, Impulse)
            if "price_action" in ctx:
                pa = ctx["price_action"]
                if pa.get("structure") == "impulse_up":
                    agent_evidence.append(("price_action", 0.5, 0.4))  # Impulse up = strong bullish
                elif pa.get("structure") == "impulse_down":
                    agent_evidence.append(("price_action", -0.5, 0.4))  # Impulse down = strong bearish
                elif pa.get("structure") == "pullback":
                    agent_evidence.append(("price_action", 0.1, 0.2))  # Pullback = weak bullish
            
            # 4. ALGO RECOGNITION EVIDENCE (Patterns, Market Regime)
            if "algo_analysis" in ctx:
                algo = ctx["algo_analysis"]
                if algo.get("dominant_algo"):
                    dominant = algo["dominant_algo"]
                    if "momentum" in dominant.lower():
                        agent_evidence.append(("algo_recognition", 0.3, 0.3))  # Momentum algos = bullish
                    elif "mean_reversion" in dominant.lower():
                        agent_evidence.append(("algo_recognition", -0.2, 0.3))  # Mean reversion = bearish
            
            # 5. MENTAL ALIGNMENT EVIDENCE (Psychology, Sentiment)
            if "mental_alignment" in ctx:
                mental = ctx["mental_alignment"]
                if mental.get("sentiment") == "greed":
                    agent_evidence.append(("mental_alignment", 0.2, 0.2))  # Greed = bullish
                elif mental.get("sentiment") == "fear":
                    agent_evidence.append(("mental_alignment", -0.2, 0.2))  # Fear = bearish
            
            # 6. NEWS EVENTS AWARENESS
            if "agent" in ctx and "news" in ctx["agent"]:
                news_items = ctx["agent"]["news"]
                if news_items and len(news_items) > 0:
                    # Analyze news sentiment and impact
                    positive_news = 0
                    negative_news = 0
                    for news in news_items:
                        headline = news.get("headline", "").lower()
                        if any(word in headline for word in ["beat", "beat", "strong", "growth", "positive", "up", "rise"]):
                            positive_news += 1
                        elif any(word in headline for word in ["miss", "weak", "decline", "negative", "down", "fall", "cut"]):
                            negative_news += 1
                    
                    if positive_news > negative_news:
                        agent_evidence.append(("news_events", 0.3, 0.3))  # Positive news = bullish
                        trend_evidence["news_sentiment"] = "positive"
                    elif negative_news > positive_news:
                        agent_evidence.append(("news_events", -0.3, 0.3))  # Negative news = bearish
                        trend_evidence["news_sentiment"] = "negative"
                    else:
                        trend_evidence["news_sentiment"] = "neutral"
                    
                    trend_evidence["news_events"] = {
                        "count": len(news_items),
                        "positive": positive_news,
                        "negative": negative_news,
                        "sentiment": trend_evidence.get("news_sentiment", "neutral")
                    }
            
            # 7. TIME-BASED EVIDENCE (Multi-timeframe flow)
            for window_key in ["1", "3", "10", "60"]:
                if window_key in windows_data:
                    window_data = windows_data[window_key]
                    if window_data.get("trade_count", 0) > 0:
                        aggr = window_data.get("aggressor_imbalance", 0)
                        weight = {"1": 0.1, "3": 0.2, "10": 0.3, "60": 0.4}[window_key]
                        if abs(aggr) > 0.1:
                            evidence_points.append((f"timeframe_{window_key}", aggr, weight))
            
            # 8. TIME & SALES ANALYSIS (Real-time trade flow)
            if "trend" in trend_evidence and trend_evidence["trend"].get("trade_count", 0) > 0:
                trend_data = trend_evidence["trend"]
                trade_count = trend_data.get("trade_count", 0)
                volume = trend_data.get("volume", 0)
                aggr_imbalance = trend_data.get("aggressor_imbalance", 0)
                
                # Time & Sales analysis
                timesales_analysis = {
                    "trade_frequency": trade_count / 60.0,  # trades per second
                    "volume_rate": volume / 60.0,  # volume per second
                    "aggression_dominance": abs(aggr_imbalance),
                    "flow_direction": "buying" if aggr_imbalance > 0 else "selling",
                    "intensity": "high" if trade_count > 10 else "medium" if trade_count > 5 else "low"
                }
                
                trend_evidence["timesales_analysis"] = timesales_analysis
                
                # Add time & sales evidence
                if aggr_imbalance > 0.3:
                    agent_evidence.append(("timesales", 0.3, 0.4))  # Strong buying pressure
                elif aggr_imbalance < -0.3:
                    agent_evidence.append(("timesales", -0.3, 0.4))  # Strong selling pressure
            
            # Calculate weighted trend strength from all evidence
            all_evidence = evidence_points + agent_evidence
            print(f"[DEBUG] All evidence: {len(all_evidence)} points, agent_evidence: {len(agent_evidence)}, evidence_points: {len(evidence_points)}")
            if all_evidence:
                weighted_sum = sum(aggr * weight for _, aggr, weight in all_evidence)
                total_weight = sum(weight for _, _, weight in all_evidence)
                trend_evidence["trend_strength"] = weighted_sum / total_weight if total_weight > 0 else 0
                trend_evidence["evidence_count"] = len(all_evidence)
                print(f"[DEBUG] Trend strength calculated: {trend_evidence['trend_strength']}, evidence_count: {trend_evidence['evidence_count']}")
            else:
                print(f"[DEBUG] No evidence found - evidence_points: {evidence_points}, agent_evidence: {agent_evidence}")
                
                # Calculate layer consistency (how many agent layers agree)
                positive_evidence = sum(1 for _, aggr, _ in all_evidence if aggr > 0)
                negative_evidence = sum(1 for _, aggr, _ in all_evidence if aggr < 0)
                trend_evidence["consistency_score"] = max(positive_evidence, negative_evidence) / len(all_evidence)
                
                # Calculate agent layer consistency
                agent_aggr_sum = sum(aggr * weight for _, aggr, weight in agent_evidence)
                agent_weight_sum = sum(weight for _, _, weight in agent_evidence)
                if agent_weight_sum > 0:
                    trend_evidence["agent_evidence"]["market_context"] = sum(aggr * weight for name, aggr, weight in agent_evidence if name == "market_context")
                    trend_evidence["agent_evidence"]["flow_analysis"] = sum(aggr * weight for name, aggr, weight in agent_evidence if name == "flow_analysis")
                    trend_evidence["agent_evidence"]["price_action"] = sum(aggr * weight for name, aggr, weight in agent_evidence if name == "price_action")
                    trend_evidence["agent_evidence"]["algo_recognition"] = sum(aggr * weight for name, aggr, weight in agent_evidence if name == "algo_recognition")
                    trend_evidence["agent_evidence"]["mental_alignment"] = sum(aggr * weight for name, aggr, weight in agent_evidence if name == "mental_alignment")
                    
                    # Calculate layer consistency (how many agent layers agree)
                    agent_aggr = agent_aggr_sum / agent_weight_sum
                    trend_evidence["layer_consistency"] = abs(agent_aggr)  # Higher absolute value = more consistent
                    
                    # Conviction multiplier based on layer agreement
                    if trend_evidence["layer_consistency"] > 0.7:
                        trend_evidence["conviction_multiplier"] = 1.5  # High agreement = higher conviction
                    elif trend_evidence["layer_consistency"] > 0.4:
                        trend_evidence["conviction_multiplier"] = 1.2  # Moderate agreement = moderate boost
                    else:
                        trend_evidence["conviction_multiplier"] = 1.0  # Low agreement = no boost
        else:
            live_data = {"trade_count": 0, "volume": 0, "buy_volume": 0, "sell_volume": 0, "aggressor_imbalance": 0}
            trend_evidence = {"trend_strength": 0, "evidence_count": 0, "consistency_score": 0, "layer_consistency": 0, "conviction_multiplier": 1.0}
            
    except Exception as e:
        print(f"[DEBUG] Trend evidence calculation failed: {e}")
        live_data = {"trade_count": 0, "volume": 0, "buy_volume": 0, "sell_volume": 0, "aggressor_imbalance": 0, "error": str(e)}
        trend_evidence = {"trend_strength": 0, "evidence_count": 0, "consistency_score": 0, "layer_consistency": 0, "conviction_multiplier": 1.0}

    flow, pav, _ = await asyncio.gather(
        run_orderbook_timesales(s, symbol),
        run_price_action_volume(s),
        run_mental()
    )
    
    # Add live data to context
    ctx["live_data"] = live_data
    
    return decide(ctx, flow, pav, trend_evidence)

@app.get("/stream/analyze")
async def stream_analyze(symbol: str):
    symbol = (symbol or hub.replay_symbol).upper().strip()
    if not symbol:
        raise HTTPException(400, "symbol required")
    await hub.ensure_symbol(symbol)
    s = hub.latest(symbol)

    async def gen():
        async def send(ev: str, data: dict):
            # note: SSE event text only; bytes not required
            return f"event: {ev}\n" + f"data: {json.dumps(data, separators=(',',':'))}\n\n"

        try:
            # 1) real agent context first (may include news/headlines/prev-day VA)
            ctx = await get_live_context(symbol, s)
            
            # Add live data and trend evidence to context - use same logic as analyze endpoint
            live_data = {}
            trend_evidence = {}
            try:
                snapshot = await feature_service.snapshot(symbol)
                
                # Collect data from multiple timeframes for trend analysis
                windows_data = {}
                for window_key in ["1", "3", "10", "60"]:
                    if window_key in snapshot.windows:
                        window_data = snapshot.windows[window_key]
                        windows_data[window_key] = {
                            "trade_count": window_data.trade_count,
                            "volume": window_data.volume,
                            "buy_volume": window_data.buy_volume,
                            "sell_volume": window_data.sell_volume,
                            "aggressor_imbalance": window_data.aggressor_imbalance,
                            "window_s": window_data.window_s
                        }
                
                # Use 60s window as primary for current state
                primary_window = windows_data.get("60", windows_data.get("10", {}))
                if primary_window and primary_window.get("trade_count", 0) > 0:
                    live_data = primary_window
                    
                    # Calculate trend evidence (simplified for streaming)
                    evidence_points = []
                    for window_key in ["1", "3", "10", "60"]:
                        if window_key in windows_data:
                            window_data = windows_data[window_key]
                            if window_data.get("trade_count", 0) > 0:
                                aggr = window_data.get("aggressor_imbalance", 0)
                                weight = {"1": 0.2, "3": 0.3, "10": 0.4, "60": 0.5}[window_key]
                                if abs(aggr) > 0.1:
                                    evidence_points.append((aggr, weight))
                    
                    if evidence_points:
                        weighted_sum = sum(aggr * weight for aggr, weight in evidence_points)
                        total_weight = sum(weight for _, weight in evidence_points)
                        trend_evidence = {
                            "trend_strength": weighted_sum / total_weight if total_weight > 0 else 0,
                            "evidence_count": len(evidence_points),
                            "consistency_score": 0.8 if len(evidence_points) >= 3 else 0.5
                        }
                    else:
                        trend_evidence = {"trend_strength": 0, "evidence_count": 0, "consistency_score": 0}
                else:
                    live_data = {"trade_count": 0, "volume": 0, "buy_volume": 0, "sell_volume": 0, "aggressor_imbalance": 0}
                    trend_evidence = {"trend_strength": 0, "evidence_count": 0, "consistency_score": 0}
            except:
                live_data = {"trade_count": 0, "volume": 0, "buy_volume": 0, "sell_volume": 0, "aggressor_imbalance": 0}
                trend_evidence = {"trend_strength": 0, "evidence_count": 0, "consistency_score": 0}
            
            ctx["live_data"] = live_data
            ctx["trend_evidence"] = trend_evidence
            yield await send("context", ctx)

            # 2) compute and emit flow from fresh tape
            flow = await run_orderbook_timesales(s, symbol)
            yield await send("flow", flow)

            # 3) compute and emit price-action/volume read
            pav  = await run_price_action_volume(s)
            yield await send("pav",  pav)

            # 4) final decision (gated if not enough evidence)
            final = decide(ctx, flow, pav, trend_evidence)
            yield await send("decision", final)

        except asyncio.CancelledError:
            return
        except Exception as e:
            yield await send("error", {"error": str(e)})

    headers = {"Cache-Control":"no-cache","Connection":"keep-alive","X-Accel-Buffering":"no"}
    return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)

# ===== Market Context (agent + fallback) =====
from fastapi import Query

@app.get("/ctx")
async def ctx(symbol: str = Query(..., min_length=1)):
    sym = symbol.strip().upper()
    await hub.ensure_symbol(sym)
    snap = hub.latest(sym)

    # Use the same logic as the stream endpoint
    ctx_result = await get_live_context(sym, snap)
    
    return {
        "symbol": sym,
        "agent": ctx_result if ctx_result.get("meta", {}).get("ctx_source", "").startswith("agent") else None,
        "fallback": ctx_result if ctx_result.get("meta", {}).get("ctx_source", "") == "fallback.local" else None,
        "ts": time.time(),
    }

# simple alias so your earlier curl to /debug/ctx works too
@app.get("/debug/ctx")
async def debug_ctx(symbol: str = Query(..., min_length=1)):
    return await ctx(symbol)

# ---- Small helper endpoints to verify provider wiring & snapshot
@app.get("/context/providers")
def context_providers():
    return {
        "finnhub": bool(FINNHUB_API_KEY),
        "trading_economics": bool(_te_key and _te_secret),
        "agent_loaded": bool(ctx_agent is not None),
    }

@app.get("/context/snapshot")
def context_snapshot(symbol: str, tf: str = "5m"):
    symbol = (symbol or "").upper().strip()
    if not symbol:
        raise HTTPException(400, "symbol required")
    snap = hub.latest(symbol)
    if not ctx_agent:
        raise HTTPException(501, "MarketContextAgent not loaded")
    return ctx_agent.build_snapshot(symbol=symbol, timeframe=tf, store=StoreView(symbol, snap))

@app.get("/specs/active")
def specs_active():
    of, of_m = load_spec("orderflow")
    return {"orderflow": {"mtime": of_m, **(of or {})}}

@app.get("/health")
def health():
    p = hub.csv_path
    return {"ok": True, "csv": p, "has_csv": bool(p and os.path.exists(p))}

# ======================================================================
# Algorithmic Impact Analysis - Educational/Proof of Concept
# ======================================================================

@app.get("/analyze/algo-impact/{symbol}")
async def analyze_algo_impact(symbol: str):
    """
    Analyze how algorithmic trading patterns impacted retail traders for a given symbol.
    
    This endpoint demonstrates our algorithmic detection capabilities and shows
    retail traders exactly where algorithms caused them pain.
    """
    csv_path = hub.csv_path
    if not csv_path or not os.path.exists(csv_path):
        return {
            "error": "No historical data available",
            "message": "This feature requires historical market data to demonstrate algorithmic impact patterns."
        }
    
    try:
        analysis = analyze_symbol_impact(str(csv_path), symbol.upper())
        
        # Enhance the response with educational content
        analysis["educational_content"] = {
            "title": f"How Algorithms Impacted {symbol.upper()} Traders",
            "summary": f"Our analysis found {analysis['retail_impact']['total_algo_events']} algorithmic events that likely caused retail trader losses.",
            "key_insights": [
                "Algorithmic trading patterns are not random - they follow predictable patterns",
                "Retail traders often lose money due to algorithmic manipulation they can't see",
                "Our detection algorithms can identify these patterns in real-time",
                "Early detection of algo activity can help traders avoid common traps"
            ],
            "next_steps": [
                "Subscribe to our real-time algo detection alerts",
                "Learn to recognize algorithmic patterns before they impact your trades",
                "Use our voice-driven insights to stay ahead of algorithmic manipulation"
            ]
        }
        
        return analysis
        
    except Exception as e:
        return {
            "error": "Analysis failed",
            "message": str(e),
            "educational_content": {
                "title": "Algorithmic Trading Impact Analysis",
                "summary": "Our system analyzes historical market data to identify patterns where algorithmic trading likely caused retail trader losses.",
                "value_proposition": "Understanding these patterns is the first step to protecting your trading capital from algorithmic manipulation."
            }
        }

# ======================================================================
# Voice endpoint + ElevenLabs TTS integration (unchanged except for context call)
# ======================================================================
TTS_DIR = Path("/tmp/clarity_tts")
TTS_DIR.mkdir(parents=True, exist_ok=True)

ELEVEN_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVEN_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

def _beginnerify_reply(coach_msg, ctx: Optional[Dict[str, Any]] = None) -> str:
    bias_raw = coach_msg.bias
    conv = int(coach_msg.conviction)
    facts = coach_msg.facts or {}
    wkey = str(facts.get("window", "3"))
    windows = facts.get("windows", {})
    ob = facts.get("orderbook", {}) or {}

    w = windows.get(wkey, {}) if isinstance(windows, dict) else {}
    vol = float(w.get("volume", 0) or 0.0)
    buy_vol = float(w.get("buy_volume", 0) or 0.0)
    cvd = float(w.get("cvd_delta", 0) or 0.0)

    top_skew = float(ob.get("top_n_imbalance", 0) or 0.0)
    book_note = (
        "more buy orders stacked nearby" if top_skew > 0.2 else
        "more sell orders stacked nearby" if top_skew < -0.2 else
        "a balanced order book nearby"
    )

    va_line = ""
    va_hint = ""
    prof = (ctx or {}).get("session_profile") if isinstance(ctx, dict) else None
    pos = (prof or {}).get("position")
    poc, val, vah = (prof or {}).get("poc"), (prof or {}).get("val"), (prof or {}).get("vah")
    if prof:
        if pos == "inside_value":
            va_line = f" Price is trading around the day’s fair zone (POC ~{poc})."
        elif pos == "above_value":
            va_line = f" Price is above today's fair zone (VAH ~{vah})."
        elif pos == "below_value":
            va_line = f" Price is below today's fair zone (VAL ~{val})."

    weak_evidence = (vol <= 0.0) or (abs(top_skew) < 0.15 and conv < 60)
    bias_for_text = "Neutral" if weak_evidence else bias_raw

    head = f"{bias_for_text} ({conv}%)"

    if vol > 0:
        pct_buy = int(100 * buy_vol / vol) if vol > 0 else 0
        why = (
            f"In the last {wkey}s, about {pct_buy}% of trades were buys "
            f"and net flow was {cvd:+.0f}. The book shows {book_note}."
        )
    else:
        why = (
            f"No trades printed in the last {wkey}s. "
            f"I'm reading the order book: {book_note}."
        )

    if bias_for_text == "Bullish":
        next_step = "If you plan to buy, wait for a small dip or a clear continuation; set risk just under the recent pullback."
        if pos == "below_value":
            va_hint = f" Consider waiting for price to reclaim the fair zone (above VAL ~{val}) first."
    elif bias_for_text == "Bearish":
        next_step = "If you plan to sell, look for a weak bounce or a clear break; set risk just above the latest reclaim."
        if pos == "above_value":
            va_hint = f" Consider waiting for rejection back inside value (below VAH ~{vah}) first."
    else:
        next_step = "Momentum is mixed. Wait for a clear push (more buying or more selling) before acting."

    return f"{head}. {why}{va_line}{va_hint} {next_step}"

def _derive_reason_from_facts(coach_msg) -> str:
    facts = coach_msg.facts or {}
    wkey = str(facts.get("window", "3"))
    windows = facts.get("windows", {})
    w = windows.get(wkey, {}) if isinstance(windows, dict) else {}
    vol = float(w.get("volume", 0) or 0.0)
    if vol <= 0.0:
        return f"Derived from order book only (no trades in last {wkey}s)."
    return f"Derived from live trades + order book over ~{wkey}s."

async def _elite_reply(user_text: str, context: Dict[str, Any]) -> Dict[str, Any]:
    txt = (user_text or "").strip()
    symbol = (context.get("symbol") or hub.replay_symbol).upper()
    await hub.ensure_symbol(symbol)
    s = hub.latest(symbol)

    # NEW: try agent for context; fall back if needed
    ctx = None
    if ctx_agent:
        try:
            ctx = ctx_agent.build_snapshot(symbol=symbol, timeframe="5m", store=StoreView(symbol, s))
        except Exception:
            ctx = None
    if ctx is None:
        ctx = await run_market_context(s, symbol)

    flow, pav, _ = await asyncio.gather(
        run_orderbook_timesales(s, symbol), run_price_action_volume(s), run_mental()
    )
    dec = decide(ctx, flow, pav, {})

    reply = f"Quick read on {symbol}: {dec['bias']} {int(dec['conviction']*100)}%. {dec['reason']}"
    return {
        "bias": dec["bias"],
        "conviction": dec["conviction"],
        "reason": dec["reason"],
        "reply": " ".join(reply.split()),
    }

def transcribe_audio_with_openai(tmp_path: str) -> Optional[str]:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    if not OPENAI_API_KEY:
        return None
    try:
        from openai import OpenAI  # pip install openai
        client = OpenAI(api_key=OPENAI_API_KEY)
        with open(tmp_path, "rb") as f:
            tr = client.audio.transcriptions.create(model="whisper-1", file=f)
        text = getattr(tr, "text", None) or (tr.get("text") if isinstance(tr, dict) else None)
        return text
    except Exception:
        return None

def synth_tts_elevenlabs(text: str) -> Optional[str]:
    ELEVEN_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
    ELEVEN_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "")
    if not ELEVEN_API_KEY or not ELEVEN_VOICE_ID:
        print("[TTS] Missing ELEVENLABS_API_KEY or ELEVENLABS_VOICE_ID")
        return None
    try:
        import requests  # pip install requests
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE_ID}"
        headers = {
            "xi-api-key": ELEVEN_API_KEY,
            "accept": "audio/mpeg",
            "content-type": "application/json",
        }
        payload = {
            "text": text,
            "voice_settings": {
                "stability": 0.30,
                "similarity_boost": 0.90,
                "use_speaker_boost": True
            }
        }
        r = requests.post(url, headers=headers, json=payload, timeout=30)
        if r.status_code != 200:
            print("[TTS] ElevenLabs error:", r.status_code, r.text[:500])
            return None
        fname = f"{uuid.uuid4().hex}.mp3"
        fpath = TTS_DIR / fname
        with open(fpath, "wb") as out:
            out.write(r.content)
        print("[TTS] OK ->", fpath)
        return str(fpath)
    except Exception as e:
        print("[TTS] Exception:", e)
        return None

# ===================== /voice =====================
@app.post("/voice")
async def voice(
    request: Request,
    audio: UploadFile = File(default=None),
    context_json: str = Form(default="{}"),
    user_text: str = Form(default=None),
    symbol: str = Form(default=None),
):
    try:
        context = json.loads(context_json or "{}")
    except Exception:
        context = {}
    if symbol:
        context["symbol"] = symbol

    text = (user_text or "").strip()
    tmp_path = None
    if not text and audio is not None:
        try:
            suffix = Path(audio.filename or "").suffix or ".webm"
            tmp_path = str((Path("/tmp") / f"clarity_upload_{uuid.uuid4().hex}{suffix}").resolve())
            with open(tmp_path, "wb") as f:
                f.write(await audio.read())
            text = transcribe_audio_with_openai(tmp_path) or ""
        finally:
            try:
                if tmp_path and Path(tmp_path).exists():
                    Path(tmp_path).unlink()
            except Exception:
                pass

    if not text:
        return JSONResponse(
            {"error": "No transcribed text. Provide user_text or set OPENAI_API_KEY for STT."},
            status_code=400
        )

    agent = None
    try:
        sym = (context.get("symbol") or hub.replay_symbol).upper()
        await hub.ensure_symbol(sym)
        s = hub.latest(sym)

        coach_msg = await _coach.elite_reply(sym)

        # pull context via agent if possible (for better VA line in reply)
        ctx_for_va = None
        if ctx_agent:
            try:
                ctx_for_va = ctx_agent.build_snapshot(symbol=sym, timeframe="5m", store=StoreView(sym, s))
            except Exception:
                ctx_for_va = await run_market_context(s, sym)
        else:
            ctx_for_va = await run_market_context(s, sym)

        reply_text = _beginnerify_reply(coach_msg, ctx_for_va)

        agent = {
            "bias": coach_msg.bias,
            "conviction": round(max(0.2, min(0.98, coach_msg.conviction / 100.0)), 2),
            "reason": _derive_reason_from_facts(coach_msg),
            "reply": reply_text,
        }
    except Exception:
        agent = await _elite_reply(text, context)

    audio_path = synth_tts_elevenlabs(agent["reply"])

    audio_url = None
    if audio_path and Path(audio_path).exists():
        base = str(request.base_url).rstrip("/")
        audio_url = f"{base}/file/{Path(audio_path).name}"

    return JSONResponse({
        **agent,
        "audio_url": audio_url,
        "user_text": text,
        "meta": {"provider_tts": "elevenlabs" if audio_url else None}
    })

@app.get("/file/{fname}")
async def get_tts_file(fname: str):
    path = TTS_DIR / fname
    if not path.exists():
        raise HTTPException(404, "file not found")
    return FileResponse(str(path), media_type="audio/mpeg")

@app.get("/debug/tts")
def debug_tts():
    try:
        import requests as _req
        ELEVEN_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
        ELEVEN_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "")
        if not ELEVEN_API_KEY or not ELEVEN_VOICE_ID:
            return {"ok": False, "why": "Missing ELEVENLABS_API_KEY or ELEVENLABS_VOICE_ID",
                    "key_set": bool(ELEVEN_API_KEY), "voice_set": bool(ELEVEN_VOICE_ID)}
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE_ID}"
        headers = {"xi-api-key": ELEVEN_API_KEY, "accept": "audio/mpeg", "content-type": "application/json"}
        payload = {"text": "Clarity TTS debug ping.",
                   "voice_settings": {"stability": 0.30, "similarity_boost": 0.90, "use_speaker_boost": True}}
        r = _req.post(url, headers=headers, json=payload, timeout=30)
        body_preview = r.text[:300] if r.headers.get("content-type","").startswith("application/json") else f"<binary {len(r.content)} bytes>"
        return {"ok": r.status_code == 200, "status": r.status_code, "body": body_preview}
    except Exception as e:
        return {"ok": False, "why": f"exception: {e.__class__.__name__}: {e}"}

# ======================================================================
# NEW: Reasoning Plane (Coach) public API
# ======================================================================
class EliteReplyOut(BaseModel):
    symbol: str
    ts: float
    bias: str
    conviction: int
    reply: str
    facts: Dict[str, Any]

class _CoachService:
    def __init__(self):
        self._ws_clients: Dict[str, list[WebSocket]] = defaultdict(list)
        self._task: Optional[asyncio.Task] = None
        self.hz = float(os.getenv("COACH_HZ", "2.0"))

    def _pick_window(self, snap: FeatureSnapshot) -> str:
        return "3" if "3" in snap.windows else ("1" if "1" in snap.windows else next(iter(snap.windows.keys())))

    def _compose(self, symbol: str, snap: FeatureSnapshot) -> EliteReplyOut:
        wkey = self._pick_window(snap)
        w = snap.windows[wkey].dict()
        ob = snap.orderbook.dict()

        vol  = w.get("volume", 0) or 0
        buy  = w.get("buy_volume", 0) or 0
        pct_buy = int(100 * buy / vol) if vol > 0 else 0
        cvd  = w.get("cvd_delta", 0) or 0
        agg  = w.get("aggressor_imbalance", 0) or 0
        sweeps = int(w.get("sweeps", 0) or 0)
        burst  = int(w.get("burstiness", 0) or 0)

        top_skew = ob.get("top_n_imbalance", 0) or 0
        dep = int(ob.get("queue_depletion_events", 0) or 0)
        ref = int(ob.get("queue_refresh_events", 0) or 0)
        ice = int(ob.get("iceberg_hints", 0) or 0)
        best_bid = ob.get("best_bid", 0) or 0
        best_ask = ob.get("best_ask", 0) or 0
        micro    = ob.get("microprice", 0) or 0

        bull = bear = 0
        if cvd > 0: bull += 1
        if cvd < 0: bear += 1
        if agg > 0.1: bull += 1
        if agg < -0.1: bear += 1
        if top_skew > 0.2: bull += 1
        if top_skew < -0.2: bear += 1
        if (w.get("uptick_volume", 0) or 0) > (w.get("downtick_volume", 0) or 0): bull += 1
        else: bear += 1
        micro_premium = (micro - ((best_bid + best_ask)/2 if best_bid and best_ask else micro))
        if micro_premium > 0: bull += 1
        if micro_premium < 0: bear += 1

        strength = (
            0.6 * min(1.0, abs(agg)) +
            0.6 * (abs(cvd) / max(1.0, vol)) +
            0.4 * min(1.0, abs(top_skew)) +
            0.2 * min(1.0, burst/3.0) +
            0.2 * min(1.0, sweeps/3.0)
        )
        base = 40 + int(50 * strength)

        if bull > bear:
            bias, conviction = "Bullish", min(98, base + 5)
        elif bear > bull:
            bias, conviction = "Bearish", min(98, base + 5)
        else:
            bias, conviction = "Neutral", max(20, base - 10)

        parts = [f"{symbol} — {bias} {conviction}%"]
        parts.append(f"Buyers caught {pct_buy}% of last {wkey}s, CVD {cvd:+.0f}, agg {agg:+.2f}.")
        if top_skew > 0.2: parts.append("Top-5 depth stays thin above; bids dominate the stack.")
        if top_skew < -0.2: parts.append("Top-5 depth stays thin below; asks dominate the stack.")
        if sweeps: parts.append(f"{sweeps} sweep burst{'s' if sweeps!=1 else ''} detected.")
        if dep or ref or ice: parts.append(f"Queue events d{dep}/r{ref}; iceberg hints {ice}.")
        parts.append(f"Microprice {micro:.2f} vs ToB {best_bid:.2f}/{best_ask:.2f}.")

        return EliteReplyOut(
            symbol=symbol,
            ts=snap.ts,
            bias=bias,
            conviction=int(conviction),
            reply=" ".join(parts),
            facts={
                "window": wkey,
                "windows": {k: v.dict() for k, v in snap.windows.items()},
                "orderbook": ob,
            },
        )

    async def elite_reply(self, symbol: str) -> EliteReplyOut:
        snap = await feature_service.snapshot(symbol.upper())
        return self._compose(symbol.upper(), snap)

    async def register_ws(self, symbol: str, ws: WebSocket):
        await ws.accept()
        self._ws_clients[symbol.upper()].append(ws)

    async def unregister_ws(self, symbol: str, ws: WebSocket):
        lst = self._ws_clients.get(symbol.upper(), [])
        if ws in lst:
            lst.remove(ws)

    async def loop(self):
        interval = max(0.2, 1.0 / self.hz)
        while True:
            await asyncio.sleep(interval)
            for symbol, clients in list(self._ws_clients.items()):
                if not clients: continue
                try:
                    msg = await self.elite_reply(symbol)
                    payload = msg.dict()
                except Exception:
                    payload = {"error": "coach_build_failed", "symbol": symbol}
                dead = []
                for ws in clients:
                    try:
                        await ws.send_json(payload)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    await self.unregister_ws(symbol, ws)

_coach = _CoachService()

@app.get("/coach/elite_reply/{symbol}", response_model=EliteReplyOut)
async def coach_elite_reply(symbol: str):
    return await _coach.elite_reply(symbol)

@app.websocket("/coach/ws")
async def coach_ws(ws: WebSocket, symbol: str):
    await _coach.register_ws(symbol, ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        await _coach.unregister_ws(symbol, ws)

# ======================================================================
# Debug counters (optional)
# ======================================================================
@app.get("/debug/counters")
def debug_counts():
    return {
        "trades": {k: len(v) for k, v in _trades_by_symbol.items()},
        "l2":     {k: len(v) for k, v in _l2_by_symbol.items()},
    }
@app.get("/debug/ctx")
async def debug_ctx(symbol: str = "AAPL"):
    return await ctx_agent.snapshot(symbol.upper())

# --- helper: safely call optional async/sync lifecycle methods -------------
async def _maybe_call(obj, method_name: str):
    """Call obj.method_name() if present. Supports sync or async methods."""
    if not obj:
        return
    fn = getattr(obj, method_name, None)
    if not callable(fn):
        return
    try:
        result = fn()  # may return a coroutine
        if asyncio.iscoroutine(result):
            await result
    except Exception:
        # Keep startup/shutdown robust; log if you like:
        # import traceback; traceback.print_exc()
        pass

# ---------- Minimal fallback: /features/snapshot (no feature_plane required) ----------
from pydantic import BaseModel
from typing import Dict, Optional

# mark if a real feature router is already mounted
try:
    feature_router  # type: ignore
    _features_mounted = True
except NameError:
    _features_mounted = False

if not _features_mounted:
    class _Window(BaseModel):
        window_s: int
        trade_count: int
        volume: float
        buy_volume: float
        sell_volume: float
        aggressor_imbalance: float
        cvd_delta: float

    class _OB(BaseModel):
        top_n_imbalance: Optional[float] = None
        bid_sz: Optional[float] = None
        ask_sz: Optional[float] = None
        ts: Optional[float] = None

    class _SnapOut(BaseModel):
        symbol: str
        ts: float
        windows: Dict[str, _Window]
        orderbook: _OB

    @app.get("/features/snapshot", response_model=_SnapOut, tags=["features"])
    async def _features_snapshot(symbol: str):
        sym = (symbol or hub.replay_symbol).upper()

        # 20s window – matches stream/analyze
        w = _get_ts_window(sym, secs=20)
        buys = sum(t["qty"] for t in w if t["side"] == "buy")
        sells = sum(t["qty"] for t in w if t["side"] == "sell")
        vol = buys + sells
        aggr = ((buys - sells) / vol) if vol > 0 else 0.0
        cvd = buys - sells

        obp = compute_orderbook_pressure(sym, depth=5) or {}
        orderbook = _OB(
            top_n_imbalance=obp.get("pressure"),
            bid_sz=obp.get("bid_sz"),
            ask_sz=obp.get("ask_sz"),
            ts=obp.get("ts"),
        )

        return _SnapOut(
            symbol=sym,
            ts=time.time(),
            windows={
                "20": _Window(
                    window_s=20,
                    trade_count=len(w),
                    volume=float(vol),
                    buy_volume=float(buys),
                    sell_volume=float(sells),
                    aggressor_imbalance=float(aggr),
                    cvd_delta=float(cvd),
                )
            },
            orderbook=orderbook,
        )
# --------------------------------------------------------------------------------------

# ======================================================================
# Lifespan: start/stop feature plane, optional ctx agent, and coach loop
# ======================================================================
@app.on_event("startup")
async def _startup():
    # 1) Feature plane (required)
    await feature_service.start()

    # 2) Context agent (optional; it may not have start())
    await _maybe_call(globals().get("ctx_agent"), "start")

    # 3) Coach broadcaster loop
    app.state._coach_task = asyncio.create_task(_coach.loop())


@app.on_event("shutdown")
async def _shutdown():
    # 1) Stop feature plane (best-effort)
    try:
        await feature_service.stop()
    except Exception:
        pass

    # 2) Context agent (optional; it may not have stop())
    await _maybe_call(globals().get("ctx_agent"), "stop")

    # 3) Stop coach loop
    task = getattr(app.state, "_coach_task", None)
    if task:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
