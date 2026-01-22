import warnings
warnings.filterwarnings(
    "ignore",
    message=".*A contingent SL/TP order would execute in the same bar.*"
)
warnings.filterwarnings(
    "ignore",
    message="found multiple competing values for 'toolbar.active_drag' property; using the latest value"
)
warnings.filterwarnings(
    "ignore",
    message="found multiple competing values for 'toolbar.active_scroll' property; using the latest value"
)

import yfinance as yf
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

from backtesting import Backtest, Strategy

from bokeh.models import BoxAnnotation
from bokeh.io import output_file, save, show


# ============================================================
# 0) SETTINGS
# ============================================================
SYMBOL = "MGC=F"
YF_INTERVAL = "5m"
YF_PERIOD = "30d"

NY_TZ = "America/New_York"   # ✅ NEW: force everything to NY time

ATR_PERIOD = 78
MICRO_WIN = 2

LAST_N_OBS_TO_TRADE = 200
MAX_TRADES_PER_TREND = 2
MAX_WAIT_BARS_FOR_FILL = 6000

RISK_NORMAL = 0.05

PLOT_ALL_OBS = True
MAX_BOXES_TO_PLOT = 1500
BULL_COLOR = "blue"
BEAR_COLOR = "red"
BOX_ALPHA = 0.25


# ============================================================
# 1) DATA STRUCTURES
# ============================================================
@dataclass
class LocalExtreme:
    ext_type: int
    index: int
    price: float
    timestamp: pd.Timestamp
    conf_index: int
    conf_price: float
    conf_timestamp: pd.Timestamp


# ============================================================
# 2) ATR
# ============================================================
def compute_atr(df_: pd.DataFrame, period: int) -> np.ndarray:
    high = df_["High"].values
    low  = df_["Low"].values
    close = df_["Close"].values

    tr = np.zeros(len(df_), dtype=float)
    tr[0] = high[0] - low[0]
    for i in range(1, len(df_)):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1])
        )

    atr_ = pd.Series(tr, index=df_.index).rolling(period).mean()
    return atr_.ffill().bfill().values


# ============================================================
# 3) ATR DIRECTIONAL CHANGE STRUCTURE
# ============================================================
class ATRDirectionalChange:
    def __init__(self, lookback: int):
        self.lb = lookback
        self.up = True
        self.pmax = np.nan
        self.pmin = np.nan
        self.pmax_i = 0
        self.pmin_i = 0
        self.extremes: List[LocalExtreme] = []

    def _add_extreme(self, etype: str, ei: int, ci: int, timestamps, o, h, l, c):
        self.extremes.append(LocalExtreme(
            ext_type=1 if etype == "high" else -1,
            index=int(ei),
            price=float(h[ei] if etype == "high" else l[ei]),
            timestamp=timestamps[ei],
            conf_index=int(ci),
            conf_price=float(c[ci]),
            conf_timestamp=timestamps[ci]
        ))

    def update(self, i: int, atr: np.ndarray, timestamps, o, h, l, c):
        if i < self.lb:
            return

        atr_val = float(atr[i])

        if self.up:
            if np.isnan(self.pmax) or h[i] > self.pmax:
                self.pmax = h[i]
                self.pmax_i = i
            elif l[i] < self.pmax - atr_val:
                self._add_extreme("high", self.pmax_i, i, timestamps, o, h, l, c)
                self.up = False
                self.pmin = l[i]
                self.pmin_i = i
        else:
            if np.isnan(self.pmin) or l[i] < self.pmin:
                self.pmin = l[i]
                self.pmin_i = i
            elif h[i] > self.pmin + atr_val:
                self._add_extreme("low", self.pmin_i, i, timestamps, o, h, l, c)
                self.up = True
                self.pmax = h[i]
                self.pmax_i = i


# ============================================================
# 4) MICRO SWINGS
# ============================================================
def micro_swings(highs: np.ndarray, lows: np.ndarray, win: int = 2):
    n = len(highs)
    ms_high = np.zeros(n, dtype=bool)
    ms_low  = np.zeros(n, dtype=bool)

    for i in range(win, n - win):
        left_h = highs[i - win:i]
        right_h = highs[i + 1:i + 1 + win]
        left_l = lows[i - win:i]
        right_l = lows[i + 1:i + 1 + win]

        ms_high[i] = (highs[i] > np.max(left_h)) and (highs[i] >= np.max(right_h))
        ms_low[i]  = (lows[i]  < np.min(left_l)) and (lows[i]  <= np.min(right_l))

    return ms_high, ms_low


# ============================================================
# 5) BOS FILTER
# ============================================================
def bearish_engulf(o, c, i, j):
    return o[i] > c[j] and c[i] < o[j]

def bullish_engulf(o, c, i, j):
    return o[i] < c[j] and c[i] > o[j]

def detect_bos(df: pd.DataFrame, o, h, l, c, last_ext) -> Optional[int]:
    if isinstance(last_ext, pd.Series):
        swing_i = int(last_ext["index"])
        swing_price = float(last_ext["price"])
        ext_type = int(last_ext["ext_type"])
    else:
        swing_i = int(last_ext.index)
        swing_price = float(last_ext.price)
        ext_type = int(last_ext.ext_type)

    for i in range(swing_i + 1, len(df) - 2):
        if ext_type == 1 and c[i] > swing_price:
            if bearish_engulf(o, c, i + 1, i) and not bullish_engulf(o, c, i + 2, i + 1):
                return None
            return i

        if ext_type == -1 and c[i] < swing_price:
            if bullish_engulf(o, c, i + 1, i) and not bearish_engulf(o, c, i + 2, i + 1):
                return None
            return i

    return None


# ============================================================
# 6) TREND
# ============================================================
def detect_trend(struct_df: pd.DataFrame, upto_conf: int) -> str:
    s = struct_df[struct_df["conf_index"] <= upto_conf]
    highs = s[s["ext_type"] == 1]
    lows  = s[s["ext_type"] == -1]

    if len(highs) < 2 or len(lows) < 2:
        return "neutral"

    if float(highs.iloc[-1]["price"]) > float(highs.iloc[-2]["price"]) and float(lows.iloc[-1]["price"]) > float(lows.iloc[-2]["price"]):
        return "bullish"
    if float(highs.iloc[-1]["price"]) < float(highs.iloc[-2]["price"]) and float(lows.iloc[-1]["price"]) < float(lows.iloc[-2]["price"]):
        return "bearish"
    return "neutral"


# ============================================================
# 7) OB HELPERS
# ============================================================
def find_last_micro_opposite_candle(direction: str, start_i: int, end_i: int,
                                    o, c, ms_high, ms_low) -> Optional[int]:
    start_i = max(0, int(start_i))
    end_i   = min(len(c) - 1, int(end_i))
    if end_i < start_i:
        return None

    if direction == "bullish":
        for j in range(end_i, start_i - 1, -1):
            if (c[j] < o[j]) and ms_low[j]:
                return j
        for j in range(end_i, start_i - 1, -1):
            if c[j] < o[j]:
                return j

    if direction == "bearish":
        for j in range(end_i, start_i - 1, -1):
            if (c[j] > o[j]) and ms_high[j]:
                return j
        for j in range(end_i, start_i - 1, -1):
            if c[j] > o[j]:
                return j

    return None


def _dedupe(obs: List[Dict]) -> List[Dict]:
    seen = set()
    out = []
    for ob in obs:
        key = (int(ob["start"]), ob.get("type"), ob.get("source"), int(ob.get("activated_by_bos", -1)))
        if key in seen:
            continue
        seen.add(key)
        out.append(ob)
    return out


def mitigation_index(df: pd.DataFrame, ob: Dict) -> int:
    c = df["Close"].values
    start = int(ob["start"]) + 1
    for i in range(start, len(df)):
        if ob["type"] == "bullish" and c[i] < float(ob["low"]):
            return i
        if ob["type"] == "bearish" and c[i] > float(ob["high"]):
            return i
    return len(df) - 1


# ============================================================
# 8) BUILD ORDER BLOCKS
# ============================================================
def build_order_blocks_full(df: pd.DataFrame) -> Dict[str, Any]:
    o = df["Open"].values
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values
    t = df.index

    atr = compute_atr(df, ATR_PERIOD)

    dc = ATRDirectionalChange(ATR_PERIOD)
    for i in range(len(df)):
        dc.update(i, atr, t, o, h, l, c)

    structure_df = pd.DataFrame([e.__dict__ for e in dc.extremes])

    if len(structure_df) == 0:
        return {"order_blocks": [], "structure_df": structure_df}

    for col in ["ext_type", "index", "price", "conf_index", "conf_price"]:
        structure_df[col] = pd.to_numeric(structure_df[col], errors="coerce")
    structure_df.dropna(subset=["ext_type", "index", "price", "conf_index"], inplace=True)

    # ✅ Ensure timestamps are NY tz-aware
    for ts_col in ["timestamp", "conf_timestamp"]:
        if ts_col in structure_df.columns:
            structure_df[ts_col] = pd.to_datetime(structure_df[ts_col], errors="coerce")
            # make tz-aware then convert
            if getattr(structure_df[ts_col].dt, "tz", None) is None:
                structure_df[ts_col] = structure_df[ts_col].dt.tz_localize("UTC")
            structure_df[ts_col] = structure_df[ts_col].dt.tz_convert(NY_TZ)

    ms_high, ms_low = micro_swings(h, l, win=MICRO_WIN)

    trend_series = [detect_trend(structure_df, i) for i in range(len(df))]

    order_blocks: List[Dict] = []
    reasons = {"no_bos": 0, "no_ob_candle": 0}

    for i in range(1, len(structure_df)):
        curr_s = structure_df.iloc[i]
        bos_idx = detect_bos(df, o, h, l, c, curr_s)
        if bos_idx is None:
            reasons["no_bos"] += 1
            continue

        direction = "bullish" if int(curr_s["ext_type"]) == 1 else "bearish"

        search_start = int(curr_s["conf_index"])
        search_end   = int(bos_idx) - 1

        ob_start = find_last_micro_opposite_candle(direction, search_start, search_end, o, c, ms_high, ms_low)
        if ob_start is None:
            reasons["no_ob_candle"] += 1
            continue

        order_blocks.append({
            "start": int(ob_start),
            "end": None,
            "high": float(h[ob_start]),
            "low": float(l[ob_start]),
            "type": direction,
            "activated_by_bos": int(bos_idx),
            "source": "bos_last_opposite"
        })

    order_blocks = _dedupe(order_blocks)
    for ob in order_blocks:
        ob["end"] = int(mitigation_index(df, ob))

    print(f"[DEBUG] Structure extremes: {len(structure_df)}")
    print(f"[DEBUG] OBs built: {len(order_blocks)}")
    print(f"[DEBUG] Reasons: {reasons}")

    return {
        "order_blocks": order_blocks,
        "structure_df": structure_df,
        "trend_series": trend_series
    }


# ============================================================
# 9) STRATEGY
# ============================================================
class OBTapOneR(Strategy):
    order_blocks: List[Dict] = []

    def init(self):
        self.ptr = 0
        self.active_ob = None
        self.active_created = None
        self.trades_in_regime = 0

    def _risk_params(self, ob: Dict):
        if ob["type"] == "bullish":
            entry = float(ob["high"])
            sl = float(ob["low"])
            r = entry - sl
            if r <= 0:
                return None
            tp = entry + r
            side = "long"
        else:
            entry = float(ob["low"])
            sl = float(ob["high"])
            r = sl - entry
            if r <= 0:
                return None
            tp = entry - r
            side = "short"
        return side, entry, sl, tp

    def _size(self, entry: float, sl: float) -> int:
        risk_cash = float(self.equity) * float(RISK_NORMAL)
        per_unit = abs(entry - sl)
        if per_unit <= 0:
            return 0
        return max(0, int(np.floor(risk_cash / per_unit)))

    def next(self):
        i = len(self.data) - 1
        bar_high = float(self.data.High[-1])
        bar_low  = float(self.data.Low[-1])

        if self.position:
            return

        if self.orders and self.active_ob is not None:
            return

        if self.trades_in_regime >= MAX_TRADES_PER_TREND:
            return

        while self.ptr < len(self.order_blocks):
            ob = self.order_blocks[self.ptr]
            self.ptr += 1

            created = int(ob.get("activated_by_bos", ob["start"]))
            if i <= created:
                self.ptr -= 1
                return

            rp = self._risk_params(ob)
            if rp is None:
                continue

            side, entry, sl, tp = rp

            if side == "long" and bar_high <= entry:
                continue
            if side == "short" and bar_low >= entry:
                continue

            units = self._size(entry, sl)
            if units < 1:
                continue

            self.active_ob = ob
            self.active_created = created

            if side == "long":
                self.buy(size=units, limit=entry, sl=sl, tp=tp)
            else:
                self.sell(size=units, limit=entry, sl=sl, tp=tp)
            return


# ============================================================
# 10) PLOT: add OB rectangles to backtesting.py chart
# ============================================================
def _collect_figures(layout_obj) -> List[Any]:
    stack = [layout_obj]
    figs = []
    while stack:
        node = stack.pop()
        if hasattr(node, "x_range") and hasattr(node, "y_range") and hasattr(node, "renderers"):
            figs.append(node)
            continue
        kids = getattr(node, "children", None)
        if kids is None:
            continue
        for child in kids:
            if isinstance(child, (list, tuple)):
                for c in child:
                    if c is not None:
                        stack.append(c)
            else:
                if child is not None:
                    stack.append(child)
    return figs


def _pick_main_price_figure(figs: List[Any]) -> Optional[Any]:
    if not figs:
        return None

    def score(fig) -> int:
        s = 0
        for r in getattr(fig, "renderers", []) or []:
            g = getattr(r, "glyph", None)
            if g is None:
                continue
            name = g.__class__.__name__.lower()
            if "vbar" in name:
                s += 3
            if "segment" in name:
                s += 2
        return s

    scored = sorted(((score(f), f) for f in figs), key=lambda x: x[0], reverse=True)
    best_score, best_fig = scored[0]
    return best_fig if best_score > 0 else figs[0]


def add_ob_boxes_to_backtesting_plot(bokeh_layout, df: pd.DataFrame, obs: List[Dict]):
    figs = _collect_figures(bokeh_layout)
    fig = _pick_main_price_figure(figs)
    if fig is None:
        print("[DEBUG] Could not find bokeh figure to draw on.")
        return

    x_start = getattr(fig.x_range, "start", None)
    use_numeric_x = isinstance(x_start, (int, float, np.integer, np.floating))

    n = len(df)
    obs_to_plot = obs[-MAX_BOXES_TO_PLOT:] if len(obs) > MAX_BOXES_TO_PLOT else obs

    print(f"[DEBUG] Adding {len(obs_to_plot)} OB boxes to chart. use_numeric_x={use_numeric_x}")

    for ob in obs_to_plot:
        s = int(ob["start"])
        e = int(ob.get("end", s + 1))
        s = max(0, min(s, n - 1))
        e = max(0, min(e, n - 1))
        e = max(e, s + 1)

        bottom = float(ob["low"])
        top = float(ob["high"])
        if bottom > top:
            bottom, top = top, bottom

        color = BULL_COLOR if ob["type"] == "bullish" else BEAR_COLOR

        # backtesting.py usually uses numeric x-axis
        if use_numeric_x:
            left = float(s)
            right = float(e)
        else:
            # NY-time x values
            left = pd.Timestamp(df.index[s]).to_pydatetime()
            right = pd.Timestamp(df.index[e]).to_pydatetime()

        box = BoxAnnotation(
            left=left,
            right=right,
            bottom=bottom,
            top=top,
            fill_color=color,
            fill_alpha=BOX_ALPHA,
            line_color=color,
            line_alpha=0.6,
            line_width=1,
        )
        fig.add_layout(box)


# ============================================================
# 11) MAIN (NY TIME)
# ============================================================
def main():
    df = yf.download(
        SYMBOL,
        interval=YF_INTERVAL,
        period=YF_PERIOD,
        auto_adjust=False,
        progress=False
    )

    if df is None or len(df) == 0:
        raise ValueError("No data from yfinance.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df.rename(columns=str.title).dropna(subset=["Open", "High", "Low", "Close"]).copy()

    # ✅ Force timezone: assume yfinance index is UTC-naive -> localize to UTC -> convert to NY
    df.index = pd.to_datetime(df.index, errors="coerce")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(NY_TZ)

    if "Volume" not in df.columns:
        df["Volume"] = 0

    print(f"[DEBUG] Data timezone: {df.index.tz}")
    print(f"[DEBUG] First bar: {df.index[0]}")
    print(f"[DEBUG] Last bar : {df.index[-1]}")

    pack = build_order_blocks_full(df)
    obs_all = pack["order_blocks"]

    print(f"Detected OBs total: {len(obs_all)}")

    if len(obs_all) == 0:
        bt = Backtest(df, OBTapOneR, cash=100_000, commission=0.0, trade_on_close=False)
        bt.run()
        layout = bt.plot(open_browser=False)
        output_file("NO_OBS_FOUND.html", title=f"{SYMBOL} — No OBs Found (NY Time)")
        save(layout)
        show(layout)
        return

    obs_plot = obs_all if PLOT_ALL_OBS else obs_all[-LAST_N_OBS_TO_TRADE:]
    obs_trade = obs_all[-LAST_N_OBS_TO_TRADE:] if len(obs_all) > LAST_N_OBS_TO_TRADE else obs_all

    OBTapOneR.order_blocks = obs_trade

    bt = Backtest(df, OBTapOneR, cash=100_000, commission=0.0, trade_on_close=False)
    stats = bt.run()

    print("\n------ backtesting.py summary ------")
    print(stats)

    layout = bt.plot(open_browser=False)

    add_ob_boxes_to_backtesting_plot(layout, df, obs_plot)

    out_name = f"OBTapOneR_with_OB_Boxes_{SYMBOL.replace('=','')}_NYTIME.html"
    output_file(out_name, title=f"{SYMBOL} — OB Boxes (NY Time)")
    save(layout)
    show(layout)


if __name__ == "__main__":
    main()
