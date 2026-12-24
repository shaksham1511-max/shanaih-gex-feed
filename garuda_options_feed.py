#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
garuda_options_feed.py  -  real options data for GarudaOptionsIV (NinjaTrader 8)

What it does
    Pulls the real 0DTE / 1DTE option chain of SPX (for ES) and NDX (for NQ) - falls back to SPY / QQQ if the
    index chain is not available - and writes one small CSV per instrument that the indicator reads:

        ES.csv, NQ.csv   in   Documents\NinjaTrader 8\GarudaOptions\

    Contents of the CSV
        iv_pct        market-implied annualised IV of the at-the-money straddle (solved, not the vendor's number)
        straddle_1d   ATM straddle price scaled to one trading day (the market's expected move, in index points)
        level rows    call / put open-interest walls, max pain, gamma flip, largest +/- gamma strikes, 16-delta strikes,
                      all shifted from the index to the FUTURES price with the held session basis
        profile rows  strike-by-strike GEX in $M and raw $, contract changes, relative %, and original option strike

    How the index-to-futures gap is worked out
        Only from prices taken at the SAME minute during US market hours. Outside US hours the last US session is
        used, so an overnight futures move never shifts the levels.
        If real data cannot be fetched, the previous file is kept. Made-up data is written only with --demo.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - Windows without tzdata
    ET = None

# GitHub has several server addresses and one can be unreachable from this PC: fast_connect (in the sync script next to
# this one) tries them together instead of waiting out the full timeout on the dead one at every download.
if os.name == "nt":
    try:
        import shanaih_cloud_sync  # noqa: F401  (importing it switches fast_connect on)
    except Exception:
        pass

RTH_OPEN = 9 * 60 + 30
RTH_CLOSE = 16 * 60
DAY_MIN = 390.0
TRADING_DAYS = 252.0
SQRT_2PI = math.sqrt(2.0 * math.pi)

CONFIG = {
    # root: futures quote, index quote (spot), [(chain symbol, scale)] scale None = index / etf price
    "ES": {"fut": "ES=F", "index": "^GSPC", "chains": [("SPY", None), ("^SPX", 1.0)]},
    "NQ": {"fut": "NQ=F", "index": "^NDX", "chains": [("QQQ", None), ("^NDX", 1.0)]},
    # gold (GC / MGC): GLD options only, put straight onto the futures price, so "index" is the futures contract itself
    # and the gap is 0. The contract is filled in by gold_contract() at every refresh.
    "GC": {"fut": "GC=F", "index": "GC=F", "chains": [("GLD", None)]},
}


def gold_contract(day=None):
    """Yahoo symbol of the gold contract that is actually traded (Feb, Apr, Jun, Aug, Dec). GC=F can still follow the
    expiring month, which sits several points away from the chart. Volume moves on about 4 days before the month starts."""
    day = day or now_et().date()
    for y in (day.year, day.year + 1):
        for month, code in ((2, "G"), (4, "J"), (6, "M"), (8, "Q"), (12, "Z")):
            if day < dt.date(y, month, 1) - dt.timedelta(days=4):
                return "GC%s%02d.CMX" % (code, y % 100)
    return "GC=F"


def log(msg):
    line = "%s %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    if os.name == "nt":                     # laptop: keep a copy of the window's text in feed.log (last ~300 KB)
        try:
            lp = Path(__file__).resolve().parent / "feed.log"
            if lp.exists() and lp.stat().st_size > 300_000:
                lp.replace(lp.with_suffix(".log.old"))
            with open(lp, "a", encoding="utf-8") as fh:
                fh.write(time.strftime("%Y-%m-%d ") + line + "\n")
        except OSError:
            pass


# ----------------------------------------------------------------------------- custom level tuple
class LevelTuple(tuple):
    """3-tuple for full backward compatibility (price, typ, label), with orig_k and idx_k attributes."""
    def __new__(cls, price, typ, label, orig_k=None, idx_k=None):
        return super().__new__(cls, (price, typ, label))

    def __init__(self, price, typ, label, orig_k=None, idx_k=None):
        self.orig_k = round(float(orig_k if orig_k is not None else price), 2)
        self.idx_k = round(float(idx_k if idx_k is not None else price), 2)


# ----------------------------------------------------------------------------- time
def now_et():
    if ET is not None:
        return dt.datetime.now(ET)
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=-5)))   # approximation if tzdata is missing


def minutes_to_expiry(now, expiry):
    """Trading minutes (RTH only, weekdays) from `now` until the close of `expiry`."""
    today = now.date()
    if expiry < today:
        return 0.0
    nm = now.hour * 60 + now.minute
    if today.weekday() >= 5:
        rem_today = 0.0
    elif nm < RTH_OPEN:
        rem_today = DAY_MIN
    elif nm < RTH_CLOSE:
        rem_today = float(RTH_CLOSE - nm)
    else:
        rem_today = 0.0
    if expiry == today:
        return rem_today
    n = 0
    d = today + dt.timedelta(days=1)
    while d <= expiry:
        if d.weekday() < 5:
            n += 1
        d += dt.timedelta(days=1)
    return rem_today + DAY_MIN * n


def years_from_minutes(minutes):
    return max(5.0, minutes) / (DAY_MIN * TRADING_DAYS)


def pick_expiry(exps, now, min_minutes):
    today = now.date()
    cands = []
    for s in sorted(exps):
        try:
            d = dt.date.fromisoformat(s)
        except ValueError:
            continue
        if d >= today:
            cands.append((s, d))
    for s, d in cands:
        if minutes_to_expiry(now, d) >= min_minutes:
            return s, d
    if cands:
        return cands[0]
    raise ValueError("no usable expiry")


# ----------------------------------------------------------------------------- Black-76 (undiscounted: days to expiry only)
def ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def npdf(x):
    return math.exp(-0.5 * x * x) / SQRT_2PI


def b76_price(F, K, T, iv, call):
    if T <= 0 or iv <= 0:
        return max(F - K, 0.0) if call else max(K - F, 0.0)
    sq = iv * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sq * sq) / sq
    d2 = d1 - sq
    if call:
        return F * ncdf(d1) - K * ncdf(d2)
    return K * ncdf(-d2) - F * ncdf(-d1)


def b76_gamma(F, K, T, iv):
    if T <= 0 or iv <= 0:
        return 0.0
    sq = iv * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sq * sq) / sq
    return npdf(d1) / (F * sq)


def b76_delta(F, K, T, iv, call):
    if T <= 0 or iv <= 0:
        if call:
            return 1.0 if F > K else 0.0
        return -1.0 if F < K else 0.0
    sq = iv * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sq * sq) / sq
    return ncdf(d1) if call else ncdf(d1) - 1.0


def implied_vol(price, F, K, T, call):
    intrinsic = max(F - K, 0.0) if call else max(K - F, 0.0)
    if price is None or price <= intrinsic + 1e-6:
        return None
    lo, hi = 1e-4, 5.0
    if b76_price(F, K, T, hi, call) < price:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if b76_price(F, K, T, mid, call) > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def straddle_price(F, T, iv):
    """ATM (K = F) straddle."""
    return 2.0 * F * (2.0 * ncdf(0.5 * iv * math.sqrt(T)) - 1.0)


# ----------------------------------------------------------------------------- chain handling
def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def row_mid(r):
    b = _num(r.get("bid"))
    a = _num(r.get("ask"))
    last = _num(r.get("lastPrice"))
    if b is not None and a is not None and b > 0 and a >= b:
        return (a + b) / 2.0
    if last is not None and last > 0:
        return last
    return None


def normalize_chain(calls, puts, scale=1.0):
    """{strike: {c, p, coi, poi, cvol, pvol, raw_k}} with strikes and prices converted to index points."""
    d = {}
    for side, rows in (("c", calls), ("p", puts)):
        for r in rows:
            raw_k = _num(r.get("strike"))
            if raw_k is None or raw_k <= 0:
                continue
            k = round(raw_k * scale, 4)
            e = d.setdefault(k, {"c": None, "p": None, "coi": 0.0, "poi": 0.0, "cvol": 0.0, "pvol": 0.0, "raw_k": raw_k})
            m = row_mid(r)
            if m is not None:
                e[side] = m * scale
            e[side + "oi"] = _num(r.get("openInterest")) or 0.0
            e[side + "vol"] = _num(r.get("volume")) or 0.0
    return d


def compute_feed(chain, spot, T, basis=0.0, top=2, scale=1.0):
    both = sorted(k for k, e in chain.items() if e["c"] is not None and e["p"] is not None)
    if len(both) < 5:
        raise ValueError("chain too thin (%d usable strikes)" % len(both))
    near = sorted(both, key=lambda k: abs(k - spot))[:3]
    fwd = sum(k + chain[k]["c"] - chain[k]["p"] for k in near) / len(near)

    # ATM implied vol: average over the strikes nearest the forward, calls and puts both solved from their mid prices
    ivs = []
    for k in near:
        for call, px in ((True, chain[k]["c"]), (False, chain[k]["p"])):
            v = implied_vol(px, fwd, k, T, call)
            if v is not None:
                ivs.append(v)
    if not ivs:
        raise ValueError("could not solve ATM implied vol")
    iv_atm = sum(ivs) / len(ivs)
    straddle_now = straddle_price(fwd, T, iv_atm)
    straddle_1d = straddle_price(fwd, 1.0 / TRADING_DAYS, iv_atm)

    # per-strike IV from the out-of-the-money option (most reliable), falls back to the ATM vol
    iv_k = {}
    for k in sorted(chain):
        e = chain[k]
        call = k >= fwd
        px = e["c"] if call else e["p"]
        v = implied_vol(px, fwd, k, T, call) if px is not None else None
        iv_k[k] = v if (v is not None and 0.02 <= v <= 3.0) else iv_atm

    levels = []   # (price in index points, type, label, raw_strike)

    # OI walls: if OI is available and non-zero, use OI; otherwise use volume
    has_coi = any(e["coi"] > 0 for k, e in chain.items() if k > spot)
    has_poi = any(e["poi"] > 0 for k, e in chain.items() if k < spot)
    has_oi = has_coi and has_poi

    call_oi_fn = (lambda e: e["coi"]) if has_coi else (lambda e: e["cvol"])
    put_oi_fn = (lambda e: e["poi"]) if has_poi else (lambda e: e["pvol"])

    above = sorted(((call_oi_fn(e), k) for k, e in chain.items() if k > spot and call_oi_fn(e) > 0), reverse=True)[:top]
    below = sorted(((put_oi_fn(e), k) for k, e in chain.items() if k < spot and put_oi_fn(e) > 0), reverse=True)[:top]
    for i, (metric, k) in enumerate(above):
        tag = "Call OI wall %d" if has_coi else "Call Vol wall %d"
        raw_k = chain[k].get("raw_k", round(k / scale, 2) if scale else k)
        levels.append((k, "callwall", tag % (i + 1), raw_k))
    for i, (metric, k) in enumerate(below):
        tag = "Put OI wall %d" if has_poi else "Put Vol wall %d"
        raw_k = chain[k].get("raw_k", round(k / scale, 2) if scale else k)
        levels.append((k, "putwall", tag % (i + 1), raw_k))

    # Also add top intraday volume walls when OI was used (so high-volume 0DTE magnets are visible)
    if has_coi:
        top_cvol = sorted(((e["cvol"], k) for k, e in chain.items() if k > spot and e["cvol"] > 0), reverse=True)[:2]
        for i, (v, k) in enumerate(top_cvol):
            raw_k = chain[k].get("raw_k", round(k / scale, 2) if scale else k)
            levels.append((k, "callwall", "Call Vol wall %d" % (i + 1), raw_k))
    if has_poi:
        top_pvol = sorted(((e["pvol"], k) for k, e in chain.items() if k < spot and e["pvol"] > 0), reverse=True)[:2]
        for i, (v, k) in enumerate(top_pvol):
            raw_k = chain[k].get("raw_k", round(k / scale, 2) if scale else k)
            levels.append((k, "putwall", "Put Vol wall %d" % (i + 1), raw_k))

    strikes = sorted(chain)
    pains = []
    weight_c = (lambda e: e["coi"]) if has_coi else (lambda e: e["cvol"])
    weight_p = (lambda e: e["poi"]) if has_poi else (lambda e: e["pvol"])
    for K in strikes:
        pain = 0.0
        for ke, e in chain.items():
            pain += weight_c(e) * max(0.0, K - ke) + weight_p(e) * max(0.0, ke - K)
        pains.append((pain, K))
    if pains and any(p > 0 for p, _ in pains):
        mp_k = min(pains)[1]
        raw_k = chain[mp_k].get("raw_k", round(mp_k / scale, 2) if scale else mp_k)
        levels.append((mp_k, "maxpain", "Max pain", raw_k))

    oi_strikes = [k for k in strikes if chain[k]["coi"] > 0 or chain[k]["poi"] > 0] if has_oi else []
    if not oi_strikes:
        oi_strikes = [k for k in strikes if chain[k]["cvol"] > 0 or chain[k]["pvol"] > 0]

    # Dollar gamma per 1% move = gamma x contracts x 100 (contract multiplier) x S^2 x 1%.
    # FIX: the x100 multiplier was missing, and for ETF chains (QQQ / SPY) gamma and price were in INDEX points, which
    # overstates by the index/ETF ratio. Dividing by `scale` (index points per ETF dollar; 1 for NDX / SPX) gives real $.
    mult = 100.0 / (scale if scale else 1.0)

    def total_gex(sx):
        t = 0.0
        for k in oi_strikes:
            e = chain[k]
            pos = (e["coi"] - e["poi"]) if has_oi else (e["cvol"] - e["pvol"])
            t += b76_gamma(sx, k, T, iv_k[k]) * pos * sx * sx * 0.01 * mult
        return t

    net = []
    for k in oi_strikes:
        e = chain[k]
        pos = (e["coi"] - e["poi"]) if has_oi else (e["cvol"] - e["pvol"])
        gval_abs = b76_gamma(fwd, k, T, iv_k[k]) * pos * fwd * fwd * 0.01 * mult
        net.append((gval_abs, k))
    if net:
        hi = max(net)
        lo = min(net)
        if hi[0] > 0:
            raw_k = chain[hi[1]].get("raw_k", round(hi[1] / scale, 2) if scale else hi[1])
            levels.append((hi[1], "gexpos", "Gamma + strike", raw_k))
        if lo[0] < 0:
            raw_k = chain[lo[1]].get("raw_k", round(lo[1] / scale, 2) if scale else lo[1])
            levels.append((lo[1], "gexneg", "Gamma - strike", raw_k))

    flip = None
    if oi_strikes:
        grid = [fwd * (0.97 + 0.0005 * i) for i in range(121)]
        vals = [total_gex(x) for x in grid]
        best = None
        for i in range(len(grid) - 1):
            g1, g2 = vals[i], vals[i + 1]
            if g1 == 0 or g1 * g2 < 0:
                root = grid[i] if g1 == 0 else grid[i] + (grid[i + 1] - grid[i]) * abs(g1) / (abs(g1) + abs(g2))
                if best is None or abs(root - fwd) < abs(best - fwd):
                    best = root
        flip = best
    if flip is not None:
        raw_k = round(flip / scale, 2) if scale else round(flip, 2)
        levels.append((flip, "flip", "Gamma flip", raw_k))

    # 16-delta strikes using each strike's own IV (so the skew is real)
    cands_c = [(abs(b76_delta(fwd, k, T, iv_k[k], True) - 0.16), k) for k in strikes if k > fwd]
    cands_p = [(abs(b76_delta(fwd, k, T, iv_k[k], False) + 0.16), k) for k in strikes if k < fwd]
    if cands_c:
        c16 = min(cands_c)[1]
        raw_k = chain[c16].get("raw_k", round(c16 / scale, 2) if scale else c16)
        levels.append((c16, "delta", "16d call", raw_k))
    if cands_p:
        p16 = min(cands_p)[1]
        raw_k = chain[p16].get("raw_k", round(p16 / scale, 2) if scale else p16)
        levels.append((p16, "delta", "16d put", raw_k))

    # one line per price: levels that coincide (e.g. call wall = largest gamma strike) are merged into one label
    merged = {}
    order = []
    for item in levels:
        p = item[0]
        t = item[1]
        lab = item[2]
        raw_k = item[3] if len(item) > 3 else (round(p / scale, 2) if scale else p)
        key = round(p + basis, 2)
        if key in merged:
            merged[key][2] += " + " + lab
        else:
            merged[key] = [key, t, lab, raw_k, p]
            order.append(key)

    tot_coi = sum(chain[k]["coi"] for k in strikes)
    tot_poi = sum(chain[k]["poi"] for k in strikes)
    tot_cvol = sum(chain[k]["cvol"] for k in strikes)
    tot_pvol = sum(chain[k]["pvol"] for k in strikes)
    pcr_oi = (tot_poi / tot_coi) if tot_coi > 0 else 1.0
    pcr_vol = (tot_pvol / tot_cvol) if tot_cvol > 0 else 1.0
    total_gex_val = sum(g for g, _ in net) if net else 0.0
    total_gex_m = total_gex_val / 1e6

    profile = []
    if net:
        max_abs = max(abs(g) for g, _ in net) or 1.0
        for gval, k in sorted(net, key=lambda x: x[1]):
            if abs(k - fwd) / fwd <= 0.10:
                fut_k = round(k + basis, 2)
                val_m = gval / 1e6
                rel_pct = round((gval / max_abs) * 100.0, 1)
                e = chain[k]
                coi = int(e.get("coi", 0))
                poi = int(e.get("poi", 0))
                cvol = int(e.get("cvol", 0))
                pvol = int(e.get("pvol", 0))
                raw_k = e.get("raw_k", round(k / scale, 2) if scale else k)
                abs_gex_dollar = round(gval, 2)
                profile.append((fut_k, round(val_m, 2), rel_pct, coi, poi, cvol, pvol, k, raw_k, abs_gex_dollar))

    level_tuples = []
    for k in order:
        entry = merged[k]
        level_tuples.append(LevelTuple(entry[0], entry[1], entry[2], entry[3], entry[4]))

    king_g, king_k = max(net, key=lambda x: abs(x[0])) if net else (0.0, fwd)
    return {
        "fwd": fwd,
        "iv_pct": iv_atm * 100.0,
        "straddle_now": straddle_now,
        "straddle_1d": straddle_1d,
        "levels": level_tuples,
        "profile": profile,
        "total_gex_m": round(total_gex_m, 2),
        "total_gex_abs": round(total_gex_val, 2),
        "king_node": round(king_k + basis, 2),
        "king_val_m": round(king_g / 1e6, 2),
        "king_front_node": round(king_k + basis, 2),
        "king_front_val_m": round(king_g / 1e6, 2),
        "call_oi_total": int(tot_coi),
        "put_oi_total": int(tot_poi),
        "pcr_oi": round(pcr_oi, 2),
        "call_vol_total": int(tot_cvol),
        "put_vol_total": int(tot_pvol),
        "T": T,
    }


# ----------------------------------------------------------------------------- same-time prices and held values
STATE_METHOD = 3          # saved values from older versions are ignored (3 = GEX now in real dollars: old bar scale is cleared)
MATCH_BARS = 30           # minutes of same-time prices that are averaged (median)


def _bars(yf, sym):
    """{unix time of the minute: close} for the last few days, US market hours only."""
    closes = yf.Ticker(sym).history(period="5d", interval="1m")["Close"].dropna()
    tz = ET if ET is not None else dt.timezone(dt.timedelta(hours=-5))
    out = {}
    for ts, px in closes.items():
        t = int(ts.timestamp())
        local = dt.datetime.fromtimestamp(t, tz)
        minute = local.hour * 60 + local.minute
        if local.weekday() < 5 and RTH_OPEN <= minute < RTH_CLOSE and px > 0:
            out[t] = float(px)
    return out


def matched(a, b, op):
    """Median of op(a, b) over the latest minutes that exist in both. Returns (value, time of the latest one)."""
    common = sorted(set(a) & set(b))[-MATCH_BARS:]
    if len(common) < 5:
        raise ValueError("not enough same-time prices")
    vals = sorted(op(a[t], b[t]) for t in common)
    n = len(vals)
    return 0.5 * (vals[(n - 1) // 2] + vals[n // 2]), common[-1]


def load_state(root, folder):
    try:
        state = json.loads((folder / (".basis_%s.json" % root)).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return state if state.get("method") == STATE_METHOD else {}


def save_state(root, folder, state):
    try:
        folder.mkdir(parents=True, exist_ok=True)
        state["method"] = STATE_METHOD
        (folder / (".basis_%s.json" % root)).write_text(json.dumps(state), encoding="utf-8")
    except Exception as ex:
        log("%s: could not save settings (%s)" % (root, ex))


def reset_old_bar_scale(root, folder):
    """First run of this version only: the chart's saved bar size may come from wrong numbers."""
    if load_state(root, folder):
        return
    try:
        (folder / ("%s_dayscale.txt" % root)).unlink()
        log("%s: old bar size cleared - press F5 on the chart" % root)
    except OSError:
        pass


def hold(root, folder, key, new, threshold):
    """Keeps the saved value unless the new one differs by `threshold` or more. Returns (value, changed)."""
    state = load_state(root, folder)
    old = state.get(key)
    if old is not None and abs(new - old) < threshold:
        return old, False
    state[key] = new
    save_state(root, folder, state)
    return new, True


_cloud_basis_cache = {}


def cloud_basis(root):
    """The cloud feed's futures gap (session_basis) if its file is fresh, else None. Cached for 2 minutes."""
    import urllib.request
    hit = _cloud_basis_cache.get(root)
    if hit and time.time() - hit[0] < 120:
        return hit[1]
    val = None
    try:
        req = urllib.request.Request(CLOUD_FILE_URL % ("%s.csv" % root) + "?t=%d" % int(time.time()),
                                     headers={"User-Agent": "shanaih-feed", "Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            head = resp.read(4000).decode("utf-8", "replace").splitlines()[:14]
        kv = dict(ln.split(",", 1) for ln in head if "," in ln and not ln.startswith("#"))
        made = dt.datetime.strptime(kv["updated_utc"].strip(), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
        if (dt.datetime.now(dt.timezone.utc) - made).total_seconds() <= CLOUD_FILE_MAX_AGE_MIN * 60:
            val = float(kv["session_basis"])
    except Exception:
        val = None
    _cloud_basis_cache[root] = (time.time(), val)
    return val


def market_refs(root, yf, folder, args):
    """Index level and index-to-futures gap, both from same-time prices."""
    cfg = CONFIG[root]
    idx = _bars(yf, cfg["index"])
    if not idx:
        raise ValueError("no index prices")
    spot = idx[max(idx)]
    try:
        raw_basis, _ = matched(_bars(yf, cfg["fut"]), idx, lambda f, i: f - i)
        threshold = args.drift if args.drift is not None else (5.0 if root == "NQ" else 1.5)
        basis, changed = hold(root, folder, "session_basis", raw_basis, threshold)
        if changed:
            log("%s: futures gap set to %+.2f" % (root, basis))
    except Exception as ex:
        basis = load_state(root, folder).get("session_basis", args.basis or None)
        if basis is None:
            raise ValueError("cannot work out the futures gap (%s)" % ex)
        log("%s: using the saved futures gap %+.2f (%s)" % (root, basis, ex))
        raw_basis, changed = basis, False
    try:
        fut = _last_price(yf, cfg["fut"])
    except Exception:
        fut = None
    if not getattr(args, "export_pos", None):
        cb = cloud_basis(root)          # laptop: the cloud's gap, so both put every strike at the same ES price
        if cb is not None:
            basis = cb
    return idx, spot, fut, raw_basis, basis, changed


def etf_ratio(root, yf, folder, sym, idx):
    """Index points per ETF dollar, from same-time prices. Returns (ratio, ETF price, time of that price)."""
    etf = _bars(yf, sym)
    raw, last_t = matched(idx, etf, lambda i, e: i / e)
    ratio, _ = hold(root, folder, "ratio_" + sym, raw, raw * 0.0002)
    return ratio, etf[last_t], last_t


# ----------------------------------------------------------------------------- output
def write_feed(folder, root, expiry, spot, fut, raw_basis, session_basis, basis_refreshed,
               underlying_px, scale_ratio, data_ts, res, source):
    folder.mkdir(parents=True, exist_ok=True)

    # Load previous strike state cache to compute dealer position contract changes
    state_file = folder / (".state_%s.json" % root)
    prev_state = {}
    if state_file.exists():
        try:
            prev_state = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            prev_state = {}
    if prev_state.get("_expiry") != str(expiry):
        prev_state = {}

    new_state = {"_expiry": str(expiry)}

    now_utc_str = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    data_ts_str = data_ts or now_utc_str

    lines = [
        "# GarudaOptionsIV feed - written by garuda_options_feed.py",
        "updated_utc,%s" % now_utc_str,
        "data_timestamp_utc,%s" % data_ts_str,
        "root,%s" % root,
        "source,%s" % source,
        "expiry,%s" % expiry,
        "underlying_price,%.2f" % (underlying_px or spot),
        "spot_index,%.2f" % spot,
        "futures,%s" % ("%.2f" % fut if fut else ""),
        "basis,%.2f" % raw_basis,
        "session_basis,%.2f" % session_basis,
        "basis_refreshed,%s" % ("true" if basis_refreshed else "false"),
        "scale_ratio,%.4f" % scale_ratio,
        "iv_pct,%.3f" % res["iv_pct"],
        "straddle_1d,%.3f" % res["straddle_1d"],
        "straddle_now,%.3f" % res["straddle_now"],
        "total_gex_m,%.2f" % res.get("total_gex_m", 0.0),
        "total_gex_abs,%.2f" % res.get("total_gex_abs", 0.0),
        "front_gex_m,%.2f" % res.get("front_gex_m", 0.0),
        "total_gex_35d_m,%.2f" % res.get("total_gex_35d_m", 0.0),
        "king_node,%.2f" % res.get("king_node", 0.0),
        "king_val_m,%.2f" % res.get("king_val_m", 0.0),
        "king_front_node,%.2f" % res.get("king_front_node", 0.0),
        "king_front_val_m,%.2f" % res.get("king_front_val_m", 0.0),
        "call_oi_total,%d" % res.get("call_oi_total", 0),
        "put_oi_total,%d" % res.get("put_oi_total", 0),
        "pcr_oi,%.2f" % res.get("pcr_oi", 1.0),
        "call_vol_total,%d" % res.get("call_vol_total", 0),
        "put_vol_total,%d" % res.get("put_vol_total", 0),
    ]

    for item in res["levels"]:
        price, typ, label = item[0], item[1], item[2]
        orig_k = getattr(item, "orig_k", round(price - session_basis, 2))
        idx_k = getattr(item, "idx_k", round(price - session_basis, 2))
        lines.append("level,%.2f,%s,%s,%.2f,%.2f" % (price, typ, label.replace(",", " "), orig_k, idx_k))

    for p_row in res.get("profile", []):
        fut_k, val_m, rel_pct = p_row[0], p_row[1], p_row[2]
        coi = p_row[3] if len(p_row) > 3 else 0
        poi = p_row[4] if len(p_row) > 4 else 0
        cvol = p_row[5] if len(p_row) > 5 else 0
        pvol = p_row[6] if len(p_row) > 6 else 0
        idx_k = p_row[7] if len(p_row) > 7 else round(fut_k - session_basis, 2)
        raw_k = p_row[8] if len(p_row) > 8 else round(idx_k / scale_ratio, 2)
        abs_gex = p_row[9] if len(p_row) > 9 else round(val_m * 1e6, 2)

        # Primary dealer position contracts at this strike (Calls if positive gamma, Puts if negative)
        coi_eff = coi if coi > 0 else cvol
        poi_eff = poi if poi > 0 else pvol
        curr_contracts = coi_eff if val_m >= 0 else poi_eff
        curr_vol = cvol if val_m >= 0 else pvol

        # Strike key tied to fixed underlying option strike, immune to futures basis drift
        strike_key = "%.2f" % raw_k
        prev_entry = prev_state.get(strike_key, {})
        prev_contracts = prev_entry.get("contracts", curr_contracts)
        prev_vol = prev_entry.get("vol", curr_vol)

        delta_oi = curr_contracts - prev_contracts
        delta_vol = curr_vol - prev_vol

        # Intraday flow: when market is actively trading, volume delta shows newly traded contracts
        delta_contracts = delta_vol if (delta_vol != 0 and delta_oi == 0) else delta_oi

        new_state[strike_key] = {
            "contracts": curr_contracts,
            "vol": curr_vol,
            "gex_m": val_m,
            "coi": coi,
            "poi": poi,
            "raw_k": raw_k
        }

        row = "profile,%.2f,%.2f,%.1f,%d,%d,%d,%d,%d,%.2f,%.2f" % (
            fut_k, val_m, rel_pct, coi, poi, cvol, pvol, delta_contracts, raw_k, abs_gex)
        if len(p_row) > 11:      # call gamma / put gamma at this strike ($M per 1%, side-independent)
            row += ",%.2f,%.2f" % (p_row[10], p_row[11])
        lines.append(row)

    try:
        state_file.write_text(json.dumps(new_state), encoding="utf-8")
    except Exception as e:
        log("state_file write failed: %s" % e)

    text = "\n".join(lines) + "\n"
    target_path = folder / ("%s.csv" % root)
    tmp_path = folder / (".%s_%d_%d.tmp" % (root, os.getpid(), time.time_ns()))

    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())

        written = False
        for attempt in range(10):
            try:
                os.replace(str(tmp_path), str(target_path))
                written = True
                break
            except PermissionError:
                time.sleep(0.15)
            except Exception:
                time.sleep(0.15)

        if not written:
            target_path.write_text(text, encoding="utf-8")
            if tmp_path.exists():
                try: tmp_path.unlink()
                except Exception: pass
    except Exception as ex_w:
        log("%s: atomic write error: %s - falling back to direct write" % (root, ex_w))
        target_path.write_text(text, encoding="utf-8")

    if source != "demo":
        record_gex_history(folder, root, res, fut, spot, now_utc_str, data_ts_str, text, source, expiry)

    return target_path


def record_gex_history(folder, root, res, fut, spot, now_utc_str, data_ts_str, csv_text, source, expiry=""):
    """Archive each cycle's GEX + option flow and maintain daily session regime summary in gex_regime_history.csv."""
    try:
        arch = folder / "archive"
        arch.mkdir(parents=True, exist_ok=True)
        now = now_et()
        minute = now.hour * 60 + now.minute
        session = "RTH" if (now.weekday() < 5 and RTH_OPEN <= minute < RTH_CLOSE) else "ETH"
        date_et = str(expiry) if (session == "ETH" and now.hour >= 16 and expiry) else now.strftime("%Y-%m-%d")

        # 1. Keep latest CSV snapshot per (date, session)
        (arch / ("%s_%s_%s.csv" % (root, date_et, session))).write_text(csv_text, encoding="utf-8")

        # Extract key levels
        flip_px, cw1_px, pw1_px = 0.0, 0.0, 0.0
        for item in res.get("levels", []):
            px, typ, lbl = float(item[0]), str(item[1]).lower(), str(item[2]).lower()
            if typ == "flip" and flip_px == 0.0:
                flip_px = px
            elif typ == "callwall" and cw1_px == 0.0:
                cw1_px = px
            elif typ == "putwall" and pw1_px == 0.0:
                pw1_px = px

        tot_gex = float(res.get("total_gex_m", 0.0))
        regime = "+Gamma" if tot_gex > 5.0 else ("-Gamma" if tot_gex < -5.0 else "Flip / Neutral")
        by_size = sorted(res.get("profile", []), key=lambda r: abs(r[1]), reverse=True)
        top_bars = by_size[:12]
        if root in ("ES", "GC") and fut:
            # ES strikes are 5 points apart (gold about 11), so the 12 biggest usually sit on one side of price only:
            # keep the 10 biggest on each side as well, so the trail always shows levels above AND below price
            above = [r for r in by_size if float(r[0]) >= float(fut)][:10]
            below = [r for r in by_size if float(r[0]) < float(fut)][:10]
            top_bars += [r for r in sorted(above + below, key=lambda r: abs(r[1]), reverse=True) if r not in top_bars]
        bars_compact = [[round(float(r[0]), 2), round(float(r[1]), 2), int(r[3]), int(r[4]), int(r[5]), int(r[6])] for r in top_bars]

        # 2. Append compact 2-min intraday flow + top GEX bar snapshot JSONL
        snap_rec = {
            "ts": now_utc_str,
            "data_ts": data_ts_str,
            "sess": session,
            "fut": round(float(fut), 2) if fut else 0.0,
            "spot": round(float(spot), 2) if spot else 0.0,
            "gex_m": round(tot_gex, 2),
            "regime": regime,
            "flip": round(flip_px, 2),
            "king": round(float(res.get("king_node", 0.0)), 2),
            "king_m": round(float(res.get("king_val_m", 0.0)), 2),
            "king_front": round(float(res.get("king_front_node", 0.0)), 2),
            "king_front_m": round(float(res.get("king_front_val_m", 0.0)), 2),
            "gex_35d_m": round(float(res.get("total_gex_35d_m", 0.0)), 2),
            "cw1": round(cw1_px, 2),
            "pw1": round(pw1_px, 2),
            "coi": int(res.get("call_oi_total", 0)),
            "poi": int(res.get("put_oi_total", 0)),
            "pcr": round(float(res.get("pcr_oi", 1.0)), 2),
            "cvol": int(res.get("call_vol_total", 0)),
            "pvol": int(res.get("put_vol_total", 0)),
            "iv": round(float(res.get("iv_pct", 0.0)), 3),
            "top": bars_compact,
            "walls": res.get("walls", []),
            "wv": 3 if res.get("walls") else 0       # 3 = unified 0-7D pure-OI flip, clustered walls & King Node
        }
        with open(arch / ("%s_flow_%s.jsonl" % (root, date_et)), "a", encoding="utf-8") as jf:
            jf.write(json.dumps(snap_rec) + "\n")

        # 3. Upsert daily (date_et, root, session) summary row in gex_regime_history.csv
        hist_file = folder / "gex_regime_history.csv"
        header = "date_et,root,session,open_gex_m,min_gex_m,max_gex_m,last_gex_m,regime,flip,cw1,pw1,call_oi,put_oi,pcr_oi,call_vol,put_vol,iv_pct,futures,source,updated_utc"
        rows_map = {}
        order = []
        if hist_file.exists():
            for ln in hist_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip() or ln.startswith("date_et,"):
                    continue
                parts = ln.split(",")
                if len(parts) >= 8:
                    key = (parts[0].strip(), parts[1].strip(), parts[2].strip())
                    if key not in rows_map:
                        order.append(key)
                    rows_map[key] = parts

        key = (date_et, root, session)
        prev = rows_map.get(key)
        if prev:
            try: open_g = float(prev[3])
            except Exception: open_g = tot_gex
            try: min_g = min(float(prev[4]), tot_gex)
            except Exception: min_g = tot_gex
            try: max_g = max(float(prev[5]), tot_gex)
            except Exception: max_g = tot_gex
        else:
            order.append(key)
            open_g, min_g, max_g = tot_gex, tot_gex, tot_gex

        rows_map[key] = [
            date_et, root, session,
            "%.2f" % open_g, "%.2f" % min_g, "%.2f" % max_g, "%.2f" % tot_gex,
            regime, "%.2f" % flip_px, "%.2f" % cw1_px, "%.2f" % pw1_px,
            str(int(res.get("call_oi_total", 0))), str(int(res.get("put_oi_total", 0))),
            "%.2f" % float(res.get("pcr_oi", 1.0)),
            str(int(res.get("call_vol_total", 0))), str(int(res.get("put_vol_total", 0))),
            "%.2f" % float(res.get("iv_pct", 0.0)),
            "%.2f" % float(fut or spot or 0.0),
            source, now_utc_str
        ]
        order_sorted = sorted(set(order), key=lambda k: (k[0], 0 if k[2] == "ETH" else 1, k[1]))
        out_lines = [header] + [",".join(rows_map[k]) for k in order_sorted]
        hist_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    except Exception as ex_h:
        log("%s: history archive notice: %s" % (root, ex_h))


# ----------------------------------------------------------------------------- data sources
def guard_open_interest(root, folder, expiry, chain):
    """Protect against overnight Yahoo OCC open-interest resets (partial or full zeroing of COI/POI)."""
    cache_file = folder / (".good_oi_%s.json" % root)
    coi_tot = sum(int(e.get("coi") or 0) for e in chain.values())
    poi_tot = sum(int(e.get("poi") or 0) for e in chain.values())

    cached = {}
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            cached = {}

    same_exp = (str(cached.get("expiry") or "") == str(expiry)) and isinstance(cached.get("strikes"), dict)
    prev_coi = int(cached.get("coi_tot") or 0) if same_exp else 0
    prev_poi = int(cached.get("poi_tot") or 0) if same_exp else 0

    coi_wiped = (prev_coi >= 5000 and coi_tot < 0.35 * prev_coi) or coi_tot < 200
    poi_wiped = (prev_poi >= 5000 and poi_tot < 0.35 * prev_poi) or poi_tot < 200

    if same_exp and (coi_wiped or poi_wiped):
        c_strikes = cached["strikes"]
        restored = 0
        for e in chain.values():
            sk = "%.2f" % float(e.get("raw_k") or 0.0)
            prev_e = c_strikes.get(sk)
            if not prev_e:
                continue
            if coi_wiped and int(prev_e.get("coi") or 0) > int(e.get("coi") or 0):
                e["coi"] = float(prev_e["coi"])
                restored += 1
            if poi_wiped and int(prev_e.get("poi") or 0) > int(e.get("poi") or 0):
                e["poi"] = float(prev_e["poi"])
                restored += 1
        if restored > 0:
            log("%s: Yahoo OI reset guard active (coi %d->%d, poi %d->%d) - restored %d strike sides for %s" % (
                root, prev_coi, coi_tot, prev_poi, poi_tot, restored, expiry
            ))
        return

    if coi_tot >= 1000 and poi_tot >= 1000:
        strikes_map = {}
        for e in chain.values():
            sk = "%.2f" % float(e.get("raw_k") or 0.0)
            c_v = int(e.get("coi") or 0)
            p_v = int(e.get("poi") or 0)
            if c_v > 0 or p_v > 0:
                strikes_map[sk] = {"coi": c_v, "poi": p_v}
        try:
            folder.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps({
                "expiry": str(expiry),
                "coi_tot": coi_tot,
                "poi_tot": poi_tot,
                "strikes": strikes_map
            }), encoding="utf-8")
        except Exception as ex:
            log("%s: warning saving good OI cache: %s" % (root, ex))


def _nasdaq_num(val):
    if val is None:
        return None
    s = str(val).replace(",", "").strip()
    if not s or s == "--" or s.lower() == "nan":
        return None
    try:
        return float(s)
    except Exception:
        return None


def merge_nasdaq_chain(root, sym, exp_s, scale, chain):
    """Fetch complete OCC OI/Volume from free Nasdaq public API and patch Yahoo's missing strike holes."""
    try:
        import urllib.request
        clean_sym = sym.lstrip("^").upper()
        cls = "index" if sym.startswith("^") else "etf"
        url = (
            "https://api.nasdaq.com/api/quote/%s/option-chain?assetclass=%s&money=all&limit=1000&fromdate=%s&todate=%s"
            % (clean_sym, cls, exp_s, exp_s)
        )
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Origin": "https://www.nasdaq.com",
            "Referer": "https://www.nasdaq.com/",
        })
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
        rows = [r for r in ((payload.get("data") or {}).get("table", {}).get("rows", []) or []) if r.get("strike")]
        if not rows:
            return False

        nq_coi_tot = sum(int(_nasdaq_num(r.get("c_Openinterest")) or 0) for r in rows)
        nq_poi_tot = sum(int(_nasdaq_num(r.get("p_Openinterest")) or 0) for r in rows)
        if nq_coi_tot < 500 or nq_poi_tot < 500:
            return False

        by_raw = {}
        for k, e in chain.items():
            rk = float(e.get("raw_k") or 0.0)
            if rk > 0:
                by_raw[round(rk, 2)] = e

        patched = 0
        for r in rows:
            raw_k = _nasdaq_num(r.get("strike"))
            if raw_k is None or raw_k <= 0:
                continue
            rk_key = round(raw_k, 2)
            e = by_raw.get(rk_key)
            if e is None:
                k = round(raw_k * scale, 4)
                e = chain.setdefault(k, {"c": None, "p": None, "coi": 0.0, "poi": 0.0, "cvol": 0.0, "pvol": 0.0, "raw_k": raw_k})
                by_raw[rk_key] = e

            coi = _nasdaq_num(r.get("c_Openinterest"))
            poi = _nasdaq_num(r.get("p_Openinterest"))
            cvol = _nasdaq_num(r.get("c_Volume"))
            pvol = _nasdaq_num(r.get("p_Volume"))
            if coi is not None and coi >= 0:
                if coi > 0 or e["coi"] == 0:
                    if coi != e["coi"]:
                        patched += 1
                    e["coi"] = coi
            if poi is not None and poi >= 0:
                if poi > 0 or e["poi"] == 0:
                    if poi != e["poi"]:
                        patched += 1
                    e["poi"] = poi
            if cvol is not None and cvol > e["cvol"]:
                e["cvol"] = cvol
            if pvol is not None and pvol > e["pvol"]:
                e["pvol"] = pvol

            for side, prefix in (("c", "c_"), ("p", "p_")):
                if e[side] is None:
                    b = _nasdaq_num(r.get(prefix + "Bid"))
                    a = _nasdaq_num(r.get(prefix + "Ask"))
                    last = _nasdaq_num(r.get(prefix + "Last"))
                    if b is not None and a is not None and a > 0 and a >= b:
                        e[side] = ((a + b) / 2.0) * scale
                    elif last is not None and last > 0:
                        e[side] = last * scale

        log("%s: Nasdaq free OI feed synced %d rows (COI=%d, POI=%d, patched=%d)" % (
            root, len(rows), nq_coi_tot, nq_poi_tot, patched
        ))
        return True
    except Exception as ex:
        log("%s: Nasdaq overlay notice (%s)" % (root, ex))
        return False


# ----------------------------------------------------------------------------- dealer positioning: every expiry, index + ETF
# Walls, gamma strikes, flip and the GEX profile are built from ALL expiries up to --pos-days (default 35) of the real
# index chain (NDX / SPX) PLUS the ETF chain (QQQ / SPY, converted to index points), from CBOE's free delayed quotes
# (15 min delay, full open interest). IV, straddle and 16-delta levels still come from the nearest expiry as before.
# If CBOE cannot be reached the old single-expiry levels are kept.
POS_CHAINS = {"NQ": [("_NDX", True), ("QQQ", False)], "ES": [("_SPX", True), ("SPY", False)], "GC": [("GLD", False)]}
POS_STEP = {"NQ": 50.0, "ES": 5.0}       # index strike grid the ETF strikes are bucketed onto (50pt eliminates NQ 25pt toothpicks)


def _cboe_json(sym):
    import urllib.request
    url = "https://cdn.cboe.com/api/global/delayed_quotes/options/%s.json" % sym
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Origin": "https://www.cboe.com",
        "Referer": "https://www.cboe.com/",
    })
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def _parse_occ(sym):
    """'NDXP261218C21000000' -> (date, call?, strike) or None."""
    s = str(sym or "").strip()
    if len(s) < 16:
        return None
    try:
        strike = int(s[-8:]) / 1000.0
        cp = s[-9]
        ymd = s[-15:-9]
        d = dt.date(2000 + int(ymd[0:2]), int(ymd[2:4]), int(ymd[4:6]))
    except Exception:
        return None
    if cp not in ("C", "P") or strike <= 0:
        return None
    return d, cp == "C", strike


def cboe_positioning(root, spot, args):
    """Every usable option (index + ETF, up to --pos-days) as dicts, or None.
    Laptop: the cloud's chain WITH its dealer side comes first, so the laptop and the cloud archive give the same
    walls / GEX / flip and the GEX history on the chart never switches between two different calculations.
    Implied vol is solved HERE from each option's own bid/ask mid on the same clock the rest of the feed uses
    (trading minutes, 252 days): CBOE's own iv column uses a different clock and made 0DTE vol look ~2x too high."""
    if spot is None or spot <= 0 or root not in POS_CHAINS:
        return None
    if not getattr(args, "export_pos", None) and not getattr(args, "demo", False):
        pos = cloud_positioning(root, args, quiet=True)
        if pos and pos.get("dealer_from_cloud"):
            return pos
    now = now_et()
    today = now.date()
    max_days = max(1, int(getattr(args, "pos_days", 35)))
    opts, used = [], []
    for sym, is_index in POS_CHAINS[root]:
        try:
            js = _cboe_json(sym)
            data = js.get("data") or {}
            rows = data.get("options") or []
            px = _num(data.get("current_price")) or _num(data.get("close")) or _num(data.get("prev_day_close"))
            if not rows or not px:
                log("%s: CBOE %s returned no chain" % (root, sym))
                continue
            scale = 1.0 if is_index else spot / px       # index points per underlying point
            if root == "GC":                             # gold: the ratio measured from same-minute prices
                scale = load_state(root, Path(args.out)).get("ratio_" + sym) or scale
            by_exp = {}
            for r in rows:
                occ = r.get("option")
                parsed = _parse_occ(occ)
                if parsed is None:
                    continue
                d, call, k_raw = parsed
                dte = (d - today).days
                if dte < 0 or dte > max_days:
                    continue
                if abs(k_raw - px) / px > 0.10:
                    continue
                mins = minutes_to_expiry(now, d)
                if mins <= 0:
                    continue
                bid = _num(r.get("bid")) or 0.0
                ask = _num(r.get("ask")) or 0.0
                mid = (bid + ask) / 2.0 if (ask > bid > 0 or (ask > 0 and bid == 0)) else 0.0
                by_exp.setdefault(d, []).append({
                    "sym": str(occ), "kr": k_raw, "call": call, "dte": dte, "T": years_from_minutes(mins),
                    "oi": _num(r.get("open_interest")) or 0.0, "vol": _num(r.get("volume")) or 0.0,
                    "bid": bid, "ask": ask, "mid": mid, "last": _num(r.get("last_trade_price")) or 0.0})
            n0 = len(opts)
            for d, lst in by_exp.items():
                T = lst[0]["T"]
                # forward from put-call parity at the strikes nearest the price
                pairs = {}
                for o in lst:
                    if o["mid"] > 0:
                        pairs.setdefault(o["kr"], {})["c" if o["call"] else "p"] = o["mid"]
                both = sorted((k for k, v in pairs.items() if "c" in v and "p" in v), key=lambda k: abs(k - px))[:3]
                F = sum(k + pairs[k]["c"] - pairs[k]["p"] for k in both) / len(both) if both else px
                # smile from the out-of-the-money side (calls above F, puts below)
                smile = {}
                for o in lst:
                    if o["mid"] <= 0 or o["call"] != (o["kr"] >= F):
                        continue
                    v = implied_vol(o["mid"], F, o["kr"], T, o["call"])
                    if v is not None and 0.03 <= v <= 3.0:
                        smile[o["kr"]] = v
                if len(smile) < 3:
                    continue
                ks = sorted(smile)
                for o in lst:
                    if o["oi"] <= 0 and o["vol"] <= 0:
                        continue
                    iv = smile.get(o["kr"])
                    if iv is None:
                        kn = min(ks, key=lambda k: abs(k - o["kr"]))
                        iv = smile[kn]
                    opts.append({"sym": o["sym"], "k": o["kr"] * scale, "T": T, "iv": iv, "call": o["call"],
                                 "oi": o["oi"], "vol": o["vol"], "mult": 100.0 / scale, "dte": o["dte"],
                                 "bid": o["bid"], "ask": o["ask"], "last": o["last"],
                                 "atm": abs(o["kr"] - F) / F, "fwd": F * scale})
            used.append("%s(%d)" % (sym.lstrip("_"), len(opts) - n0))
        except Exception as ex:
            log("%s: CBOE %s not available (%s)" % (root, sym, ex))
    if len(opts) < 40:
        # CBOE blocks some connections (Cloudflare "you have been blocked"): use the chain the cloud feed fetched
        return cloud_positioning(root, args)
    log("%s: positioning from CBOE %s, expiries up to %d days" % (root, " + ".join(used), max_days))
    return {"opts": opts, "src": "+".join(u.split("(")[0] for u in used)}


# ---- CBOE chain shared through the cloud feed (GitHub: shanaih-gex-feed, branch "live")
CLOUD_POS_URL = "https://raw.githubusercontent.com/shaksham1511-max/shanaih-gex-feed/live/pos_%s.json.gz"
CLOUD_POS_MAX_AGE_MIN = 30
_POS_KEYS = ("sym", "k", "iv", "call", "oi", "vol", "mult", "bid", "ask", "last", "atm", "fwd", "pos")   # pos = dealer side the cloud learned


CLOUD_FILE_URL = "https://raw.githubusercontent.com/shaksham1511-max/shanaih-gex-feed/live/%s"
CLOUD_FILE_MAX_AGE_MIN = 20


def _last_key(text):
    """first field of the last data line (unix seconds in VIX.csv, the date in IVHIST.csv)"""
    for ln in reversed(text.strip().splitlines()):
        if ln and ln[0].isdigit():
            return ln.split(",")[0]
    return ""


def cloud_file(folder, name, fresh_by_stamp, max_age_min=CLOUD_FILE_MAX_AGE_MIN, compare_stamp=False):
    """Laptop side: copy the cloud feed's finished file from GitHub live branch.
    True when the local file was replaced."""
    import urllib.request
    try:
        req = urllib.request.Request(CLOUD_FILE_URL % name + "?t=%d" % int(time.time()),
                                     headers={"User-Agent": "shanaih-feed", "Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            text = resp.read().decode("utf-8")
        target = folder / name
        if fresh_by_stamp:
            made = None
            made_str = ""
            for ln in text.splitlines()[:6]:
                if ln.startswith("updated_utc,"):
                    made_str = ln.split(",", 1)[1].strip()
                    made = dt.datetime.strptime(made_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
            if made is None:
                return False
            age = (dt.datetime.now(dt.timezone.utc) - made).total_seconds() / 60.0
            if max_age_min is not None and age > max_age_min:
                log("%s: cloud copy is %.0f min old - not used" % (name, age))
                return False
            if compare_stamp and target.exists():
                mine = target.read_text(encoding="utf-8", errors="replace")
                mine_str = ""
                for ln in mine.splitlines()[:6]:
                    if ln.startswith("updated_utc,"):
                        mine_str = ln.split(",", 1)[1].strip()
                if mine_str == made_str and mine == text:
                    return False
            tag = "%.0f min old" % age
        else:
            mine = target.read_text(encoding="utf-8") if target.exists() else ""
            if _last_key(text) <= _last_key(mine):
                return False
            tag = "newer than ours"
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / (name + ".cloud.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(str(tmp), str(target))
        log("%s <- cloud feed (%s)" % (name, tag))
        return True
    except Exception as ex:
        log("%s: cloud copy not reachable either (%s)" % (name, ex))
        return False


def export_positioning(folder, root, pos, today):
    """Cloud side: save the CBOE options it just used, so a machine CBOE blocks can use the same chain."""
    import gzip
    try:
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for o in pos["opts"]:
            r = [o.get(k, 0.0) for k in _POS_KEYS]
            r.append((today + dt.timedelta(days=int(o["dte"]))).isoformat())    # expiry date
            rows.append(r)
        doc = {"utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "root": root,
               "walls_fixed": pos.get("walls_fixed"),
               "src": pos["src"], "keys": list(_POS_KEYS) + ["exp"], "rows": rows}
        with gzip.open(folder / ("pos_%s.json.gz" % root), "wt", encoding="utf-8") as f:
            json.dump(doc, f, separators=(",", ":"))
    except Exception as ex:
        log("%s: positioning not exported (%s)" % (root, ex))


_cloud_pos_said = {}


def cloud_positioning(root, args, quiet=False):
    """Laptop side: the cloud feed's CBOE chain, if it is fresh. None if it is missing or older than 30 minutes."""
    import gzip
    import urllib.request
    try:
        req = urllib.request.Request(CLOUD_POS_URL % root, headers={"User-Agent": "shanaih-feed"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            doc = json.loads(gzip.decompress(resp.read()).decode("utf-8"))
        made = dt.datetime.strptime(doc["utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
        age = (dt.datetime.now(dt.timezone.utc) - made).total_seconds() / 60.0
        if age > CLOUD_POS_MAX_AGE_MIN:
            if not quiet or _cloud_pos_said.get(root) != "old":
                log("%s: cloud CBOE chain is %.0f min old - not used" % (root, age))
            _cloud_pos_said[root] = "old"
            return None
        now = now_et()
        today = now.date()
        keys = doc["keys"]
        opts = []
        for r in doc["rows"]:
            o = dict(zip(keys, r))
            exp = dt.date.fromisoformat(o.pop("exp"))
            mins = minutes_to_expiry(now, exp)       # time left measured NOW, not when the cloud fetched it
            if mins <= 0:
                continue
            o["T"] = years_from_minutes(mins)
            o["dte"] = (exp - today).days
            opts.append(o)
        if len(opts) < 40:
            return None
        if not quiet:
            log("%s: positioning from the cloud's CBOE chain (%s, %.0f min old) - CBOE blocks this connection" % (root, doc.get("src", ""), age))
        elif _cloud_pos_said.get(root) != "ok":
            log("%s: walls / GEX / flip from the cloud's CBOE chain and dealer side (%.0f min old) - same as the cloud archive" % (root, age))
        _cloud_pos_said[root] = "ok"
        # the cloud sees the tape every 5 minutes, also while this machine is off: use ITS dealer side, so the
        # laptop and the cloud archive give the same walls / flip / GEX (only the flip is re-measured at the live price)
        return {"opts": opts, "src": "cloud " + doc.get("src", ""), "dealer_from_cloud": "pos" in keys,
                "walls_fixed": doc.get("walls_fixed")}
    except Exception as ex:
        if not quiet or _cloud_pos_said.get(root) != "err":
            log("%s: cloud CBOE chain not available (%s)" % (root, ex))
        _cloud_pos_said[root] = "err"
        return None


# ---- dealer side, learned from the tape instead of assumed
# Every refresh, the NEW volume of each option is classified by where it traded: at the ask = customers bought
# (dealers sold), at the bid = customers sold (dealers bought), in between = split. That flow is
#   (a) added to today's dealer position on top of open interest (OI only catches up the next morning), and
#   (b) accumulated per option to learn who really holds the open interest. The classic assumption (dealers long
#       calls, short puts) is only the starting guess; it fades as real flow is observed.
FLOW_PRIOR = 0.5     # weight of the classic guess, in units of open interest


def _flow_state_path(folder, root):
    return folder / (".flow_%s.json" % root)


def update_flow(folder, root, opts):
    path = _flow_state_path(folder, root)
    try:
        st = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        st = {}
    prev = st.get("o", {})
    new = {}
    classified = 0.0
    for o in opts:
        s = prev.get(o["sym"], {})
        pvol, poi = s.get("v", None), s.get("oi", None)
        buy, sell = s.get("b", 0.0), s.get("s", 0.0)          # customer buys / sells learned so far
        tb, ts = s.get("tb", 0.0), s.get("ts", 0.0)           # since the last open-interest update
        if poi is not None and abs(o["oi"] - poi) > 0.5:      # new open interest published: today's flow is in it now
            tb, ts = 0.0, 0.0
        if pvol is None or o["vol"] < pvol:
            inc = o["vol"]                                    # first look, or a new trading day
        else:
            inc = o["vol"] - pvol
        if inc > 0:
            bid, ask, last = o["bid"], o["ask"], o["last"]
            if ask > bid > 0 and last > 0:
                f = min(1.0, max(0.0, (last - bid) / (ask - bid)))   # 1 = at the ask (customer bought)
                buy += inc * f; sell += inc * (1.0 - f)
                tb += inc * f; ts += inc * (1.0 - f)
                classified += inc
        # decay old evidence slowly (about 10 trading days of memory)
        buy *= 0.999; sell *= 0.999
        new[o["sym"]] = {"v": o["vol"], "oi": o["oi"], "b": round(buy, 2), "s": round(sell, 2), "tb": round(tb, 2), "ts": round(ts, 2)}
        prior = 1.0 if o["call"] else -1.0                    # classic guess: dealers long calls, short puts
        sign = (prior * FLOW_PRIOR * o["oi"] + (sell - buy)) / (FLOW_PRIOR * o["oi"] + sell + buy) if (o["oi"] > 0 or sell + buy > 0) else prior
        sign = max(-1.0, min(1.0, sign))
        o["pos"] = sign * o["oi"] + (ts - tb)                 # dealer contracts: + long, - short
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"o": new}), encoding="utf-8")
        os.replace(str(tmp), str(path))
    except Exception as ex:
        log("%s: flow state not saved (%s)" % (root, ex))
    return classified


def _signed_gex(opts, sx, max_dte=None, pure_oi=True):
    t = 0.0
    for o in opts:
        if max_dte is not None and o["dte"] > max_dte:
            continue
        pos = (o["oi"] if o["call"] else -o["oi"]) if pure_oi else o["pos"]
        t += b76_gamma(sx, o["k"], o["T"], o["iv"]) * pos * sx * sx * 0.01 * o["mult"]
    return t


def find_flip(opts, spot, max_dte, pure_oi=True, pct=0.12):
    """Primary zero-gamma crossing (- to + preferred) nearest current price within +-pct (default +-12%)."""
    if spot <= 0:
        return None
    n_steps = int(2.0 * pct / 0.0005) + 1
    grid = [spot * (1.0 - pct + 0.0005 * i) for i in range(n_steps)]
    vals = [_signed_gex(opts, x, max_dte, pure_oi=pure_oi) for x in grid]
    pos_roots = []
    any_roots = []
    for i in range(len(grid) - 1):
        g1, g2 = vals[i], vals[i + 1]
        if g1 == 0 or g1 * g2 < 0:
            r = grid[i] if g1 == 0 else grid[i] + (grid[i + 1] - grid[i]) * abs(g1) / (abs(g1) + abs(g2))
            any_roots.append(r)
            if g2 > g1:
                pos_roots.append(r)
    cands = pos_roots if pos_roots else any_roots
    return min(cands, key=lambda r: abs(r - spot)) if cands else None


def log_flip(folder, root, fut, flip_fut, gex_m):
    try:
        p = folder / ("flip_log_%s.csv" % root)
        new = not p.exists()
        with open(p, "a", encoding="utf-8") as f:
            if new:
                f.write("utc,futures,flip,net_gex_m\n")
            f.write("%s,%.2f,%s,%.2f\n" % (dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), fut,
                                          ("%.2f" % flip_fut) if flip_fut else "", gex_m))
    except Exception:
        pass


def session_open_price(folder, root, sess, fut):
    """The session's first archived futures price (the open), else the current price."""
    try:
        p = Path(folder) / "archive" / ("%s_flow_%s.jsonl" % (root, sess))
        with open(p, encoding="utf-8") as fh:
            first = [json.loads(ln) for ln in fh if ln.strip()]
        first.sort(key=lambda r: r.get("ts", ""))
        for r in first:
            if r.get("fut"):
                return float(r["fut"])
    except Exception:
        pass
    return float(fut) if fut else 0.0


def apply_positioning(root, res, pos, spot, basis, top=2, folder=None, fut=None, keep_theta=False):
    """Unified 0-7D Pure-OI Flip + Regime, Skylit-clustered Call/Put Walls, and King Node (Front + 0-7D)."""
    opts = pos["opts"]
    sx0 = (fut - basis) if (fut and spot and abs((fut - basis) - spot) / spot <= 0.05) else spot
    from_cloud = bool(pos.get("dealer_from_cloud"))
    classified = update_flow(folder, root, opts) if (folder is not None and not from_cloud) else 0.0
    for o in opts:
        if "pos" not in o or folder is None and not from_cloud:
            o["pos"] = o["oi"] if o["call"] else -o["oi"]

    # Choose active intraday gamma horizon: 0-7 DTE (expand to 14 DTE only if fewer than 2 expiries available)
    dtes_7 = {o["dte"] for o in opts if o["dte"] <= 7}
    book_dte = 7 if len(dtes_7) >= 2 else 14
    book_opts = [o for o in opts if o["dte"] <= book_dte] or list(opts)
    front_dte = min(o["dte"] for o in book_opts)
    front_opts = [o for o in book_opts if o["dte"] == front_dte]

    step = POS_STEP.get(root, 5.0)
    if root == "GC":
        step = 100.0 / opts[0]["mult"]       # one GLD dollar in gold points: every row is a real GLD strike

    def _agg_buckets(subset):
        bks = {}
        for o in subset:
            b = round(round(o["k"] / step) * step, 2)
            e = bks.setdefault(b, {"cg": 0.0, "pg": 0.0, "net": 0.0, "coi": 0.0, "poi": 0.0, "cvol": 0.0, "pvol": 0.0})
            g1 = b76_gamma(sx0, o["k"], o["T"], o["iv"]) * sx0 * sx0 * 0.01 * o["mult"]
            oi_signed = o["oi"] if o["call"] else -o["oi"]
            e["net"] += g1 * oi_signed
            if o["call"]:
                e["cg"] += g1 * o["oi"]; e["coi"] += o["oi"]; e["cvol"] += o["vol"]
            else:
                e["pg"] += g1 * o["oi"]; e["poi"] += o["oi"]; e["pvol"] += o["vol"]
        return bks

    buckets = _agg_buckets(book_opts)
    front_buckets = _agg_buckets(front_opts)
    if len(buckets) < 10:
        return res, False

    # Tight Skylit-style cluster window around spot (+-4.5%, fallback +-7.5% if sparse)
    win_buckets = {b: e for b, e in buckets.items() if abs(b - sx0) / sx0 <= 0.045}
    if len(win_buckets) < 20:
        win_buckets = {b: e for b, e in buckets.items() if abs(b - sx0) / sx0 <= 0.075}
    if not win_buckets:
        win_buckets = buckets
    win_front = {b: e for b, e in front_buckets.items() if abs(b - sx0) / sx0 <= 0.045} or front_buckets

    # Unified regime + net GEX + Flip all from exact same Pure-OI book_opts curve
    tot_book = _signed_gex(book_opts, sx0, max_dte=book_dte, pure_oi=True)
    tot_front = sum(e["net"] for e in front_buckets.values())
    tot_35d = _signed_gex(opts, sx0, max_dte=None, pure_oi=True)
    flip = find_flip(book_opts, sx0, book_dte, pure_oi=True, pct=0.12)

    # Dynamic Skylit-style Call Walls (+Net GEX) and Put Walls (-Net GEX) in the active window
    pos_strikes = sorted(((e["net"], b) for b, e in win_buckets.items() if e["net"] > 0), reverse=True)
    if len(pos_strikes) < top:
        pos_strikes = sorted(((e["cg"], b) for b, e in win_buckets.items() if b >= sx0 - step and e["cg"] > 0), reverse=True)
    cw_list = [b for _, b in pos_strikes[:top]]

    neg_strikes = sorted(((e["net"], b) for b, e in win_buckets.items() if e["net"] < 0))
    if len(neg_strikes) >= top:
        pw_list = [b for _, b in neg_strikes[:top]]
    elif len(neg_strikes) == 1:
        extra_pw = [b for _, b in sorted(((e["pg"], b) for b, e in win_buckets.items() if b <= sx0 + step and b != neg_strikes[0][1]), reverse=True)][:top - 1]
        pw_list = [neg_strikes[0][1]] + extra_pw
    else:
        pw_list = [b for _, b in sorted(((e["pg"], b) for b, e in win_buckets.items() if b <= sx0 + step and e["pg"] > 0), reverse=True)[:top]]

    # King Node: max |Net GEX| in 0-7D window AND on Front Expiration (Skylit style)
    king_b, king_e = max(win_buckets.items(), key=lambda kv: abs(kv[1]["net"]))
    king_m = round(king_e["net"] / 1e6, 2)
    fking_b, fking_e = max(win_front.items(), key=lambda kv: abs(kv[1]["net"]))
    fking_m = round(fking_e["net"] / 1e6, 2)

    levels = []
    walls = []
    placed = {}
    for i, b in enumerate(cw_list):
        net_m = win_buckets[b]["net"] / 1e6
        lbl = "Call wall %d (%+.0fM)" % (i + 1, net_m)
        if abs(b - king_b) < 1e-6:
            lbl = "King ★ + " + lbl
        placed[round(b, 2)] = (b, "callwall", lbl)
        walls.append([round(b + basis, 2), round(net_m, 2), 1])
    for i, b in enumerate(pw_list):
        net_m = win_buckets[b]["net"] / 1e6
        lbl = "Put wall %d (%+.0fM)" % (i + 1, net_m)
        if abs(b - king_b) < 1e-6:
            lbl = "King ★ + " + lbl
        if round(b, 2) in placed:
            placed[round(b, 2)] = (b, placed[round(b, 2)][1], placed[round(b, 2)][2] + " / " + lbl)
        else:
            placed[round(b, 2)] = (b, "putwall", lbl)
        walls.append([round(b + basis, 2), round(net_m, 2), -1])

    if round(king_b, 2) not in placed:
        ktype = "gexpos" if king_e["net"] >= 0 else "gexneg"
        placed[round(king_b, 2)] = (king_b, ktype, "King Node ★ (%+.0fM)" % king_m)
    if round(fking_b, 2) not in placed:
        ftype = "gexpos" if fking_e["net"] >= 0 else "gexneg"
        placed[round(fking_b, 2)] = (fking_b, ftype, "Front King ★ (%+.0fM)" % fking_m)
    else:
        _, kt, kl = placed[round(fking_b, 2)]
        if abs(fking_b - king_b) >= 1e-6 and "Front King" not in kl:
            placed[round(fking_b, 2)] = (fking_b, kt, kl + " + Front King ★")

    for b in placed:
        levels.append(placed[b])

    res["walls"] = walls
    res["king_node"] = round(king_b + basis, 2)
    res["king_val_m"] = king_m
    res["king_front_node"] = round(fking_b + basis, 2)
    res["king_front_val_m"] = fking_m
    res["front_gex_m"] = round(tot_front / 1e6, 2)
    res["total_gex_35d_m"] = round(tot_35d / 1e6, 2)

    # IV and straddle from the REAL index options (NDX / SPX), not the ETF proxy: nearest expiry with 2h+ left
    try:
        idx_opts = [o for o in opts if abs(o["mult"] - 100.0) < 1e-6 and o["T"] * DAY_MIN * TRADING_DAYS >= 120]
        if idx_opts:
            dmin = min(o["dte"] for o in idx_opts)
            near = [o for o in idx_opts if o["dte"] == dmin]
            ks = sorted(set(round(o["k"], 2) for o in near), key=lambda k: abs(k - near[0]["fwd"]))[:2]
            ivs = [o["iv"] for o in near if round(o["k"], 2) in ks]
            if len(ivs) >= 2:
                iv_atm = sum(ivs) / len(ivs)
                if 0.04 <= iv_atm <= 1.5:
                    T0 = min(o["T"] for o in near)
                    res["iv_pct"] = iv_atm * 100.0
                    res["straddle_1d"] = straddle_price(sx0, 1.0 / TRADING_DAYS, iv_atm)
                    res["straddle_now"] = straddle_price(sx0, T0, iv_atm)
                    res["iv_src"] = "index"
    except Exception as ex_iv:
        log("%s: index IV not used (%s)" % (root, ex_iv))

    if flip is not None:
        levels.append((flip, "flip", "Gamma flip (0-%dd OI)" % book_dte))

    merged, order = {}, []
    if keep_theta:
        for lt in res["levels"]:
            if lt[1] not in ("maxpain", "delta"):
                continue
            lab = " + ".join(x for x in str(lt[2]).split(" + ") if "wall" not in x and "Gamma" not in x) or lt[2]
            key = round(lt[0], 2)
            merged[key] = [key, lt[1], lab, getattr(lt, "orig_k", lt[0]), getattr(lt, "idx_k", lt[0] - basis)]
            order.append(key)
    for p, t, lab in levels:
        key = round(p + basis, 2)
        if key in merged:
            merged[key][2] += " + " + lab
        else:
            merged[key] = [key, t, lab, round(p, 2), round(p, 2)]
            order.append(key)
    res["levels"] = [LevelTuple(merged[k][0], merged[k][1], merged[k][2], merged[k][3], merged[k][4]) for k in order]

    win_net = [(e["net"], b) for b, e in win_buckets.items()]
    max_abs = max((abs(g) for g, _ in win_net), default=1.0) or 1.0
    profile = []
    for g, b in sorted(win_net, key=lambda x: x[1]):
        e = win_buckets[b]
        profile.append((round(b + basis, 2), round(g / 1e6, 2), round(g / max_abs * 100.0, 1),
                        int(e["coi"]), int(e["poi"]), int(e["cvol"]), int(e["pvol"]), b, b, round(g, 2),
                        round(e["cg"] / 1e6, 2), round(e["pg"] / 1e6, 2)))
    res["profile"] = profile
    res["total_gex_m"] = round(tot_book / 1e6, 2)
    res["total_gex_abs"] = round(tot_book, 2)
    coi = sum(e["coi"] for e in buckets.values()); poi = sum(e["poi"] for e in buckets.values())
    res["call_oi_total"] = int(coi); res["put_oi_total"] = int(poi)
    res["pcr_oi"] = round(poi / coi, 2) if coi > 0 else 1.0
    res["call_vol_total"] = int(sum(e["cvol"] for e in buckets.values()))
    res["put_vol_total"] = int(sum(e["pvol"] for e in buckets.values()))
    if folder is not None and fut:
        log_flip(folder, root, fut, (flip + basis) if flip else None, res["total_gex_m"])
    log("%s: flip %s | 0-%dd OI %+.0fM | King ★ %.2f (%+.0fM) | FrontKing %.2f (%+.0fM)" % (
        root, ("%.2f" % (flip + basis)) if flip else "none within 12%", book_dte,
        tot_book / 1e6, king_b + basis, king_m, fking_b + basis, fking_m))
    return res, True


def flip_report(folder, roots):
    """Does the flip work? Futures move more (2-minute absolute change) below the flip than above it, if it is right."""
    for root in roots:
        p = folder / ("flip_log_%s.csv" % root)
        if not p.exists():
            print("%s: no flip_log yet" % root)
            continue
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines()[1:]:
            a = line.split(",")
            if len(a) >= 3 and a[2]:
                try:
                    rows.append((dt.datetime.strptime(a[0], "%Y-%m-%dT%H:%M:%SZ"), float(a[1]), float(a[2])))
                except ValueError:
                    pass
        below, above = [], []
        for (t0, f0, fl), (t1, f1, _) in zip(rows, rows[1:]):
            if (t1 - t0).total_seconds() > 600:
                continue
            (below if f0 < fl else above).append(abs(f1 - f0))
        if len(below) < 30 or len(above) < 30:
            print("%s: not enough data yet (%d below / %d above the flip) - let it run a few sessions" % (root, len(below), len(above)))
            continue
        mb, ma = sum(below) / len(below), sum(above) / len(above)
        print("%s: avg move per refresh  below flip %.2f pts (%d)  |  above flip %.2f pts (%d)  ->  ratio %.2f  (%s)" % (
            root, mb, len(below), ma, len(above), mb / ma if ma > 0 else 0,
            "flip WORKS: price is wilder below it" if mb > ma * 1.15 else "flip NOT confirmed yet"))


def _last_price(yf, sym):
    t = yf.Ticker(sym)
    try:
        closes = t.history(period="2d", interval="1m")["Close"].dropna()
        if len(closes) > 0:
            return float(closes.iloc[-1])
    except Exception:
        pass
    try:
        fi = t.fast_info
        for key in ("last_price", "lastPrice"):
            try:
                v = _num(fi[key])
            except Exception:
                v = None
            if v:
                return v
    except Exception:
        pass
    h = t.history(period="5d")
    return float(h["Close"].dropna().iloc[-1])


def fetch_yahoo(root, args):
    try:
        import yfinance as yf
    except ImportError:
        raise SystemExit("yfinance is not installed. Run:  pip install yfinance tzdata")
    cfg = CONFIG[root]
    if root == "GC":
        cfg["fut"] = cfg["index"] = gold_contract()
    folder = Path(args.out)
    reset_old_bar_scale(root, folder)
    idx, spot, fut, raw_basis, session_basis, basis_refreshed = market_refs(root, yf, folder, args)

    now = now_et()
    last_err = None
    for sym, scale in cfg["chains"]:
        try:
            t = yf.Ticker(sym)
            exps = list(t.options)
            if not exps:
                raise ValueError("no expiries")

            if scale is None:
                sc, underlying_px, _ = etf_ratio(root, yf, folder, sym, idx)
            else:
                sc, underlying_px = scale, spot

            exp_s, exp_d = pick_expiry(exps, now, args.min_minutes)
            T = years_from_minutes(minutes_to_expiry(now, exp_d))
            ch = t.option_chain(exp_s)

            # Extract newest trade date from options
            data_ts = None
            try:
                dates = []
                for df_c in [ch.calls, ch.puts]:
                    if "lastTradeDate" in df_c.columns:
                        v = df_c["lastTradeDate"].dropna()
                        if len(v) > 0:
                            dates.append(v.max())
                if dates:
                    latest = max(dates)
                    if hasattr(latest, "tz_convert"):
                        data_ts = latest.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
                    else:
                        data_ts = str(latest)
            except Exception:
                data_ts = None

            chain = normalize_chain(ch.calls.to_dict("records"), ch.puts.to_dict("records"), sc)
            used_nq = merge_nasdaq_chain(root, sym, exp_s, sc, chain)
            guard_open_interest(root, folder, exp_s, chain)
            res = compute_feed(chain, spot, T, session_basis, args.top, scale=sc)
            src = ("nasdaq+yahoo:" if used_nq else "yahoo:") + sym
            if not getattr(args, "no_cboe", False):
                try:
                    pos = cboe_positioning(root, spot, args)
                    if pos:
                        res, ok = apply_positioning(root, res, pos, spot, session_basis, args.top, folder, fut)
                        if ok and getattr(args, "export_pos", None) and not pos.get("dealer_from_cloud"):
                            export_positioning(Path(args.export_pos), root, pos, now_et().date())   # cloud side
                        if ok:
                            src += " + walls:cboe " + pos["src"] + (" + iv:index" if res.get("iv_src") == "index" else "")
                            if res.get("walls"):
                                src += " + walls:0-7d_oi + king"
                            marker = folder / (".pos_v1_%s" % root)
                            if not marker.exists():      # all-expiry GEX is bigger: let the chart re-learn its bar scale once
                                try:
                                    (folder / ("%s_dayscale.txt" % root)).unlink()
                                except OSError:
                                    pass
                                marker.write_text("1", encoding="utf-8")
                except Exception as ex_pos:
                    log("%s: positioning failed (%s) - nearest-expiry walls kept" % (root, ex_pos))

            return dict(
                expiry=exp_s, spot=spot, fut=fut, raw_basis=raw_basis, session_basis=session_basis,
                basis_refreshed=basis_refreshed, underlying_px=underlying_px, scale_ratio=sc,
                data_ts=data_ts, res=res, source=src
            )
        except SystemExit:
            raise
        except Exception as ex:
            last_err = "%s: %s" % (sym, ex)
            log("%s: chain %s failed (%s)" % (root, sym, ex))
    raise RuntimeError(last_err or "no chain available")


def _lse_default_key():
    """LSE API key: environment LSE_API_KEY, else lse_key.txt next to this script (never kept in the code / repo)."""
    k = os.environ.get("LSE_API_KEY", "").strip()
    if k:
        return k
    try:
        return (Path(__file__).resolve().parent / "lse_key.txt").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


LSE_DEFAULT_KEY = _lse_default_key()


def fetch_lse(root, args):
    key = getattr(args, "lse_key", None) or LSE_DEFAULT_KEY
    if not key:
        raise ValueError("no LSE API key configured")
    try:
        from lse import LSE
    except ImportError:
        raise ImportError("lse-data package not installed. Run: pip install lse-data")

    sym = "QQQ" if root == "NQ" else "SPY"
    client = LSE(api_key=key)

    res_lse = client.options_chain(sym, min_dte=0, max_dte=1, limit=1000)
    rows = res_lse.get("rows", [])
    if not rows:
        raise ValueError("LSE returned no options rows for %s" % sym)

    import yfinance as yf          # needed for same-time prices; without them the previous file is kept
    folder = Path(args.out)
    idx, spot, fut, raw_basis, session_basis, basis_refreshed = market_refs(root, yf, folder, args)
    sc, underlying_px, price_time = etf_ratio(root, yf, folder, sym, idx)

    now = now_et()
    expiries = sorted(list(set(r.get("expiry") for r in rows if r.get("expiry"))))
    if not expiries:
        raise ValueError("LSE returned no expiries for %s" % sym)

    exp_s, exp_d = pick_expiry(expiries, now, args.min_minutes)
    T = years_from_minutes(minutes_to_expiry(now, exp_d))

    calls_rows, puts_rows = [], []
    for r in rows:
        if r.get("expiry") != exp_s:
            continue
        c_type = r.get("contract_type")
        px = r.get("last_price")
        vol = float(r.get("volume_today") or 0.0)
        item = {
            "strike": r.get("strike"),
            "bid": px,
            "ask": px,
            "lastPrice": px,
            "openInterest": 0.0,
            "volume": vol
        }
        if c_type == "call":
            calls_rows.append(item)
        elif c_type == "put":
            puts_rows.append(item)

    # Enrich with volume & open interest from chain data to ensure dealer walls & profiles are fully populated
    try:
        import yfinance as yf
        t = yf.Ticker(sym)
        if exp_s in t.options:
            ch = t.option_chain(exp_s)
            c_oi = {round(float(k), 2): float(v or 0) for k, v in zip(ch.calls["strike"], ch.calls["openInterest"].fillna(0))}
            p_oi = {round(float(k), 2): float(v or 0) for k, v in zip(ch.puts["strike"], ch.puts["openInterest"].fillna(0))}
            c_vol = {round(float(k), 2): float(v or 0) for k, v in zip(ch.calls["strike"], ch.calls["volume"].fillna(0))}
            p_vol = {round(float(k), 2): float(v or 0) for k, v in zip(ch.puts["strike"], ch.puts["volume"].fillna(0))}
            for item in calls_rows:
                k = round(float(item["strike"]), 2)
                item["openInterest"] = c_oi.get(k, 0.0)
                if item["volume"] == 0:
                    item["volume"] = c_vol.get(k, 0.0)
            for item in puts_rows:
                k = round(float(item["strike"]), 2)
                item["openInterest"] = p_oi.get(k, 0.0)
                if item["volume"] == 0:
                    item["volume"] = p_vol.get(k, 0.0)
    except Exception as ex_en:
        log("%s: enrichment notice: %s" % (root, ex_en))

    chain = normalize_chain(calls_rows, puts_rows, sc)
    res = compute_feed(chain, spot, T, session_basis, args.top, scale=sc)

    return dict(
        expiry=exp_s, spot=spot, fut=fut, raw_basis=raw_basis, session_basis=session_basis,
        basis_refreshed=basis_refreshed, underlying_px=underlying_px, scale_ratio=sc,
        data_ts=dt.datetime.fromtimestamp(price_time, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        res=res, source="lse:" + sym
    )


def synthetic_chain(F, T, iv, step, call_peak, put_peak, n=80):
    """Made-up but self-consistent chain (prices from Black-76 at `iv`), used by --demo and --selftest."""
    base = round(F / step) * step
    calls, puts = [], []
    for i in range(-n // 2, n // 2 + 1):
        k = base + i * step
        c = b76_price(F, k, T, iv, True)
        p = b76_price(F, k, T, iv, False)
        dist = abs(k - F) / F
        coi = 300.0 + 4000.0 * math.exp(-dist * 60.0) + (9000.0 if abs(k - call_peak) < step / 2 else 0.0)
        poi = 300.0 + 4000.0 * math.exp(-dist * 60.0) + (9000.0 if abs(k - put_peak) < step / 2 else 0.0)
        calls.append({"strike": k, "bid": c * 0.99, "ask": c * 1.01, "openInterest": coi})
        puts.append({"strike": k, "bid": p * 0.99, "ask": p * 1.01, "openInterest": poi})
    return calls, puts


def demo(root, args):
    spot = args.demo_spot or (6800.0 if root == "ES" else 25800.0)
    step = 5.0 if root == "ES" else 25.0
    now = now_et()
    exp_s, exp_d = pick_expiry([(now.date() + dt.timedelta(days=i)).isoformat() for i in range(0, 5)], now, args.min_minutes)
    T = years_from_minutes(minutes_to_expiry(now, exp_d))
    iv = 0.19 if root == "ES" else 0.24
    calls, puts = synthetic_chain(spot, T, iv, step, spot + 6 * step, spot - 5 * step)
    res = compute_feed(normalize_chain(calls, puts, 1.0), spot, T, args.basis, args.top, scale=1.0)
    return dict(
        expiry=exp_s, spot=spot, fut=spot + args.basis, raw_basis=args.basis, session_basis=args.basis,
        basis_refreshed=False, underlying_px=spot, scale_ratio=1.0,
        data_ts=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        res=res, source="demo"
    )


# ----------------------------------------------------------------------------- self test
def selftest():
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok = ok and cond
        print(("PASS " if cond else "FAIL ") + name + (" " + extra if extra else ""))

    # Black-76 round trip
    F, K, T, iv = 5800.0, 5850.0, 3.0 / 252.0, 0.21
    px = b76_price(F, K, T, iv, True)
    check("implied vol round trip", abs(implied_vol(px, F, K, T, True) - iv) < 1e-6)
    s = straddle_price(F, T, iv)
    check("straddle ~ 0.798 F iv sqrt(T)", abs(s / (0.7979 * F * iv * math.sqrt(T)) - 1) < 0.01, "(%.2f)" % s)

    # expiry arithmetic (Tuesday 2026-11-24 10:30 ET)
    now = dt.datetime(2026, 11, 24, 10, 30, tzinfo=dt.timezone(dt.timedelta(hours=-5)))
    check("minutes today", minutes_to_expiry(now, dt.date(2026, 11, 24)) == 330)
    check("minutes next day", minutes_to_expiry(now, dt.date(2026, 11, 25)) == 330 + 390)
    check("minutes over weekend", minutes_to_expiry(dt.datetime(2026, 11, 27, 10, 30, tzinfo=now.tzinfo), dt.date(2026, 11, 30)) == 330 + 390)
    chosen, _ = pick_expiry(["2026-11-24", "2026-11-25"], dt.datetime(2026, 11, 24, 15, 0, tzinfo=now.tzinfo), 120)
    check("late day skips 0DTE", chosen == "2026-11-25")

    # full pipeline on a synthetic chain with known IV and planted walls
    spot, step = 5800.0, 5.0
    T = years_from_minutes(DAY_MIN)           # one full trading day
    calls, puts = synthetic_chain(spot, T, 0.20, step, 5830.0, 5765.0)
    res = compute_feed(normalize_chain(calls, puts, 1.0), spot, T, basis=40.0, top=2, scale=1.0)
    check("recovers IV", abs(res["iv_pct"] - 20.0) < 0.3, "(%.2f%%)" % res["iv_pct"])
    expect_1d = straddle_price(spot, 1.0 / 252.0, 0.20)
    check("straddle_1d", abs(res["straddle_1d"] / expect_1d - 1) < 0.02, "(%.1f vs %.1f)" % (res["straddle_1d"], expect_1d))
    lv = {(t, round(p - 40.0)) for p, t, _ in res["levels"]}
    check("call wall found", ("callwall", 5830) in lv)
    check("put wall found", ("putwall", 5765) in lv)
    check("basis applied to levels", all(p > 5000 + 40 - 1 for p, _, _ in res["levels"]))
    types = {t for _, t, _ in res["levels"]}
    check("has max pain + 16 delta", {"maxpain", "delta"} <= types, str(sorted(types)))
    check("total_gex_abs present", "total_gex_abs" in res)
    check("orig_k preserved on levels", all(hasattr(l, "orig_k") for l in res["levels"]))
    check("orig_k preserved on profile", all(len(p) >= 10 for p in res["profile"]))

    # a 1-day-scaled straddle from a partly elapsed session matches a fresh full-day straddle
    T_half = years_from_minutes(DAY_MIN / 2)
    c2, p2 = synthetic_chain(spot, T_half, 0.20, step, 5830.0, 5765.0)
    r2 = compute_feed(normalize_chain(c2, p2, 1.0), spot, T_half, 0.0, 2, scale=1.0)
    check("1d scaling consistent", abs(r2["straddle_1d"] / res["straddle_1d"] - 1) < 0.02)

    # v2 unified Pure-OI Flip + Regime + King Node + Clustered Walls
    opts_pos = []
    for o in calls:
        opts_pos.append({"sym": "SPX_C_%d" % int(o["strike"]), "k": o["strike"], "T": T, "iv": 0.20,
                         "call": True, "oi": o["openInterest"], "vol": 100.0, "mult": 100.0, "dte": 1,
                         "bid": 1.0, "ask": 1.2, "last": 1.1, "atm": abs(o["strike"] - spot) / spot, "fwd": spot})
    for o in puts:
        opts_pos.append({"sym": "SPX_P_%d" % int(o["strike"]), "k": o["strike"], "T": T, "iv": 0.20,
                         "call": False, "oi": o["openInterest"], "vol": 100.0, "mult": 100.0, "dte": 1,
                         "bid": 1.0, "ask": 1.2, "last": 1.1, "atm": abs(o["strike"] - spot) / spot, "fwd": spot})
    res_v2, ok_v2 = apply_positioning("ES", dict(res), {"opts": opts_pos, "src": "TEST"}, spot, 40.0, top=2, folder=None, fut=spot + 40.0)
    check("v2 apply_positioning ok", ok_v2)
    check("v2 has King Node", res_v2.get("king_node", 0) > 5000 and any("King" in lt[2] for lt in res_v2["levels"]))
    flip_v2 = [lt[0] for lt in res_v2["levels"] if lt[1] == "flip"]
    check("v2 Flip & Regime match", bool(flip_v2) and ((res_v2["total_gex_m"] >= 0) == (spot + 40.0 >= flip_v2[0])),
          "(gex=%.1fM, fut=%.1f, flip=%s)" % (res_v2["total_gex_m"], spot + 40.0, flip_v2))
    print("ALL TESTS PASSED" if ok else "SOME TESTS FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------------- main
def write_vix(folder):
    """VIX.csv for the VIX line in GarudaOptionsIV: 'unix_utc_seconds,close' per minute, last 5 days (Yahoo ^VIX)."""
    try:
        import yfinance as yf
        closes = yf.Ticker("^VIX").history(period="5d", interval="1m")["Close"].dropna()
        if len(closes) == 0:
            log("VIX: no data from Yahoo - previous VIX.csv kept")
            return False
        lines = ["%d,%.2f" % (int(ts.timestamp()), float(px)) for ts, px in closes.items() if px > 0]
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / "VIX.csv.tmp"
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(str(tmp), str(folder / "VIX.csv"))
        log("VIX  %.2f  (%d minutes) -> VIX.csv" % (float(closes.iloc[-1]), len(lines)))
        return True
    except Exception as ex:
        log("VIX: FAILED (%s) - previous VIX.csv kept" % ex)
        return False


# ---------------------------------------------------------------------------------------------------------------------
# IV history for GarudaOptionsIV's sigma bands: IVHIST.csv = date,vxn_open,vxn_close,vix_open,vix_close,v1d_open,v1d_close
# Daily history from CBOE (once a day) + today's open / latest value from Yahoo (every loop). Every session on the chart
# then uses the IV it really had, the same source the bands were tested and calibrated on (VXN for NQ, VIX for ES,
# VIX1D for the ES cash session).
# ---------------------------------------------------------------------------------------------------------------------
_IVH = {"day": None, "rows": {}}

def _cboe_hist(name):
    import csv, io, urllib.request
    url = "https://cdn.cboe.com/api/global/us_indices/daily_prices/%s_History.csv" % name
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    txt = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
    out = {}
    for r in csv.DictReader(io.StringIO(txt)):
        r = {k.strip().lower(): v for k, v in r.items()}
        try:
            d = dt.datetime.strptime(r["date"].strip(), "%m/%d/%Y").date()
            out[d] = (float(r["open"]), float(r["close"]))
        except Exception:
            continue
    return out

def _yahoo_today(sym):
    """(open, last) for today's US session from Yahoo 1-minute data, or None."""
    try:
        import yfinance as yf
        h = yf.Ticker(sym).history(period="1d", interval="1m")
        if h is None or len(h) == 0:
            return None
        o = float(h["Open"].dropna().iloc[0]); c = float(h["Close"].dropna().iloc[-1])
        d = h.index[-1].tz_convert("America/New_York").date() if h.index.tz is not None else h.index[-1].date()
        return d, o, c
    except Exception:
        return None

def write_iv_history(folder):
    try:
        today = dt.date.today()
        if _IVH["day"] != today:
            rows = {}
            for col, name in ((0, "VXN"), (1, "VIX"), (2, "VIX1D")):
                try:
                    for d, (o, c) in _cboe_hist(name).items():
                        rows.setdefault(d, [0.0] * 6)
                        rows[d][col * 2] = o; rows[d][col * 2 + 1] = c
                except Exception as ex:
                    log("IV history: CBOE %s failed (%s)" % (name, ex))
            if rows:
                _IVH["rows"] = rows; _IVH["day"] = today
        rows = _IVH["rows"]
        for col, sym in ((0, "^VXN"), (1, "^VIX"), (2, "^VIX1D")):
            t = _yahoo_today(sym)
            if t is None:
                continue
            d, o, c = t
            r = rows.setdefault(d, [0.0] * 6)
            if r[col * 2] <= 0:      # CBOE's own open wins once it is published; before that, the first 1-minute value
                r[col * 2] = o
            r[col * 2 + 1] = c
        if not rows:
            log("IV history: no data - previous IVHIST.csv kept")
            return False
        lines = ["date,vxn_open,vxn_close,vix_open,vix_close,v1d_open,v1d_close"]
        for d in sorted(rows):
            if d < dt.date(2018, 1, 1):
                continue
            lines.append(d.isoformat() + "," + ",".join("%.2f" % v for v in rows[d]))
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / "IVHIST.csv.tmp"
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(str(tmp), str(folder / "IVHIST.csv"))
        last = sorted(rows)[-1]; r = rows[last]
        log("IV history %d days -> IVHIST.csv   %s  VXN %.2f  VIX %.2f  VIX1D %.2f" % (len(lines) - 1, last, r[1], r[3], r[5]))
        return True
    except Exception as ex:
        log("IV history: FAILED (%s) - previous IVHIST.csv kept" % ex)
        return False


_lock_fh = None


def single_instance(folder):
    """Only one looping feed per folder: two would write every file twice. True if this one may run.
    Waits up to 20 s, so a feed restarting itself into a new version takes over from its old self."""
    global _lock_fh
    try:
        folder.mkdir(parents=True, exist_ok=True)
        fh = open(folder / ".feed.lock", "a+")
    except OSError:
        return True
    for _ in range(20):
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            _lock_fh = fh
            return True
        except OSError:
            time.sleep(1)
    fh.close()
    return False


_sync_thread = None


def start_archive_sync(here, days):
    """Copy the cloud's 24h archive into archive\\ in the background (shanaih_cloud_sync.py, next to this script).
    Runs inside the feed every 5 minutes, so the laptop never depends on the hourly Windows task alone."""
    global _sync_thread
    if _sync_thread is not None and _sync_thread.is_alive():
        return
    p = here / "shanaih_cloud_sync.py"
    if not p.exists():
        return

    def run():
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("shanaih_cloud_sync", str(p))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            try:
                mod.main(days)
            except TypeError:           # older sync script without the days argument
                mod.main()
        except Exception as ex_sync:
            log("cloud archive sync failed (%s)" % ex_sync)

    import threading
    _sync_thread = threading.Thread(target=run, name="cloud-sync", daemon=True)
    _sync_thread.start()


def main():
    ap = argparse.ArgumentParser(description="Real options data feed for GarudaOptionsIV ")
    ap.add_argument("--roots", nargs="+", default=["ES", "NQ", "GC"], choices=sorted(CONFIG))
    ap.add_argument("--out", default=str(Path.home() / "Documents" / "NinjaTrader 8" / "GarudaOptions"))
    ap.add_argument("--loop", type=int, default=120, help="seconds between refreshes (default 120)")
    ap.add_argument("--once", action="store_true", help="run once and exit")
    ap.add_argument("--min-minutes", type=float, default=120.0, help="skip expiries with fewer trading minutes left")
    ap.add_argument("--basis", type=float, default=0.0, help="futures minus index, used only if it cannot be worked out")
    ap.add_argument("--drift", type=float, default=None, help="how many points the futures gap must change before it is updated")
    ap.add_argument("--top", type=int, default=2, help="how many OI walls per side")
    ap.add_argument("--export-pos", default=None, help="cloud feed: also save the CBOE chain here (pos_<ROOT>.json.gz)")
    ap.add_argument("--pos-days", type=int, default=35, help="walls / flip use every expiry up to this many days out (CBOE)")
    ap.add_argument("--no-cboe", action="store_true", help="old behaviour: walls from the nearest expiry only")
    ap.add_argument("--flip-report", action="store_true", help="print whether the gamma flip has worked so far, then exit")
    ap.add_argument("--cloud-only", action="store_true", help="mirror ES/NQ/VIX/IVHIST and archive from GitHub only")
    ap.add_argument("--local", action="store_true", help="force local calculation even if .cloud_only exists")
    ap.add_argument("--lse-key", default=LSE_DEFAULT_KEY, help="London Strategic Edge (LSE) live market data API key")
    ap.add_argument("--demo", action="store_true", help="write a synthetic chain (no internet)")
    ap.add_argument("--demo-spot", type=float, default=0.0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())
    if args.flip_report:
        flip_report(Path(args.out), args.roots)
        sys.exit(0)
    if ET is None:
        log("WARNING: tzdata missing - run  pip install tzdata  (using a fixed UTC-5 offset meanwhile)")
    folder = Path(args.out)
    log("writing to %s" % folder)
    if not args.once and not args.demo and not single_instance(folder):
        log("another feed window is already running and writing these files - this one stops here (you can close it)")
        return
    me = Path(__file__).resolve()
    try:
        my_mtime = me.stat().st_mtime
    except OSError:
        my_mtime = None
    last_arch_sync = 0.0
    if not args.once and not args.demo and not args.export_pos:
        # first thing after a start: fill the hours this PC was off, before the slower option downloads begin
        start_archive_sync(me.parent, 30)
        last_arch_sync = time.time()
    while True:
        # this script was updated on disk: restart into the new version (no need to close and reopen the window)
        try:
            if my_mtime is not None and not args.once and me.stat().st_mtime != my_mtime:
                log("feed script updated - restarting into the new version")
                import subprocess
                subprocess.Popen([sys.executable, str(me)] + sys.argv[1:])     # same window; paths with spaces are quoted
                if _lock_fh is not None:
                    _lock_fh.close()
                os._exit(0)
        except OSError as ex_re:
            log("could not restart into the new version (%s)" % ex_re)
            my_mtime = None
        cloud_only = (args.cloud_only or (folder / ".cloud_only").exists()) and not args.local and not args.demo and not args.export_pos
        if cloud_only:
            cloud_file(folder, "VIX.csv", False)
            cloud_file(folder, "IVHIST.csv", False)
            for root in args.roots:
                cloud_file(folder, "%s.csv" % root, True, max_age_min=None, compare_stamp=True)
            if time.time() - last_arch_sync >= 300:
                start_archive_sync(me.parent, 30 if last_arch_sync == 0.0 else 2)
                last_arch_sync = time.time()
            if args.once:
                break
            time.sleep(max(30, args.loop))
            continue
        laptop = not args.demo and not args.export_pos      # the cloud run publishes these files; the laptop falls back to them
        if not args.demo:
            # our copy may be fine but old (Yahoo / CBOE quietly blocking this PC): the cloud's newer copy wins
            if not write_vix(folder) or laptop:
                if laptop: cloud_file(folder, "VIX.csv", False)
            if not write_iv_history(folder) or laptop:
                if laptop: cloud_file(folder, "IVHIST.csv", False)
        for root in args.roots:
            try:
                data = demo(root, args) if args.demo else None
                if not args.demo:
                    try:
                        data = fetch_yahoo(root, args)
                    except Exception as ex_yf:
                        log("%s: Yahoo primary feed failed (%s) - trying LSE" % (root, ex_yf))
                        if getattr(args, "lse_key", None) and root != "GC":      # LSE fallback knows SPY / QQQ only
                            try:
                                data = fetch_lse(root, args)
                            except Exception as ex_lse:
                                log("%s: LSE fallback also failed (%s)" % (root, ex_lse))
                if not data:
                    raise RuntimeError("no real data")
                path = write_feed(
                    folder, root, data["expiry"], data["spot"], data["fut"], data["raw_basis"],
                    data["session_basis"], data["basis_refreshed"], data["underlying_px"],
                    data["scale_ratio"], data["data_ts"], data["res"], data["source"]
                )
                r = data["res"]
                log("%s  %s  IV %.1f%%  straddle(1d) %.1f  basis %+.1f (session %+.1f)  %d levels -> %s (via %s)" % (
                    root, data["expiry"], r["iv_pct"], r["straddle_1d"], data["raw_basis"], data["session_basis"], len(r["levels"]), path.name, data["source"]
                ))
            except SystemExit:
                raise
            except Exception as ex:
                if laptop and cloud_file(folder, "%s.csv" % root, True):
                    log("%s: own fetch failed (%s) - using the cloud feed's file" % (root, ex))
                else:
                    log("%s: FAILED (%s) - previous file kept" % (root, ex))
        # laptop: fill archive\\ with the cloud's records every 5 minutes (gaps while this PC was off or offline)
        if laptop and not args.once and time.time() - last_arch_sync >= 300:
            start_archive_sync(me.parent, 30 if last_arch_sync == 0.0 else 2)
            last_arch_sync = time.time()
        if args.once or args.demo:
            break
        time.sleep(max(30, args.loop))


if __name__ == "__main__":
    main()
