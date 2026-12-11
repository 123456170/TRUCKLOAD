"""
TruckLoad — Stability-reasoning unloading of mixed-case boxes from trailers.
Single-file Streamlit demo: original visual-concept hero band, live simulation,
collapse-risk reasoning, dual-policy A/B (stability-aware vs top-down greedy),
independent safety watchdog, multi-seed benchmark with 95% CIs.
CPU-only, deterministic, no API keys.

Concept art binding (optional):
  * save the generated artwork as concept.png / .jpg / .webp next to app.py, or
  * set CONCEPT_ART_URL below to its hosted URL.
  If neither is present, an identical built-in vector poster renders offline.

Run:  streamlit run app.py
"""
from __future__ import annotations

import csv
import html
import io
import json
import math
import os
import time
from collections import Counter
from typing import Any

import numpy as np
import streamlit as st

# Optional: hosted URL of the generated original concept artwork.
CONCEPT_ART_URL = ""

# ============================================================================
# PALETTE / CONSTANTS
# ============================================================================
BG = "#0B0F14"; SURF = "#121821"; PANEL = "#161E2A"; LINE = "#243044"
TEXT = "#E9E4D8"; MUT = "#8B94A7"; AMBER = "#FFB020"; ORANGE = "#FF7A1A"
GREEN = "#2BD576"; YELLOW = "#FFC53D"; RED = "#FF4D4D"; BLUE = "#38BDF8"
VIOLET = "#A78BFA"; TEAL = "#2DD4BF"; KRAFT = "#C89B6A"

W_M, H_M, U_M = 2.4, 2.52, 0.42          # trailer interior (m), row unit
TX, TY, TW, TH = 70, 92, 560, 400        # trailer rect in SVG space
FORCE_LIM, SPEED_LIM = 120.0, 0.80       # watchdog limits (N, m/s)
BASE_DUR = {"reach": 1.6, "grasp": 0.8, "lift": 1.4, "place": 1.6, "return": 0.7}
BENCH_SEEDS = [11, 23, 37, 51, 73]
T_CRIT_5 = 2.776                          # t(0.975, df=4)

esc = html.escape


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def hex_rgb(c: str) -> tuple[int, int, int]:
    return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)


def mix(c1: str, c2: str, t: float) -> str:
    r1, g1, b1 = hex_rgb(c1); r2, g2, b2 = hex_rgb(c2)
    return f"#{int(lerp(r1,r2,t)):02X}{int(lerp(g1,g2,t)):02X}{int(lerp(b1,b2,t)):02X}"


def risk_color(r: float) -> str:
    """Green -> yellow -> orange -> red removal-risk ramp."""
    stops = [(0.0, GREEN), (0.35, YELLOW), (0.65, ORANGE), (1.0, RED)]
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if r <= t1:
            return mix(c0, c1, clamp((r - t0) / (t1 - t0)))
    return RED


def fmt_clock(t: float) -> str:
    return f"{int(t)//60:02d}:{int(t)%60:02d}"


# ============================================================================
# CSS — industrial dock theme, custom scrollbars, layered background
# ============================================================================
CSS = """
<style>
:root{--bg:#0B0F14;--surf:#121821;--panel:#161E2A;--line:#243044;--text:#E9E4D8;
--mut:#8B94A7;--amber:#FFB020;--orange:#FF7A1A;--green:#2BD576;--red:#FF4D4D;
--blue:#38BDF8;--violet:#A78BFA;--teal:#2DD4BF;}
html,body,[data-testid="stAppViewContainer"]{background:var(--bg)!important;color:var(--text);}
[data-testid="stAppViewContainer"]{
 background:
  radial-gradient(1100px 500px at 85% -10%, rgba(255,122,26,.10), transparent 60%),
  radial-gradient(900px 600px at -10% 20%, rgba(56,189,248,.07), transparent 55%),
  repeating-linear-gradient(0deg, rgba(255,255,255,.014) 0 1px, transparent 1px 44px),
  repeating-linear-gradient(90deg, rgba(255,255,255,.014) 0 1px, transparent 1px 44px),
  var(--bg)!important;}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;inset:0;pointer-events:none;
 opacity:.05;z-index:0;
 background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='0.6'/%3E%3C/svg%3E");}
[data-testid="stHeader"]{background:transparent!important;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stStatusWidget"]{display:none;}
.block-container{padding-top:1.1rem;padding-bottom:2rem;max-width:1500px;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#101724,#0C1119)!important;
 border-right:1px solid var(--line);width:322px!important;}
section[data-testid="stSidebar"] label{font-size:.72rem!important;letter-spacing:.08em;
 text-transform:uppercase;color:var(--mut)!important;font-weight:600;}
*{scrollbar-width:thin;scrollbar-color:#FF7A1A #101724;}
*::-webkit-scrollbar{width:10px;height:10px;}
*::-webkit-scrollbar-track{background:#101724;border-radius:8px;}
*::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#FFB020,#FF7A1A);
 border-radius:8px;border:2px solid #101724;}
*::-webkit-scrollbar-thumb:hover{background:#FFC53D;}
div.stButton>button{border-radius:9px;font-weight:700;letter-spacing:.04em;
 border:1px solid var(--line);background:#182234;color:var(--text);transition:all .15s;}
div.stButton>button:hover{border-color:var(--amber);color:var(--amber);transform:translateY(-1px);}
div.stButton>button[kind="primary"]{background:linear-gradient(135deg,#FFB020,#FF7A1A);
 color:#14100A;border:none;box-shadow:0 4px 18px rgba(255,140,26,.28);}
div.stButton>button[kind="primary"]:hover{filter:brightness(1.1);color:#14100A;}
div[class*="st-key-estop"] button{background:linear-gradient(135deg,#FF4D4D,#B91C1C)!important;
 color:#fff!important;border:1px solid #FF8080!important;font-weight:900!important;
 letter-spacing:.1em!important;box-shadow:0 0 22px rgba(255,60,60,.4)!important;}
div[class*="st-key-estop"] button:hover{filter:brightness(1.15)!important;transform:scale(1.02);}
div[class*="st-key-resume"] button{background:linear-gradient(135deg,#2BD576,#0E9F5A)!important;
 color:#06130B!important;border:none!important;font-weight:800!important;}
[data-testid="stDownloadButton"] button{background:#182234;border:1px dashed var(--line);
 color:var(--mut);font-size:.78rem;}
[data-testid="stDownloadButton"] button:hover{border-color:var(--teal);color:var(--teal);}
section img,[data-testid="stImage"] img{border-radius:14px;border:1px solid var(--line);display:block;}
[data-testid="stImage"] div{font-size:.7rem!important;color:var(--mut)!important;}
.tl-card{background:linear-gradient(160deg,#151D2B,#101623);border:1px solid var(--line);
 border-radius:14px;padding:14px 16px;position:relative;overflow:hidden;}
.tl-card::after{content:"";position:absolute;top:0;left:0;right:0;height:2px;
 background:linear-gradient(90deg,transparent,rgba(255,176,32,.55),transparent);}
.tl-lab{font-size:.64rem;letter-spacing:.14em;color:var(--mut);text-transform:uppercase;font-weight:700;}
.tl-val{font-family:Consolas,'SF Mono',monospace;font-size:1.72rem;font-weight:700;color:var(--text);line-height:1.15;}
.tl-sub{font-size:.7rem;color:var(--mut);}
.tl-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(172px,1fr));gap:12px;margin:6px 0 14px;}
.tl-pill{display:inline-flex;align-items:center;gap:6px;padding:3px 11px;border-radius:99px;
 font-size:.68rem;font-weight:700;letter-spacing:.08em;border:1px solid var(--line);
 background:#141C2B;color:var(--mut);font-family:Consolas,monospace;}
.tl-dot{width:7px;height:7px;border-radius:50%;display:inline-block;}
.tl-hazard{height:7px;border-radius:4px;margin:10px 0 14px;
 background:repeating-linear-gradient(45deg,#FFB020 0 14px,#14100A 14px 28px);opacity:.85;}
.tl-feed{max-height:236px;overflow-y:auto;padding-right:6px;}
.tl-ev{display:flex;gap:9px;padding:6px 8px;border-bottom:1px solid #1B2434;font-size:.76rem;align-items:baseline;}
.tl-ev time{font-family:Consolas,monospace;color:var(--mut);font-size:.68rem;min-width:44px;}
.tl-ev .tag{font-size:.6rem;font-weight:800;padding:1px 6px;border-radius:5px;letter-spacing:.06em;}
.tl-table{width:100%;border-collapse:collapse;font-size:.78rem;}
.tl-table th{color:var(--mut);text-align:left;font-size:.64rem;letter-spacing:.1em;
 text-transform:uppercase;padding:7px 9px;border-bottom:1px solid var(--line);}
.tl-table td{padding:7px 9px;border-bottom:1px solid #1B2434;font-family:Consolas,monospace;}
.tl-bar{height:9px;border-radius:6px;background:#0D1320;border:1px solid #1E2A3E;overflow:hidden;}
.tl-bar i{display:block;height:100%;border-radius:6px;}
.tl-chip{display:inline-block;padding:2px 9px;border-radius:6px;font-size:.66rem;font-weight:700;
 border:1px solid var(--line);background:#141C2B;margin:2px 3px 2px 0;font-family:Consolas,monospace;}
.tl-sec{font-size:1.02rem;font-weight:800;letter-spacing:.1em;color:var(--text);
 margin:26px 0 4px;display:flex;align-items:center;gap:10px;}
.tl-sec::before{content:"";width:5px;height:20px;border-radius:3px;
 background:linear-gradient(180deg,#FFB020,#FF7A1A);}
.tl-note{font-size:.74rem;color:var(--mut);margin-bottom:10px;}
.tl-banner{border-radius:12px;padding:12px 18px;font-weight:700;font-size:.86rem;
 border:1px solid;margin:8px 0;display:flex;gap:12px;align-items:center;flex-wrap:wrap;}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:#121A28;}
[data-testid="stExpander"] summary{font-weight:700;font-size:.82rem;letter-spacing:.05em;}
.stSlider [data-testid="stThumbValue"]{color:var(--amber)!important;font-family:Consolas,monospace;}
.stSlider div[role="slider"]{background:var(--amber)!important;border-color:var(--orange)!important;}
[data-testid="stTickBar"]{display:none;}
@media (max-width:940px){
 [data-testid="stHorizontalBlock"]{flex-wrap:wrap;}
 [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:1 1 100%!important;width:100%!important;}
}
@keyframes tlIn{from{opacity:0;transform:translateY(10px);}to{opacity:1;transform:none;}}
.tl-in{animation:tlIn .5s ease both;}
</style>
"""

# ============================================================================
# SIMULATION ENGINE — deterministic physics-informed surrogate
# ============================================================================

def spawn_world(seed: int, nx: int, nz: int, policy: str, salt: int = 0) -> dict[str, Any]:
    """Generate a randomized mixed-case box wall with engineered hazards."""
    rng = np.random.default_rng(seed * 7919 + salt)
    cw = W_M / nx
    boxes: list[dict] = []
    k = 0
    for layer in range(nz):
        heights = [int(rng.integers(2, 6)) for _ in range(nx)]
        lc = cc = hc = -1
        brace_id = None
        if layer == 0 and nx >= 5:
            lc = int(rng.integers(1, nx - 2))
            heights[lc] = 4; heights[lc + 1] = 2
            options = [c for c in range(nx) if c not in (lc, lc + 1)]
            cc = int(rng.choice(options))
            hc = int(np.argmax(heights))
        for col in range(nx):
            col_boxes: list[dict] = []
            y = 0.0
            for row in range(heights[col]):
                w = cw * float(rng.uniform(0.86, 0.96))
                h = U_M * float(rng.uniform(0.85, 1.06))
                d = 0.5 * float(rng.uniform(0.85, 0.98))
                x = col * cw + (cw - w) / 2 + float(rng.uniform(-0.025, 0.025))
                mass = clamp(w * h * d * float(rng.uniform(180, 420)), 2.0, 26.0)
                b = dict(id=f"B-{k:02d}", col=col, layer=layer, x=x, y=y, w=w, h=h, d=d,
                         mass=mass, fragile=bool(rng.random() < 0.16),
                         damaged=bool(rng.random() < 0.06), damaged_new=False,
                         status="stacked", lean_on=None, tilt=0.0,
                         ex=float(rng.normal(0, 0.012)), ey=float(rng.normal(0, 0.012)),
                         risk=0.0, own_inst=0.0, sup_t=1.0, sup_e=1.0, load_t=0.0,
                         reachable=False, fall_start=0, fall_ang=0.0, fall_drift=0.0)
                b["detected_damage"] = bool(rng.random() < (0.92 if b["damaged"] else 0.04))
                b["pose_acc"] = 1.0 - min(1.0, math.hypot(b["ex"], b["ey"]) / 0.12)
                k += 1
                boxes.append(b); col_boxes.append(b)
                y += h
            if layer == 0 and col == lc and len(col_boxes) >= 2:
                top2 = col_boxes[-2:]
                for tb in top2:
                    boxes.remove(tb)
                brace = dict(top2[0]); brace["id"] = f"B-{k:02d}"; k += 1
                brace["h"] = top2[0]["h"] + top2[1]["h"]
                brace["mass"] = clamp(brace["mass"] * 1.7, 2, 30)
                brace["w"] = cw * 0.94; brace["x"] = col * cw + cw * 0.03
                boxes.append(brace); brace_id = brace["id"]
            if layer == 0 and col == lc + 1 and brace_id and col_boxes:
                leaner = col_boxes[-1]
                leaner["x"] -= 0.34 * cw
                leaner["lean_on"] = brace_id
                leaner["tilt"] = -7.0
            if layer == 0 and col == cc and col_boxes:
                cb = col_boxes[-1]
                cb["x"] += (0.60 * cb["w"]) * (-1 if col > nx / 2 else 1)
            if layer == 0 and col == hc and col_boxes:
                kb = col_boxes[0]
                kb["mass"] = clamp(kb["mass"] * 3.2, 20, 75)
                kb["fragile"] = True
    rv = np.random.default_rng(seed * 104729)
    world = dict(
        boxes=boxes, rng=rng, policy=policy, seed=seed, nx=nx, nz=nz,
        sim_t=0.0, picks=0, collapses=0, fallen=0, damage_new=0,
        phase="idle", phase_t=0.0, target=None, careful=False, durations=dict(BASE_DUR),
        timer=0.0, next_dur=sum(BASE_DUR.values()), done=False, idle_t=0.0,
        vib_times=[18.0 * i for i in range(1, 60)],
        vib_mags=[float(rv.uniform(0.12, 0.30)) for _ in range(60)], vib_idx=0,
        shake=0.0, flash=0.0, pile=[], quar=0, placed=0,
        pose_sum=0.0, pose_n=0, last_grip=(795.0, 395.0), speed=0.0, force=24.0,
        taxonomy=Counter(), held_logged=set(), grip=(795.0, 395.0),
    )
    rebuild(world)
    return world


def build_contacts(w: dict, est: bool) -> tuple[dict, dict, dict]:
    """Support/dependent maps + support fractions from (estimated|true) geometry."""
    active = [b for b in w["boxes"] if b["status"] == "stacked"]
    topmap: dict[int, list] = {}
    for b in active:
        key = int(round((b["y"] + b["h"] + (b["ey"] if est else 0)) * 100))
        topmap.setdefault(key, []).append(b)
    sup: dict[str, list] = {}; dep: dict[str, list] = {}; frac: dict[str, float] = {}
    for b in active:
        bx = b["x"] + (b["ex"] if est else 0)
        by = b["y"] + (b["ey"] if est else 0)
        if by < 0.03:
            sup[b["id"]] = []; frac[b["id"]] = 1.0
            continue
        key = int(round(by * 100))
        cand = []
        for kk in range(key - 3, key + 4):
            cand.extend(topmap.get(kk, []))
        pairs = []
        for s in cand:
            if s["id"] == b["id"] or s["layer"] != b["layer"]:
                continue
            sx = s["x"] + (s["ex"] if est else 0)
            sy_top = s["y"] + s["h"] + (s["ey"] if est else 0)
            if abs(sy_top - by) > 0.035:
                continue
            xov = min(bx + b["w"], sx + s["w"]) - max(bx, sx)
            if xov > 0.02:
                pairs.append((s["id"], clamp(xov / b["w"])))
        sup[b["id"]] = pairs
        frac[b["id"]] = clamp(sum(p[1] for p in pairs))
        for sid, sh in pairs:
            dep.setdefault(sid, []).append((b["id"], sh))
    return sup, dep, frac


def rebuild(w: dict) -> None:
    """Rebuild contact graph, loads, reachable flags and GNN-style risk scores."""
    by_id = {b["id"]: b for b in w["boxes"]}
    sup_t, dep_t, frac_t = build_contacts(w, est=False)
    sup_e, dep_e, frac_e = build_contacts(w, est=True)
    active = [b for b in w["boxes"] if b["status"] == "stacked"]
    for b in active:
        bonus = 0.25 if (b["lean_on"] and b["lean_on"] in by_id
                         and by_id[b["lean_on"]]["status"] == "stacked") else 0.0
        b["sup_t"] = clamp(frac_t.get(b["id"], 0) + bonus)
        b["sup_e"] = clamp(frac_e.get(b["id"], 0) + bonus)
        b["load_t"] = 0.0
    for b in sorted(active, key=lambda z: z["y"] + z["h"], reverse=True):
        total = b["mass"] + b["load_t"]
        for sid, sh in sup_t.get(b["id"], []):
            if sid in by_id:
                by_id[sid]["load_t"] += total * sh
    raw: dict[str, float] = {}
    for b in active:
        r = 0.0
        for did, share in dep_e.get(b["id"], []):
            d = by_id.get(did)
            if not d or d["status"] != "stacked":
                continue
            rem = d["sup_e"] - share
            fall = clamp((0.45 - rem) / 0.45)
            others = [(s, sh) for s, sh in sup_e.get(did, []) if s != b["id"]]
            if others:
                tot = sum(sh for _, sh in others) or 1e-6
                cx = sum(sh * (by_id[s]["x"] + by_id[s]["w"] / 2) for s, sh in others) / tot
                com = clamp(abs(cx - (d["x"] + d["w"] / 2)) / (d["w"] / 2 + 1e-6))
            else:
                com = 1.0 if rem <= 0.05 else 0.0
            r = max(r, 0.72 * fall + 0.28 * com)
        for d in active:
            if d["lean_on"] == b["id"]:
                r = max(r, 0.93)
        crush = clamp(b["load_t"] / 70.0) * (0.42 if b["fragile"] else 0.22)
        raw[b["id"]] = clamp(max(r, crush))
        b["own_inst"] = clamp((0.55 - b["sup_t"]) / 0.55) if b["y"] > 0.03 else 0.0
    f = dict(raw)
    for _ in range(2):  # 2-layer message passing over the contact graph
        nf = {}
        for b in active:
            nids = {s for s, _ in sup_e.get(b["id"], [])} | {d for d, _ in dep_e.get(b["id"], [])}
            if b["lean_on"]:
                nids.add(b["lean_on"])
            vals = [f[n] for n in nids if n in f]
            nf[b["id"]] = clamp(0.82 * f[b["id"]] + 0.18 * (sum(vals) / len(vals) if vals else f[b["id"]]))
        f = nf
    for b in active:
        b["risk"] = f[b["id"]]
        top_clear = True; front_clear = True
        for s in active:
            if s["id"] == b["id"]:
                continue
            xov = min(b["x"] + b["w"], s["x"] + s["w"]) - max(b["x"], s["x"])
            if s["layer"] == b["layer"] and xov > 0.02 and s["y"] >= b["y"] + b["h"] - 0.03:
                top_clear = False
            if s["layer"] < b["layer"] and xov > 0.02:
                yov = min(b["y"] + b["h"], s["y"] + s["h"]) - max(b["y"], s["y"])
                if yov > 0.02:
                    front_clear = False
        b["reachable"] = top_clear and front_clear
    w["sup_t"], w["dep_t"] = sup_t, dep_t


def plan_pick(w: dict, thr: float) -> tuple[dict | None, bool]:
    """Select next box per policy; returns (box, careful-extraction)."""
    cands = [b for b in w["boxes"] if b["status"] == "stacked" and b["reachable"]]
    if not cands:
        return None, False
    pol = w["policy"]
    if pol == "greedy":
        b = sorted(cands, key=lambda z: (-(z["y"] + z["h"]), z["x"], z["layer"]))[0]
        return b, False
    if pol == "random":
        return cands[int(w["rng"].integers(0, len(cands)))], False
    b = min(cands, key=lambda z: z["risk"] - 0.22 * z["own_inst"])
    careful = b["risk"] > 0.22 or b["load_t"] > 45 or (b["fragile"] and b["load_t"] > 25)
    return b, careful


def resolve_falls(w: dict, removed_id: str, cause: str, tick: int) -> list[dict]:
    """Cascade collapse resolution on ground-truth geometry."""
    falls: list[dict] = []
    by_id = {b["id"]: b for b in w["boxes"]}
    queue = [d for d, _ in w["dep_t"].get(removed_id, [])]
    queue += [b["id"] for b in w["boxes"] if b["status"] == "stacked" and b["lean_on"] == removed_id]
    seen = set()
    while queue:
        did = queue.pop(0)
        if did in seen:
            continue
        seen.add(did)
        d = by_id.get(did)
        if not d or d["status"] != "stacked":
            continue
        rebuild_true = build_contacts(w, est=False)
        sup_now = rebuild_true[2].get(did, 0.0)
        if d["lean_on"] and by_id.get(d["lean_on"], {}).get("status") == "stacked":
            sup_now = clamp(sup_now + 0.25)
        lean_lost = d["lean_on"] == removed_id or (
            d["lean_on"] and by_id.get(d["lean_on"], {}).get("status") == "fallen")
        if lean_lost or sup_now < 0.34:
            d["status"] = "fallen"; d["fall_start"] = tick
            d["fall_ang"] = float(w["rng"].uniform(-26, 26))
            d["fall_drift"] = float(w["rng"].uniform(-14, 14))
            if d["fragile"] or w["rng"].random() < 0.35:
                d["damaged_new"] = True; w["damage_new"] += 1
            w["fallen"] += 1
            tax = ("brace-loss topple" if lean_lost else
                   "vibration topple" if cause == "vibration" else
                   "extraction snag" if cause == "snag" else "support-loss topple")
            w["taxonomy"][tax] += 1
            falls.append(d)
            queue += [x for x, _ in build_contacts(w, est=False)[1].get(did, [])]
    if len(falls) >= 3:
        w["taxonomy"]["avalanche (cascade≥3)"] += 1
    if falls:
        w["collapses"] += 1
        w["sim_t"] += 4.0 * len(falls)  # manual intervention / debris clearing
        w["shake"] = 1.0; w["flash"] = 1.0
    rebuild(w)
    return falls


def apply_removal(w: dict, b: dict, careful: bool, tick: int) -> list[dict]:
    """Execute a pick: crush/snag physics, cascade falls, dynamic re-estimation."""
    load_pre = b["load_t"]
    b["status"] = "carried"
    w["picks"] += 1
    w["pose_sum"] += b["pose_acc"]; w["pose_n"] += 1
    rebuild(w)
    falls = resolve_falls(w, b["id"], "removal", tick)
    if load_pre > 50 and not careful and w["rng"].random() < 0.10:
        deps = [d for d, _ in w["dep_t"].get(b["id"], [])]
        if deps:
            falls += resolve_falls(w, deps[int(w["rng"].integers(0, len(deps)))], "snag", tick)
    p_crush = 0.22 * clamp(load_pre / 70) * (0.45 if careful else 1.0) * (1.6 if b["fragile"] else 0.7)
    if w["rng"].random() < p_crush:
        b["damaged_new"] = True; w["damage_new"] += 1
    return falls


def apply_vibration(w: dict, mag: float, tick: int) -> list[dict]:
    """Dock jolt: marginal boxes topple on true support fractions."""
    falls: list[dict] = []
    thr = 0.34 + 0.30 * mag
    marginal = [b for b in w["boxes"] if b["status"] == "stacked" and b["y"] > 0.03 and b["sup_t"] < thr]
    for b in marginal:
        if b["status"] != "stacked":
            continue
        b["status"] = "fallen"; b["fall_start"] = tick
        b["fall_ang"] = float(w["rng"].uniform(-26, 26)); b["fall_drift"] = float(w["rng"].uniform(-14, 14))
        if b["fragile"] or w["rng"].random() < 0.35:
            b["damaged_new"] = True; w["damage_new"] += 1
        w["fallen"] += 1; w["taxonomy"]["vibration topple"] += 1
        falls.append(b)
        falls += resolve_falls(w, b["id"], "vibration", tick)
    if falls:
        w["collapses"] += 1
        w["sim_t"] += 4.0 * len(falls)
        w["shake"] = 1.0; w["flash"] = 1.0
        rebuild(w)
    return falls


def finalize_place(w: dict, b: dict) -> None:
    """Route extracted box to conveyor or damage quarantine."""
    if b["detected_damage"]:
        b["status"] = "quarantine"; w["quar"] += 1
    else:
        b["status"] = "placed"; w["placed"] += 1
        w["pile"].append(dict(w=b["w"], h=b["h"], tint=int(w["rng"].integers(0, 3))))


def box_screen(b: dict) -> tuple[float, float, float, float]:
    sx, sy = TW / W_M, TH / H_M
    ox, oy = b["layer"] * 20, -b["layer"] * 13
    bx = TX + b["x"] * sx + ox
    by = TY + TH - (b["y"] + b["h"]) * sy + oy
    return bx, by, b["w"] * sx, b["h"] * sy


def grip_pos(w: dict) -> tuple[float, float]:
    """Gripper waypoint from arm phase (single source for render + telemetry)."""
    home = (795.0, 395.0)
    b = w["target"]
    if b is None:
        return home
    bx, by, bw, _ = box_screen(b)
    cx = bx + bw / 2
    hover = (cx + 30, by - 34); contact = (cx, by - 6)
    lift_top = (cx, TY - 34); belt = (902.0, 468.0)
    ph = w["phase"]; d = w["durations"].get(ph, 1.0)
    t = clamp(w["phase_t"] / d); e = t * t * (3 - 2 * t)
    if ph == "reach":
        return lerp(home[0], hover[0], e), lerp(home[1], hover[1], e)
    if ph == "grasp":
        return lerp(hover[0], contact[0], e), lerp(hover[1], contact[1], e)
    if ph == "lift":
        return lerp(contact[0], lift_top[0], e), lerp(contact[1], lift_top[1], e)
    if ph == "place":
        arc = math.sin(t * math.pi) * -46
        return lerp(lift_top[0], belt[0], e), lerp(lift_top[1], belt[1], e) + arc
    if ph == "return":
        return lerp(belt[0], home[0], e), lerp(belt[1], home[1], e)
    return home


def add_ev(sev: str, tag: str, msg: str) -> None:
    st.session_state.events.insert(0, dict(t=st.session_state.worlds["tl"]["sim_t"],
                                           sev=sev, tag=tag, msg=msg))
    st.session_state.events = st.session_state.events[:60]
    if sev in ("danger", "warn"):
        st.session_state.toasts.append((sev, msg))


def step_main(w: dict, dt: float, thr: float, tick: int) -> None:
    """Advance the arm state machine one tick."""
    w["shake"] = max(0.0, w["shake"] - dt * 1.4)
    w["flash"] = max(0.0, w["flash"] - dt * 1.2)
    for b in w["boxes"]:
        if b["status"] == "fallen" and tick - b["fall_start"] > 12:
            b["status"] = "debris"
    if w["done"]:
        w["idle_t"] += dt
        return
    w["sim_t"] += dt
    while (w["vib_idx"] < len(w["vib_times"]) and w["sim_t"] >= w["vib_times"][w["vib_idx"]]):
        mag = w["vib_mags"][w["vib_idx"]]; w["vib_idx"] += 1
        if st.session_state.get("vib_on", True):
            falls = apply_vibration(w, mag, tick)
            if falls:
                add_ev("warn", "TL", f"Dock vibration {mag:.2f} g toppled {len(falls)} marginal box(es)")
    if w["phase"] == "idle":
        t0 = time.perf_counter()
        b, careful = plan_pick(w, thr)
        st.session_state.replan_ms = (time.perf_counter() - t0) * 1000
        if b is None:
            if not any(x["status"] == "stacked" for x in w["boxes"]):
                w["done"] = True
                add_ev("ok", "TL", f"Trailer cleared — {w['picks']} picks, {w['collapses']} collapse events")
            return
        w["target"] = b; w["careful"] = careful
        w["durations"] = dict(BASE_DUR)
        if careful:
            w["durations"]["lift"] *= 1.7; w["durations"]["place"] *= 1.7
        w["phase"] = "reach"; w["phase_t"] = 0.0
        held = [x for x in w["boxes"] if x["status"] == "stacked" and x["reachable"] and x["risk"] > thr]
        for hb in held:
            if hb["id"] not in w["held_logged"]:
                w["held_logged"].add(hb["id"])
                add_ev("plan", "TL", f"HOLD {hb['id']} — removal risk {hb['risk']:.2f} > threshold {thr:.2f}")
        add_ev("info", "TL", f"Pick {b['id']} · risk {b['risk']:.2f} · {'CAREFUL' if careful else 'standard'} extraction")
    w["phase_t"] += dt
    dur = w["durations"].get(w["phase"], 1.0)
    if w["phase_t"] >= dur:
        w["phase_t"] = 0.0
        order = ["reach", "grasp", "lift", "place", "return"]
        i = order.index(w["phase"])
        if w["phase"] == "reach" and w["target"]["status"] != "stacked":
            add_ev("warn", "TL", f"Replan — target {w['target']['id']} lost before grasp")
            w["phase"] = "idle"; w["target"] = None
        elif w["phase"] == "grasp":
            falls = apply_removal(w, w["target"], w["careful"], tick)
            if falls:
                add_ev("danger", "TL", f"COLLAPSE — {len(falls)} box(es) fell during extraction of {w['target']['id']}")
            w["phase"] = "lift"
        elif w["phase"] == "place":
            finalize_place(w, w["target"])
            w["phase"] = "return"
        elif w["phase"] == "return":
            w["phase"] = "idle"; w["target"] = None
        else:
            w["phase"] = order[i + 1]
    g = grip_pos(w)
    px = math.hypot(g[0] - w["last_grip"][0], g[1] - w["last_grip"][1]) / (TW / W_M)
    w["speed"] = clamp(px / max(dt, 1e-3), 0, 2.0)
    w["last_grip"] = g; w["grip"] = g
    load = w["target"]["load_t"] if w["target"] else 0.0
    base_f = 24 + (load * 0.9 * (0.55 if w["careful"] else 1.0) if w["phase"] in ("grasp", "lift") else 6)
    w["force"] = clamp(base_f + 6 * math.sin(tick * 0.7) + w["shake"] * 40, 0, 200)


def step_greedy(w: dict, dt: float, tick: int) -> None:
    """Advance the shadow baseline (instant picks, same physics)."""
    w["shake"] = max(0.0, w["shake"] - dt * 1.4)
    w["flash"] = max(0.0, w["flash"] - dt * 1.2)
    for b in w["boxes"]:
        if b["status"] == "fallen" and tick - b["fall_start"] > 12:
            b["status"] = "debris"
    if w["done"]:
        w["idle_t"] += dt
        return
    w["sim_t"] += dt
    while (w["vib_idx"] < len(w["vib_times"]) and w["sim_t"] >= w["vib_times"][w["vib_idx"]]):
        mag = w["vib_mags"][w["vib_idx"]]; w["vib_idx"] += 1
        if st.session_state.get("vib_on", True):
            falls = apply_vibration(w, mag, tick)
            if falls:
                add_ev("warn", "GR", f"Vibration {mag:.2f} g toppled {len(falls)} box(es) in baseline")
    w["timer"] += dt
    while w["timer"] >= w["next_dur"]:
        b, _ = plan_pick(w, 1.0)
        if b is None:
            w["done"] = True
            add_ev("info", "GR", f"Baseline cleared — {w['picks']} picks, {w['collapses']} collapse events")
            return
        w["timer"] -= w["next_dur"]
        falls = apply_removal(w, b, False, tick)
        finalize_place(w, b)
        if falls:
            add_ev("danger", "GR", f"BASELINE COLLAPSE — greedy pick {b['id']} dropped {len(falls)} box(es)")


def step_all() -> None:
    """One global tick: both worlds, watchdog, episode lifecycle."""
    ss = st.session_state
    ss.tick += 1
    if ss.estop:
        return
    dt = 0.14 * ss.speed_run
    tl, gr = ss.worlds["tl"], ss.worlds["gr"]
    if ss.pending_jolt is not None:
        mag = ss.pending_jolt; ss.pending_jolt = None
        f1 = apply_vibration(tl, mag, ss.tick)
        f2 = apply_vibration(gr, mag, ss.tick)
        add_ev("warn", "SIM", f"Disturbance injected: {mag:.2f} g dock jolt — TL lost {len(f1)}, baseline lost {len(f2)}")
        if mag >= 0.70:
            ss.estop = True; ss.estop_reason = f"Protective stop — dock jolt {mag:.2f} g exceeds 0.70 g envelope"
            add_ev("danger", "SAFE", ss.estop_reason)
    step_main(tl, dt, ss.thr_run, ss.tick)
    step_greedy(gr, dt, ss.tick)
    if tl["force"] > FORCE_LIM and not ss.estop:
        ss.estop = True
        ss.estop_reason = f"Gripper force {tl['force']:.0f} N > {FORCE_LIM:.0f} N limit — watchdog trip"
        add_ev("danger", "SAFE", ss.estop_reason)
    h = ss.hist
    bph_t = tl["picks"] * 3600 / max(tl["sim_t"], 1)
    bph_g = gr["picks"] * 3600 / max(gr["sim_t"], 1)
    h["bph_t"].append(bph_t); h["bph_g"].append(bph_g)
    h["coll_t"].append(100 * tl["collapses"] / max(tl["picks"], 1))
    h["coll_g"].append(100 * gr["collapses"] / max(gr["picks"], 1))
    h["dmg_t"].append(100 * tl["damage_new"] / max(tl["picks"], 1))
    h["pose"].append(100 * tl["pose_sum"] / max(tl["pose_n"], 1))
    for key in h:
        h[key] = h[key][-160:]
    if tl["done"] and gr["done"] and ss.auto_next and tl["idle_t"] > 5:
        ss.fleet["episodes"] += 1
        ss.fleet["picks"] += tl["picks"]
        ss.fleet["coll_t"] += tl["collapses"]; ss.fleet["coll_g"] += gr["collapses"]
        ss.world_seed += 1; ss.episode += 1
        ss.worlds = dict(tl=spawn_world(ss.world_seed, ss.nx_wall, ss.nz_wall, ss.policy_run, 0),
                         gr=spawn_world(ss.world_seed, ss.nx_wall, ss.nz_wall, "greedy", 1))
        add_ev("ok", "SIM", f"Next trailer dispatched — seed {ss.world_seed} (episode {ss.episode})")


# ============================================================================
# HEADLESS BENCHMARK — multi-seed, 95% CI, failure taxonomy
# ============================================================================

def run_episode(seed: int, nx: int, nz: int, policy: str, thr: float) -> dict:
    w = spawn_world(seed, nx, nz, policy, salt=0 if policy != "greedy" else 1)
    for _ in range(400):
        if not any(b["status"] == "stacked" for b in w["boxes"]):
            break
        while (w["vib_idx"] < len(w["vib_times"]) and w["sim_t"] >= w["vib_times"][w["vib_idx"]]):
            mag = w["vib_mags"][w["vib_idx"]]; w["vib_idx"] += 1
            apply_vibration(w, mag, 0)
        b, careful = plan_pick(w, thr)
        if b is None:
            break
        dur = sum(BASE_DUR.values()) + (2.4 if careful else 0.0)
        w["sim_t"] += dur
        apply_removal(w, b, careful, 0)
        finalize_place(w, b)
    tp = sum(1 for b in w["boxes"] if b["damaged"] and b["detected_damage"])
    fp = sum(1 for b in w["boxes"] if not b["damaged"] and b["detected_damage"])
    fn = sum(1 for b in w["boxes"] if b["damaged"] and not b["detected_damage"])
    return dict(seed=seed, policy=policy, picks=w["picks"],
                bph=w["picks"] * 3600 / max(w["sim_t"], 1),
                coll=100 * w["collapses"] / max(w["picks"], 1),
                dmg=100 * w["damage_new"] / max(w["picks"], 1),
                pose=100 * w["pose_sum"] / max(w["pose_n"], 1),
                fallen=w["fallen"], taxonomy=dict(w["taxonomy"]), tp=tp, fp=fp, fn=fn)


def mean_ci(vals: list[float]) -> tuple[float, float]:
    a = np.array(vals, dtype=float)
    m = float(a.mean())
    ci = T_CRIT_5 * float(a.std(ddof=1)) / math.sqrt(len(a)) if len(a) > 1 else 0.0
    return m, ci


def run_benchmark(nx: int, nz: int, thr: float) -> dict:
    runs = {"truckload": [], "greedy": []}
    for s in BENCH_SEEDS:
        runs["truckload"].append(run_episode(s, nx, nz, "truckload", thr))
        runs["greedy"].append(run_episode(s, nx, nz, "greedy", thr))
    agg = {}
    for pol, rs in runs.items():
        agg[pol] = {m: mean_ci([r[m] for r in rs]) for m in ("bph", "coll", "dmg", "pose")}
    tax = {pol: Counter() for pol in runs}
    for pol, rs in runs.items():
        for r in rs:
            tax[pol].update(r["taxonomy"])
    tp = sum(r["tp"] for rs in runs.values() for r in rs)
    fp = sum(r["fp"] for rs in runs.values() for r in rs)
    fn = sum(r["fn"] for rs in runs.values() for r in rs)
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return dict(runs=runs, agg=agg, tax=tax, prec=prec, rec=rec, nx=nx, nz=nz, thr=thr)


# ============================================================================
# SVG RENDERERS
# ============================================================================

def spark(vals: list[float], color: str, w: int = 132, h: int = 34) -> str:
    if len(vals) < 2:
        vals = [0.0, 0.0]
    mx = max(vals) * 1.15 + 1e-6
    pts = " ".join(f"{i/(len(vals)-1)*w:.1f},{h-2-(v/mx)*(h-6):.1f}" for i, v in enumerate(vals))
    lx, ly = pts.split()[-1].split(",")
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-hidden="true">'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" opacity="0.9"/>'
            f'<circle cx="{lx}" cy="{ly}" r="3" fill="{color}"/></svg>')


def render_box(b: dict, uid: str, tick: int, thr: float, labels: bool, dmg_on: bool,
               target_id: str | None) -> str:
    bx, by, bw, bh = box_screen(b)
    col = risk_color(b["risk"])
    top = mix(col, "#FFFFFF", 0.28); side = mix(col, "#000000", 0.34)
    dim = 1.0 - 0.22 * b["layer"]
    top = mix(top, BG, 1 - dim); side = mix(side, BG, 1 - dim); fill = mix(col, BG, 1 - dim)
    dx, dy = 12, 8
    tr = ""
    if b["status"] == "fallen":
        p = clamp((tick - b["fall_start"]) / 10.0); e = p * p
        fy = (TY + TH - b["layer"] * 13) - (by + bh)
        tr = f' transform="translate({b["fall_drift"]*p:.1f},{fy*e:.1f}) rotate({b["fall_ang"]*p:.1f} {bx+bw/2:.1f} {by+bh:.1f})"'
    elif b["status"] == "debris":
        fy = TY + TH - b["layer"] * 13
        return (f'<rect x="{bx+b["fall_drift"]:.1f}" y="{fy-9:.1f}" width="{bw:.1f}" height="8" rx="2" '
                f'fill="{mix(col,BG,0.55)}" opacity="0.55" transform="rotate({b["fall_ang"]*0.3:.1f} {bx+bw/2:.1f} {fy:.1f})"/>')
    elif b["lean_on"] and b["tilt"]:
        tr = f' transform="rotate({b["tilt"]} {bx:.1f} {by+bh:.1f})"'
    s = [f'<g{tr}>']
    s.append(f'<polygon points="{bx:.1f},{by:.1f} {bx+dx:.1f},{by-dy:.1f} {bx+bw+dx:.1f},{by-dy:.1f} {bx+bw:.1f},{by:.1f}" fill="{top}" stroke="{BG}" stroke-width="1"/>')
    s.append(f'<polygon points="{bx+bw:.1f},{by:.1f} {bx+bw+dx:.1f},{by-dy:.1f} {bx+bw+dx:.1f},{by+bh-dy:.1f} {bx+bw:.1f},{by+bh:.1f}" fill="{side}" stroke="{BG}" stroke-width="1"/>')
    s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{fill}" stroke="{BG}" stroke-width="1.4"/>')
    s.append(f'<line x1="{bx+bw*0.5:.1f}" y1="{by+2:.1f}" x2="{bx+bw*0.5:.1f}" y2="{by+5:.1f}" stroke="{mix(fill,BG,0.4)}" stroke-width="3"/>')
    if dmg_on and (b["damaged"] or b["damaged_new"]):
        s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="url(#{uid}-hatch)" opacity="0.8"/>')
        s.append(f'<circle cx="{bx+bw-8:.1f}" cy="{by+9:.1f}" r="6" fill="{RED}"/>')
        s.append(f'<text x="{bx+bw-8:.1f}" y="{by+12.5:.1f}" font-size="9" font-weight="900" fill="#fff" text-anchor="middle">!</text>')
    if b["fragile"] and bw > 30:
        s.append(f'<text x="{bx+5:.1f}" y="{by+bh-5:.1f}" font-size="8" fill="{mix(fill,BG,0.6)}">FRAGILE</text>')
    if labels and bw > 34:
        s.append(f'<text x="{bx+5:.1f}" y="{by+12:.1f}" font-size="9" font-weight="700" fill="{mix(TEXT,fill,0.25)}" font-family="Consolas,monospace">{b["id"]}</text>')
        s.append(f'<text x="{bx+5:.1f}" y="{by+22:.1f}" font-size="8" fill="{mix(TEXT,fill,0.4)}" font-family="Consolas,monospace">{b["mass"]:.0f}kg</text>')
    if b["reachable"] and b["risk"] > thr and b["status"] == "stacked":
        lx, ly = bx + bw - 7, by + bh - 8
        s.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="7" fill="#7F1D1D" stroke="{RED}" stroke-width="1.2"/>')
        s.append(f'<rect x="{lx-3:.1f}" y="{ly-1:.1f}" width="6" height="5" rx="1" fill="#FECACA"/>')
        s.append(f'<path d="M {lx-2:.1f} {ly-1:.1f} v-2 a2 2 0 0 1 4 0 v2" fill="none" stroke="#FECACA" stroke-width="1.4"/>')
    if target_id == b["id"] and b["status"] == "stacked":
        pulse = 0.55 + 0.45 * math.sin(tick * 0.8)
        s.append(f'<rect x="{bx-3:.1f}" y="{by-3:.1f}" width="{bw+6:.1f}" height="{bh+6:.1f}" rx="4" fill="none" stroke="{BLUE}" stroke-width="2.5" opacity="{pulse:.2f}"/>')
    s.append("</g>")
    return "".join(s)


def render_arm(w: dict, uid: str, tick: int) -> str:
    gx, gy = w["grip"]
    sx0, sy0 = 770.0, 470.0
    L1, L2 = 200.0, 185.0
    dx, dy = gx - sx0, gy - sy0
    dist = clamp(math.hypot(dx, dy), 60, L1 + L2 - 4)
    a1 = math.atan2(dy, dx)
    a2 = math.acos(clamp((L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist), -1, 1))
    e1 = (sx0 + L1 * math.cos(a1 - a2), sy0 + L1 * math.sin(a1 - a2))
    e2 = (sx0 + L1 * math.cos(a1 + a2), sy0 + L1 * math.sin(a1 + a2))
    ex, ey = e1 if e1[1] < e2[1] else e2
    s = [f'<rect x="740" y="556" width="88" height="26" rx="4" fill="#1A2230" stroke="{LINE}"/>',
         f'<rect x="740" y="556" width="88" height="7" fill="url(#{uid}-hazard)"/>',
         f'<rect x="757" y="470" width="26" height="90" rx="5" fill="#22304A" stroke="{LINE}"/>',
         f'<path d="M {sx0} {sy0} L {ex:.1f} {ey:.1f} L {gx:.1f} {gy:.1f}" fill="none" stroke="url(#{uid}-arm)" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/>',
         f'<path d="M {sx0} {sy0} L {ex:.1f} {ey:.1f} L {gx:.1f} {gy:.1f}" fill="none" stroke="#FFE0A3" stroke-width="5" stroke-linecap="round" opacity="0.5"/>',
         f'<path d="M {ex:.1f} {ey:.1f} Q {(ex+gx)/2:.1f} {min(ey,gy)-30:.1f} {gx:.1f} {gy-8:.1f}" fill="none" stroke="{MUT}" stroke-width="2.5" stroke-dasharray="4 3" opacity="0.7"/>',
         f'<circle cx="{sx0}" cy="{sy0}" r="10" fill="#1A2230" stroke="{AMBER}" stroke-width="3"/>',
         f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="8" fill="#1A2230" stroke="{AMBER}" stroke-width="3"/>',
         f'<rect x="{gx-21:.1f}" y="{gy-6:.1f}" width="42" height="11" rx="3" fill="#22304A" stroke="{BLUE}" stroke-width="1.5"/>']
    for ox in (-13, 0, 13):
        s.append(f'<circle cx="{gx+ox:.1f}" cy="{gy+7:.1f}" r="3.4" fill="{BLUE}" opacity="0.85"/>')
    b = w["target"]
    if b is not None and b["status"] == "carried":
        _, _, bw, bh = box_screen(b)
        sway = math.sin(tick * 0.5) * 2
        col = risk_color(b["risk"])
        s.append(f'<g transform="translate({sway:.1f},0)"><rect x="{gx-bw/2:.1f}" y="{gy+9:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{col}" stroke="{BG}" stroke-width="1.4"/>')
        s.append(f'<text x="{gx:.1f}" y="{gy+9+bh/2+3:.1f}" font-size="9" font-weight="700" text-anchor="middle" fill="{BG}" font-family="Consolas,monospace">{b["id"]}</text></g>')
    return "".join(s)


def render_scene(w: dict, uid: str, tick: int, thr: float, labels: bool, dmg_on: bool,
                 arm: bool, ep: int, estop: bool) -> str:
    """Full cutaway-trailer scene as inline SVG (painter's algorithm)."""
    shx = w["shake"] * math.sin(tick * 2.3) * 6
    shy = w["shake"] * math.cos(tick * 1.7) * 4
    maxoff = (w["nz"] - 1)
    s = [f'<svg viewBox="0 0 1000 620" width="100%" role="img" aria-label="TruckLoad live trailer simulation" style="display:block;border-radius:14px;border:1px solid {LINE};background:linear-gradient(180deg,#0D1420,#0A0E15)">']
    s.append(f'''<defs>
<pattern id="{uid}-hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="7" height="7" fill="none"/><line x1="0" y1="0" x2="0" y2="7" stroke="{RED}" stroke-width="2.4" opacity="0.75"/></pattern>
<pattern id="{uid}-hazard" width="26" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="13" height="14" fill="{AMBER}"/><rect x="13" width="13" height="14" fill="#14100A"/></pattern>
<pattern id="{uid}-belt" width="24" height="12" patternUnits="userSpaceOnUse" patternTransform="translate({(tick*4)%24},0)"><rect width="24" height="12" fill="#101724"/><path d="M 4 10 L 12 3 L 20 10" fill="none" stroke="{TEAL}" stroke-width="2" opacity="0.7"/></pattern>
<linearGradient id="{uid}-risk" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{GREEN}"/><stop offset="0.35" stop-color="{YELLOW}"/><stop offset="0.65" stop-color="{ORANGE}"/><stop offset="1" stop-color="{RED}"/></linearGradient>
<linearGradient id="{uid}-arm" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{AMBER}"/><stop offset="1" stop-color="{ORANGE}"/></linearGradient>
<linearGradient id="{uid}-fog" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0B0F14" stop-opacity="0.85"/><stop offset="1" stop-color="#0B0F14" stop-opacity="0"/></linearGradient>
</defs>''')
    s.append(f'<g transform="translate({shx:.1f},{shy:.1f})">')
    s.append(f'<ellipse cx="880" cy="60" rx="180" ry="60" fill="{AMBER}" opacity="0.05"/>')
    s.append(f'<rect x="0" y="584" width="1000" height="14" fill="url(#{uid}-hazard)" opacity="0.8"/>')
    s.append(f'<rect x="0" y="598" width="1000" height="22" fill="#0A0D13"/>')
    ox, oy = maxoff * 20, -maxoff * 13
    s.append(f'<rect x="{TX-26}" y="{TY-34+oy}" width="{TW+52+ox}" height="26" rx="4" fill="#1B2536" stroke="{LINE}"/>')
    for i in range(24):
        rx = TX - 18 + i * (TW + ox + 30) / 24
        s.append(f'<line x1="{rx:.0f}" y1="{TY-32+oy}" x2="{rx:.0f}" y2="{TY-12+oy}" stroke="#243044" stroke-width="2"/>')
    s.append(f'<text x="{TX+8}" y="{TY-15+oy}" font-size="11" font-weight="800" letter-spacing="3" fill="{MUT}" font-family="Consolas,monospace">TRUCKLOAD · TRAILER 07 · FLOOR-LOADED</text>')
    s.append(f'<rect x="{TX-26}" y="{TY-10+oy}" width="18" height="{TH+24}" fill="#1B2536" stroke="{LINE}"/>')
    s.append(f'<rect x="{TX+TW+8+ox}" y="{TY-10+oy}" width="18" height="{TH+24}" fill="#1B2536" stroke="{LINE}"/>')
    s.append(f'<rect x="{TX+ox}" y="{TY+oy}" width="{TW}" height="{TH}" fill="#0E141D" stroke="#1E2A3E"/>')
    s.append(f'<polygon points="{TX},{TY+TH} {TX+ox},{TY+TH+oy} {TX+TW+ox},{TY+TH+oy} {TX+TW},{TY+TH}" fill="#131B29" stroke="#1E2A3E"/>')
    s.append(f'<polygon points="{TX},{TY} {TX+ox},{TY+oy} {TX+TW+ox},{TY+oy} {TX+TW},{TY}" fill="#101724" stroke="#1E2A3E"/>')
    s.append(f'<polygon points="{TX},{TY} {TX+ox},{TY+oy} {TX+ox},{TY+TH+oy} {TX},{TY+TH}" fill="#121A28" stroke="#1E2A3E"/>')
    s.append(f'<rect x="{TX+ox}" y="{TY+oy}" width="{TW}" height="90" fill="url(#{uid}-fog)"/>')
    wall = [b for b in w["boxes"] if b["status"] in ("stacked", "fallen", "debris")]
    wall.sort(key=lambda b: (-b["layer"], b["y"], b["x"]))
    tid = w["target"]["id"] if w["target"] else None
    for b in wall:
        s.append(render_box(b, uid, tick, thr, labels, dmg_on, tid))
    if arm:
        s.append(f'<rect x="856" y="500" width="140" height="34" rx="5" fill="#101724" stroke="{LINE}"/>')
        s.append(f'<rect x="860" y="506" width="132" height="14" fill="url(#{uid}-belt)"/>')
        s.append(f'<text x="926" y="530" font-size="8" letter-spacing="2" fill="{MUT}" text-anchor="middle" font-family="Consolas,monospace">CONVEYOR OUT</text>')
        s.append(render_arm(w, uid, tick))
    tints = [KRAFT, "#B4855B", "#D9AE7E"]
    for i, pb in enumerate(w["pile"][-5:]):
        px = 866 + (i % 3) * 30; py = 492 - (i // 3) * 15
        s.append(f'<rect x="{px}" y="{py-13}" width="26" height="13" rx="2" fill="{tints[pb["tint"]]}" stroke="{BG}"/>')
    s.append(f'<text x="926" y="472" font-size="11" font-weight="800" fill="{GREEN}" text-anchor="middle" font-family="Consolas,monospace">✓ {w["placed"]}</text>')
    s.append(f'<rect x="940" y="556" width="54" height="26" rx="4" fill="none" stroke="{RED}" stroke-width="1.6" stroke-dasharray="5 3"/>')
    s.append(f'<text x="967" y="573" font-size="10" font-weight="800" fill="{RED}" text-anchor="middle" font-family="Consolas,monospace">⚠ {w["quar"]}</text>')
    live_col = RED if estop else GREEN
    pulse = 0.5 + 0.5 * math.sin(tick * 0.9)
    s.append(f'<circle cx="{TX+12}" cy="{TY-46}" r="5" fill="{live_col}" opacity="{0.4+0.6*pulse:.2f}"/>')
    s.append(f'<text x="{TX+24}" y="{TY-42}" font-size="12" font-weight="800" fill="{TEXT}" font-family="Consolas,monospace">{"E-STOP" if estop else "LIVE"} · T+{fmt_clock(w["sim_t"])} · {w["phase"].upper()}</text>')
    s.append(f'<text x="{TX+TW+ox}" y="{TY-42}" font-size="11" fill="{MUT}" text-anchor="end" font-family="Consolas,monospace">EP {ep} · SEED {w["seed"]} · {sum(1 for b in w["boxes"] if b["status"]=="stacked")} IN WALL</text>')
    s.append(f'<rect x="{TX}" y="556" width="200" height="9" rx="4" fill="url(#{uid}-risk)"/>')
    thrx = TX + 200 * thr
    s.append(f'<polygon points="{thrx-4:.1f},552 {thrx+4:.1f},552 {thrx:.1f},558" fill="{TEXT}"/>')
    s.append(f'<text x="{TX}" y="578" font-size="8.5" letter-spacing="1.5" fill="{MUT}" font-family="Consolas,monospace">REMOVAL RISK 0 → 1 · ▲ THRESHOLD {thr:.2f}</text>')
    if not arm:
        bph = w["picks"] * 3600 / max(w["sim_t"], 1)
        s.append(f'<text x="{TX+240}" y="576" font-size="11" font-weight="800" fill="{BLUE}" font-family="Consolas,monospace">PICKS {w["picks"]} · COLLAPSES {w["collapses"]} · {bph:.0f} BPH</text>')
    if w["flash"] > 0:
        s.append(f'<rect x="{TX-26}" y="{TY-34}" width="{TW+70}" height="{TH+60}" fill="{RED}" opacity="{w["flash"]*0.22:.2f}" rx="8"/>')
    if estop:
        s.append(f'<rect x="{TX}" y="{TY+TH/2-24}" width="{TW}" height="48" rx="8" fill="#7F1D1D" opacity="0.92"/>')
        s.append(f'<text x="{TX+TW/2}" y="{TY+TH/2+6}" font-size="17" font-weight="900" letter-spacing="3" fill="#fff" text-anchor="middle">⛔ E-STOP — SAFE-STATE HOLD</text>')
    elif w["done"]:
        s.append(f'<rect x="{TX}" y="{TY+TH/2-24}" width="{TW}" height="48" rx="8" fill="#064E3B" opacity="0.92"/>')
        s.append(f'<text x="{TX+TW/2}" y="{TY+TH/2+6}" font-size="15" font-weight="900" letter-spacing="2" fill="{GREEN}" text-anchor="middle">✓ TRAILER CLEARED · {w["picks"]} PICKS · {w["collapses"]} COLLAPSES</text>')
    s.append("</g></svg>")
    return "".join(s)


def render_histogram(w: dict, thr: float) -> str:
    risks = [b["risk"] for b in w["boxes"] if b["status"] == "stacked"]
    bins = [0] * 10
    for r in risks:
        bins[min(9, int(r * 10))] += 1
    mx = max(bins) or 1
    s = [f'<svg viewBox="0 0 340 168" width="100%" role="img" aria-label="Risk distribution" style="display:block">']
    for i in range(4):
        y = 138 - i * 36
        s.append(f'<line x1="30" y1="{y}" x2="330" y2="{y}" stroke="{LINE}" stroke-width="0.6"/>')
    for i, n in enumerate(bins):
        x = 34 + i * 29.5; hgt = (n / mx) * 108
        c = risk_color((i + 0.5) / 10)
        s.append(f'<rect x="{x:.1f}" y="{138-hgt:.1f}" width="24" height="{hgt:.1f}" rx="3" fill="{c}" opacity="0.9"/>')
        if n:
            s.append(f'<text x="{x+12:.1f}" y="{132-hgt:.1f}" font-size="9" fill="{TEXT}" text-anchor="middle" font-family="Consolas,monospace">{n}</text>')
    tx = 34 + thr * 295
    s.append(f'<line x1="{tx:.1f}" y1="22" x2="{tx:.1f}" y2="140" stroke="{TEXT}" stroke-width="1.4" stroke-dasharray="4 3"/>')
    s.append(f'<text x="{tx:.1f}" y="16" font-size="8.5" fill="{TEXT}" text-anchor="middle" font-family="Consolas,monospace">HOLD &gt; {thr:.2f}</text>')
    s.append(f'<text x="34" y="154" font-size="8" fill="{MUT}" font-family="Consolas,monospace">0.0</text>')
    s.append(f'<text x="322" y="154" font-size="8" fill="{MUT}" text-anchor="end" font-family="Consolas,monospace">1.0</text>')
    s.append(f'<text x="180" y="164" font-size="8" letter-spacing="2" fill="{MUT}" text-anchor="middle">REMOVAL-RISK DISTRIBUTION (STACKED)</text></svg>')
    return "".join(s)


def render_trend(h: dict) -> str:
    a, b = h["bph_t"], h["bph_g"]
    if len(a) < 2:
        a = [0, 0]; b = [0, 0]
    mx = max(max(a), max(b), 1) * 1.15
    def pts(vals: list[float]) -> str:
        return " ".join(f"{30+i/(len(vals)-1)*292:.1f},{138-(v/mx)*108:.1f}" for i, v in enumerate(vals))
    s = [f'<svg viewBox="0 0 340 168" width="100%" role="img" aria-label="Throughput trend" style="display:block">']
    for i in range(4):
        y = 138 - i * 36
        s.append(f'<line x1="30" y1="{y}" x2="330" y2="{y}" stroke="{LINE}" stroke-width="0.6"/>')
        s.append(f'<text x="26" y="{y+3}" font-size="7.5" fill="{MUT}" text-anchor="end" font-family="Consolas,monospace">{mx*i/3:.0f}</text>')
    s.append(f'<polyline points="{pts(b)}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-dasharray="5 3" opacity="0.9"/>')
    s.append(f'<polyline points="{pts(a)}" fill="none" stroke="{AMBER}" stroke-width="2.4"/>')
    s.append(f'<circle cx="24" cy="18" r="4" fill="{AMBER}"/><text x="32" y="21" font-size="9" fill="{TEXT}" font-family="Consolas,monospace">TRUCKLOAD {a[-1]:.0f}</text>')
    s.append(f'<circle cx="160" cy="18" r="4" fill="{BLUE}"/><text x="168" y="21" font-size="9" fill="{TEXT}" font-family="Consolas,monospace">GREEDY {b[-1]:.0f}</text>')
    s.append(f'<text x="180" y="164" font-size="8" letter-spacing="2" fill="{MUT}" text-anchor="middle">BOXES / HOUR · LIVE</text></svg>')
    return "".join(s)


def render_gauge(risk: float, thr: float) -> str:
    r = 54; cx, cy = 78, 74
    arc_len = math.pi * r
    dash = arc_len * clamp(risk)
    ang = math.pi * (1 - clamp(risk))
    nx, ny = cx + (r - 12) * math.cos(ang), cy - (r - 12) * math.sin(ang)
    ta = math.pi * (1 - thr)
    tx1, ty1 = cx + (r + 4) * math.cos(ta), cy - (r + 4) * math.sin(ta)
    tx2, ty2 = cx + (r - 8) * math.cos(ta), cy - (r - 8) * math.sin(ta)
    col = risk_color(risk)
    return (f'<svg viewBox="0 0 156 92" width="156" aria-label="risk gauge">'
            f'<path d="M {cx-r} {cy} A {r} {r} 0 0 1 {cx+r} {cy}" fill="none" stroke="#1E2A3E" stroke-width="11" stroke-linecap="round"/>'
            f'<path d="M {cx-r} {cy} A {r} {r} 0 0 1 {cx+r} {cy}" fill="none" stroke="{col}" stroke-width="11" stroke-linecap="round" stroke-dasharray="{dash:.1f} {arc_len:.1f}"/>'
            f'<line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" stroke="{TEXT}" stroke-width="2.4"/>'
            f'<line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="{TEXT}" stroke-width="2.6" stroke-linecap="round"/>'
            f'<circle cx="{cx}" cy="{cy}" r="5" fill="{TEXT}"/>'
            f'<text x="{cx}" y="{cy+16}" font-size="15" font-weight="800" fill="{col}" text-anchor="middle" font-family="Consolas,monospace">{risk:.2f}</text></svg>')


def render_bench_chart(agg: dict) -> str:
    panels = [("bph", "BOXES / HOUR", "higher ↑ better"), ("coll", "COLLAPSES / 100 PICKS", "lower ↓ better"),
              ("dmg", "DAMAGE RATE %", "lower ↓ better"), ("pose", "POSE ACCURACY %", "higher ↑ better")]
    s = [f'<svg viewBox="0 0 960 250" width="100%" role="img" aria-label="Benchmark results with confidence intervals" style="display:block">'
         f'<defs><pattern id="bm-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="none"/><line x1="0" y1="0" x2="0" y2="6" stroke="#0B0F14" stroke-width="2" opacity="0.5"/></pattern></defs>']
    for pi, (key, title, hint) in enumerate(panels):
        x0 = pi * 240 + 12
        mt, ct = agg["truckload"][key]; mg, cg = agg["greedy"][key]
        mx = max(mt + ct, mg + cg, 1e-6) * 1.22
        s.append(f'<text x="{x0+108}" y="20" font-size="10.5" font-weight="800" letter-spacing="1" fill="{TEXT}" text-anchor="middle">{title}</text>')
        s.append(f'<text x="{x0+108}" y="34" font-size="8" fill="{MUT}" text-anchor="middle">{hint}</text>')
        s.append(f'<line x1="{x0+16}" y1="208" x2="{x0+200}" y2="208" stroke="{LINE}" stroke-width="1.2"/>')
        for bi, (m, c, col, lab, hatch) in enumerate([(mt, ct, AMBER, "TRUCKLOAD", ""), (mg, cg, BLUE, "GREEDY", 'url(#bm-hatch)')]):
            bx = x0 + 42 + bi * 84; hgt = (m / mx) * 158
            s.append(f'<rect x="{bx}" y="{208-hgt:.1f}" width="52" height="{hgt:.1f}" rx="4" fill="{col}"/>')
            if hatch:
                s.append(f'<rect x="{bx}" y="{208-hgt:.1f}" width="52" height="{hgt:.1f}" rx="4" fill="{hatch}"/>')
            y1 = 208 - ((m + c) / mx) * 158; y2 = 208 - ((max(m - c, 0)) / mx) * 158
            s.append(f'<line x1="{bx+26}" y1="{y1:.1f}" x2="{bx+26}" y2="{y2:.1f}" stroke="{TEXT}" stroke-width="1.8"/>')
            s.append(f'<line x1="{bx+18}" y1="{y1:.1f}" x2="{bx+34}" y2="{y1:.1f}" stroke="{TEXT}" stroke-width="1.8"/>')
            s.append(f'<line x1="{bx+18}" y1="{y2:.1f}" x2="{bx+34}" y2="{y2:.1f}" stroke="{TEXT}" stroke-width="1.8"/>')
            s.append(f'<text x="{bx+26}" y="{y1-6:.1f}" font-size="10.5" font-weight="800" fill="{TEXT}" text-anchor="middle" font-family="Consolas,monospace">{m:.1f}</text>')
            s.append(f'<text x="{bx+26}" y="224" font-size="8" font-weight="700" fill="{col}" text-anchor="middle" letter-spacing="1">{lab}</text>')
            s.append(f'<text x="{bx+26}" y="236" font-size="7.5" fill="{MUT}" text-anchor="middle" font-family="Consolas,monospace">±{c:.1f} (95% CI)</text>')
    s.append("</svg>")
    return "".join(s)


# ---------------------------------------------------------------------------
# ORIGINAL VISUAL CONCEPT — vector twin of the generated artwork (offline)
# ---------------------------------------------------------------------------
CONCEPT_GRID = [
    [0.35, 0.30, 0.45, 0.25, 0.62, 0.33, 0.28],
    [0.30, 0.55, 0.40, 0.88, 0.50, 0.36, 0.42],
    [0.86, 0.48, 0.34, -1.0, 0.44, 0.52, 0.30],
    [0.60, 0.42, 0.28, 0.38, 0.56, 0.40, 0.34],
    [0.22, 0.30, 0.26, 0.32, 0.28, 0.24, 0.30],
]


def concept_poster_svg() -> str:
    """Built-in vector poster of the original concept (cutaway trailer, risk wall,
    amber arm lifting the green box, conveyor, quarantine bin, risk legend)."""
    x0, y0, cw, ch = 76, 92, 82, 56
    s = [f'<svg viewBox="0 0 900 440" width="100%" role="img" '
         f'aria-label="Original TruckLoad visual concept poster" style="display:block;border-radius:14px;'
         f'border:1px solid {LINE};background:linear-gradient(180deg,#0C1220,#090D14)">']
    s.append(f'''<defs>
<pattern id="cp-hz" width="26" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="13" height="14" fill="{AMBER}"/><rect x="13" width="13" height="14" fill="#14100A"/></pattern>
<linearGradient id="cp-risk" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{GREEN}"/><stop offset="0.35" stop-color="{YELLOW}"/><stop offset="0.65" stop-color="{ORANGE}"/><stop offset="1" stop-color="{RED}"/></linearGradient>
<linearGradient id="cp-arm" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{AMBER}"/><stop offset="1" stop-color="{ORANGE}"/></linearGradient>
</defs>''')
    s.append(f'<circle cx="720" cy="46" r="110" fill="{AMBER}" opacity="0.06"/>')
    s.append(f'<circle cx="170" cy="34" r="80" fill="{BLUE}" opacity="0.05"/>')
    s.append(f'<rect x="52" y="52" width="620" height="330" fill="none" stroke="#2A3650" stroke-width="3" rx="6"/>')
    s.append(f'<rect x="52" y="52" width="620" height="26" rx="5" fill="#1B2536" stroke="{LINE}"/>')
    for i in range(26):
        rx = 60 + i * 23.6
        s.append(f'<line x1="{rx:.0f}" y1="55" x2="{rx:.0f}" y2="75" stroke="#243044" stroke-width="2"/>')
    s.append(f'<text x="72" y="70" font-size="14" font-weight="900" letter-spacing="6" fill="#C7CDD8" opacity="0.9" font-family="Consolas,monospace">TRUCKLOAD</text>')
    s.append(f'<rect x="64" y="82" width="596" height="292" fill="#0E141D"/>')
    s.append(f'<rect x="64" y="374" width="596" height="26" fill="#131B29"/>')
    for r, row in enumerate(CONCEPT_GRID):
        for c, val in enumerate(row):
            if val < 0:
                continue
            bx, by = x0 + c * cw, y0 + r * ch
            col = risk_color(val)
            s.append(f'<rect x="{bx}" y="{by}" width="{cw-4}" height="{ch-4}" rx="3" fill="{col}" opacity="0.93" stroke="{BG}" stroke-width="1.5"/>')
            s.append(f'<line x1="{bx+(cw-4)/2:.0f}" y1="{by+3}" x2="{bx+(cw-4)/2:.0f}" y2="{by+7}" stroke="{mix(col,BG,0.45)}" stroke-width="3"/>')
            if val > 0.8:
                lx, ly = bx + (cw - 4) / 2, by + (ch - 4) / 2
                s.append(f'<rect x="{lx-6:.0f}" y="{ly-2:.0f}" width="12" height="10" rx="2" fill="#fff"/>')
                s.append(f'<path d="M {lx-4:.0f} {ly-2:.0f} v-4 a4 4 0 0 1 8 0 v4" fill="none" stroke="#fff" stroke-width="2.4"/>')
    lx0, ly0 = x0 + 3 * cw + 24, y0 + 2 * ch - 12
    s.append(f'<rect x="{lx0}" y="{ly0}" width="88" height="64" rx="3" fill="{risk_color(0.05)}" stroke="{BG}" stroke-width="2"/>')
    for cx, cy in ((lx0, ly0), (lx0 + 88, ly0), (lx0, ly0 + 64), (lx0 + 88, ly0 + 64)):
        s.append(f'<path d="M {cx-8} {cy} h8 M {cx} {cy-8} v8" stroke="{BLUE}" stroke-width="2.4" fill="none"/>')
    s.append(f'<line x1="{lx0+44}" y1="{ly0+64}" x2="{lx0+44}" y2="{ly0+110}" stroke="{TEXT}" stroke-width="1" opacity="0.6"/>')
    s.append(f'<line x1="{lx0+44}" y1="{ly0+104}" x2="{lx0+44}" y2="{ly0+116}" stroke="{TEXT}" stroke-width="1.6"/>')
    s.append(f'<rect x="{lx0+18}" y="{ly0-16}" width="54" height="10" rx="3" fill="#22304A" stroke="{BLUE}" stroke-width="1.5"/>')
    for ox in (-16, 0, 16):
        s.append(f'<circle cx="{lx0+44+ox}" cy="{ly0-4}" r="4" fill="{BLUE}" opacity="0.9"/>')
    s.append(f'<path d="M 735 330 L 690 236 L {lx0+44} {ly0-14}" fill="none" stroke="url(#cp-arm)" stroke-width="17" stroke-linecap="round" stroke-linejoin="round"/>')
    s.append(f'<path d="M 735 330 L 690 236 L {lx0+44} {ly0-14}" fill="none" stroke="#FFE0A3" stroke-width="5" stroke-linecap="round" opacity="0.5"/>')
    s.append(f'<circle cx="735" cy="330" r="10" fill="#1A2230" stroke="{AMBER}" stroke-width="3"/>')
    s.append(f'<circle cx="690" cy="236" r="8" fill="#1A2230" stroke="{AMBER}" stroke-width="3"/>')
    s.append(f'<rect x="700" y="330" width="72" height="50" rx="6" fill="#1A2230" stroke="{LINE}"/>')
    s.append(f'<rect x="700" y="330" width="72" height="8" fill="url(#cp-hz)"/>')
    s.append(f'<circle cx="716" cy="384" r="9" fill="#0D1320" stroke="{MUT}" stroke-width="2"/>')
    s.append(f'<circle cx="756" cy="384" r="9" fill="#0D1320" stroke="{MUT}" stroke-width="2"/>')
    s.append(f'<rect x="790" y="300" width="104" height="26" rx="4" fill="#101724" stroke="{LINE}"/>')
    for i in range(5):
        s.append(f'<circle cx="{800+i*21}" cy="313" r="5" fill="#1B2536" stroke="{TEAL}" stroke-width="1.2"/>')
    for i, tc in enumerate([KRAFT, "#B4855B", "#D9AE7E"]):
        s.append(f'<rect x="{794+i*34}" y="272" width="30" height="28" rx="2" fill="{tc}" stroke="{BG}"/>')
    s.append(f'<rect x="800" y="352" width="66" height="36" rx="4" fill="none" stroke="{RED}" stroke-width="2" stroke-dasharray="6 4"/>')
    s.append(f'<polygon points="812,384 820,362 838,358 852,368 850,384" fill="{KRAFT}" stroke="{BG}"/>')
    s.append(f'<rect x="0" y="400" width="900" height="12" fill="url(#cp-hz)" opacity="0.85"/>')
    s.append(f'<rect x="0" y="412" width="900" height="28" fill="#0A0D13"/>')
    s.append(f'<rect x="64" y="416" width="210" height="9" rx="4" fill="url(#cp-risk)"/>')
    for i, lab in enumerate(("SAFE", "CAUTION", "LOCKED")):
        s.append(f'<text x="{64+i*70}" y="436" font-size="9" letter-spacing="2" fill="{MUT}" font-family="Consolas,monospace">{lab}</text>')
    s.append(f'<text x="836" y="436" font-size="9" letter-spacing="2" fill="{MUT}" text-anchor="end" font-family="Consolas,monospace">ORIGINAL VISUAL CONCEPT · COLLAPSE-RISK UNLOADING</text>')
    s.append("</svg>")
    return "".join(s)


def concept_art_source() -> str | None:
    """Prefer the exact generated artwork: local file next to app.py, else URL."""
    if CONCEPT_ART_URL:
        return CONCEPT_ART_URL
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("concept.png", "concept.jpg", "concept.jpeg", "concept.webp"):
        p = os.path.join(here, name)
        if os.path.exists(p):
            return p
    return None


ARCH_SVG = f"""<svg viewBox="0 0 960 300" width="100%" role="img" aria-label="TruckLoad architecture" style="display:block">
<rect x="0" y="0" width="960" height="300" rx="14" fill="#0E141D" stroke="{LINE}"/>
<text x="24" y="30" font-size="10" letter-spacing="3" fill="{MUT}" font-weight="800">SENSE → ESTIMATE → PLAN → CONTROL · ROS 2 NODES / PYTHON MODULES</text>
<rect x="24" y="44" width="912" height="30" rx="8" fill="#121A28" stroke="{LINE}"/>
<text x="40" y="63" font-size="9.5" fill="{TEAL}" font-family="Consolas,monospace">OBSERVABILITY · rosbag2/MCAP · Foxglove · per-episode metric logging · DVC-versioned datasets · MLflow registry</text>
{"".join(f'''<g><rect x="{24+i*154}" y="100" width="138" height="72" rx="10" fill="#151D2B" stroke="{c}" stroke-width="1.6"/>
<text x="{93+i*154}" y="126" font-size="11" font-weight="800" fill="{TEXT}" text-anchor="middle">{n}</text>
<text x="{93+i*154}" y="144" font-size="8.5" fill="{c}" text-anchor="middle" font-family="Consolas,monospace">{hz}</text>
<text x="{93+i*154}" y="160" font-size="7.5" fill="{MUT}" text-anchor="middle" font-family="Consolas,monospace">{sub}</text></g>
{f'<path d="M {162+i*154} 136 L {178+i*154} 136" stroke="{MUT}" stroke-width="2"/><polygon points="{174+i*154},131 {182+i*154},136 {174+i*154},141" fill="{MUT}"/>' if i < 5 else ''}'''
for i, (n, hz, sub, c) in enumerate([
 ("RGB-D camera", "30 Hz", "/truckload/state", TEAL),
 ("Box fitter", "15 Hz", "SAM + pose fit", TEAL),
 ("Stack model", "15 Hz", "contact graph", VIOLET),
 ("Stability GNN", "15 Hz", "/truckload/prediction", VIOLET),
 ("Pick planner", "&lt;100 ms replan", "MCTS / lookahead", AMBER),
 ("Manipulator", "500 Hz control", "impedance + vacuum", ORANGE)]))}
<rect x="24" y="200" width="912" height="58" rx="10" fill="#1A1216" stroke="{RED}" stroke-width="1.6"/>
<text x="40" y="224" font-size="11" font-weight="800" fill="{RED}">⛔ INDEPENDENT SAFETY LAYER</text>
<text x="40" y="242" font-size="9" fill="{TEXT}" font-family="Consolas,monospace">watchdog · force ≤ 120 N · TCP ≤ 0.8 m/s · e-stop · safe-state hold · /truckload/safety_status · ISO 10218 / ISO/TS 15066</text>
{"".join(f'<line x1="{93+i*154}" y1="172" x2="{93+i*154}" y2="200" stroke="{RED}" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.7"/>' for i in range(6))}
<text x="24" y="284" font-size="8.5" fill="{MUT}" font-family="Consolas,monospace">action /truckload/execute · service /truckload/configure (sim / hil / real) · REST /v1/truckload/episodes|metrics|runs · SROS2 + OAuth2</text>
</svg>"""


# ============================================================================
# UI COMPONENT BUILDERS
# ============================================================================

def kpi_card(lab: str, val: str, sub: str, spark_svg: str, delta: str = "", good: bool = True) -> str:
    dcol = GREEN if good else RED
    dh = f'<span style="color:{dcol};font-weight:800;font-size:.72rem">{delta}</span>' if delta else ""
    return (f'<div class="tl-card"><div class="tl-lab">{lab}</div>'
            f'<div class="tl-val">{val}</div><div class="tl-sub">{sub} {dh}</div>'
            f'<div style="margin-top:6px">{spark_svg}</div></div>')


def bar_html(v: float, lim: float, unit: str) -> str:
    r = clamp(v / lim)
    col = GREEN if r < 0.6 else YELLOW if r < 0.85 else RED
    return (f'<div style="display:flex;justify-content:space-between;font-size:.7rem;margin:6px 0 3px">'
            f'<span style="color:{MUT}">{unit}</span><span style="font-family:Consolas,monospace;color:{col}">{v:.2f} / {lim:.2f}</span></div>'
            f'<div class="tl-bar"><i style="width:{r*100:.0f}%;background:{col}"></i></div>')


SEV_COL = {"info": BLUE, "ok": GREEN, "warn": YELLOW, "danger": RED, "plan": VIOLET}


def feed_html() -> str:
    rows = []
    for ev in st.session_state.events[:30]:
        c = SEV_COL.get(ev["sev"], MUT)
        rows.append(f'<div class="tl-ev"><time>{fmt_clock(ev["t"])}</time>'
                    f'<span class="tag" style="color:{c};background:{c}1A;border:1px solid {c}55">{ev["tag"]}</span>'
                    f'<span style="color:{TEXT}">{esc(ev["msg"])}</span></div>')
    return f'<div class="tl-feed">{"".join(rows) or "<div class=tl-note>No events yet.</div>"}</div>'


def pick_card(w: dict, thr: float) -> str:
    b = w["target"]
    if b is None:
        inner = (f'<div class="tl-note" style="margin:8px 0">Planner idle — '
                 f'{"trailer cleared ✓" if w["done"] else "scanning wall…"}</div>')
        gauge = render_gauge(0.0, thr)
    else:
        gauge = render_gauge(b["risk"], thr)
        mode = "CAREFUL" if w["careful"] else "STANDARD"
        mcol = YELLOW if w["careful"] else GREEN
        pads = 4 if b["w"] > 0.3 else 2
        grasp = f"vacuum · {pads}-pad" + (" · low-P" if b["fragile"] else "")
        phases = ["reach", "grasp", "lift", "place", "return"]
        chips = "".join(
            f'<span class="tl-chip" style="{"border-color:"+BLUE+";color:"+BLUE if p==w["phase"] else "color:"+MUT}">{p.upper()}</span>'
            for p in phases)
        prog = clamp(w["phase_t"] / w["durations"].get(w["phase"], 1))
        inner = f"""
<div style="display:flex;gap:12px;align-items:center">
 {gauge}
 <div style="flex:1">
  <div style="font-family:Consolas,monospace;font-size:1.25rem;font-weight:800;color:{TEXT}">{b["id"]}</div>
  <div class="tl-sub">{b["mass"]:.1f} kg · load above {b["load_t"]:.0f} kg</div>
  <div class="tl-sub">{grasp} · {"FRAGILE" if b["fragile"] else "standard carton"}</div>
  <span class="tl-chip" style="color:{mcol};border-color:{mcol}">{mode}</span>
 </div>
</div>
<div style="margin-top:8px">{chips}</div>
<div class="tl-bar" style="margin-top:6px"><i style="width:{prog*100:.0f}%;background:{BLUE}"></i></div>
<div class="tl-sub" style="margin-top:4px">replan {st.session_state.replan_ms:.1f} ms · dynamic re-estimation after every pick</div>"""
    held = [x for x in w["boxes"] if x["status"] == "stacked" and x["reachable"] and x["risk"] > thr][:4]
    hh = "".join(f'<span class="tl-chip" style="color:{RED};border-color:{RED}66">🔒 {x["id"]} {x["risk"]:.2f}</span>' for x in held)
    held_html = f'<div style="margin-top:8px"><div class="tl-lab">Held above threshold</div>{hh or "<span class=tl-sub>none — wall is defused</span>"}</div>'
    return f'<div class="tl-card"><div class="tl-lab">🎯 Current pick · stability-aware planner</div>{inner}{held_html}</div>'


def safety_card(w: dict) -> str:
    ss = st.session_state
    if ss.estop:
        stat, scol = "E-STOP", RED
    elif w["shake"] > 0.2 or w["force"] > FORCE_LIM * 0.85:
        stat, scol = "CAUTION", YELLOW
    else:
        stat, scol = "NOMINAL", GREEN
    pulse = 0.5 + 0.5 * math.sin(ss.tick * 0.9)
    reason = f'<div class="tl-sub" style="color:{RED};margin-top:6px">{esc(ss.estop_reason)}</div>' if ss.estop else ""
    return f"""<div class="tl-card">
<div style="display:flex;justify-content:space-between;align-items:center">
 <div class="tl-lab">🛡 Independent safety watchdog</div>
 <span class="tl-pill" style="color:{scol};border-color:{scol}"><span class="tl-dot" style="background:{scol};opacity:{0.4+0.6*pulse:.2f}"></span>{stat}</span>
</div>
{bar_html(w["force"], FORCE_LIM, "gripper force (N)")}
{bar_html(w["speed"], SPEED_LIM, "TCP speed (m/s)")}
{reason}
<div style="margin-top:8px"><span class="tl-chip">ISO 10218</span><span class="tl-chip">ISO/TS 15066</span><span class="tl-chip">Cat-2 stop · safe hold</span><span class="tl-chip">500 Hz loop</span></div>
</div>"""


def bench_tables(res: dict) -> tuple[str, str, str]:
    agg = res["agg"]
    rows = []
    specs = [("bph", "Boxes / hour", True), ("coll", "Collapse events / 100 picks", False),
             ("dmg", "Damage rate %", False), ("pose", "Perception (pose) accuracy %", True)]
    for key, lab, higher in specs:
        mt, ct = agg["truckload"][key]; mg, cg = agg["greedy"][key]
        delta = (mt - mg) / max(abs(mg), 1e-6) * 100
        good = (delta > 0) == higher
        dcol = GREEN if good else RED
        rows.append(f'<tr><td style="font-family:inherit;color:{TEXT}">{lab}</td>'
                    f'<td style="color:{AMBER}">{mt:.1f} ± {ct:.1f}</td>'
                    f'<td style="color:{BLUE}">{mg:.1f} ± {cg:.1f}</td>'
                    f'<td style="color:{dcol};font-weight:800">{delta:+.0f}%</td></tr>')
    summary = (f'<table class="tl-table"><tr><th>Metric (mean ± 95% CI, n=5 seeds)</th>'
               f'<th style="color:{AMBER}">TruckLoad</th><th style="color:{BLUE}">Top-down greedy</th><th>Δ</th></tr>'
               + "".join(rows) + "</table>")
    tax_rows = []
    all_tax = sorted(set(res["tax"]["truckload"]) | set(res["tax"]["greedy"]))
    for t in all_tax:
        a = res["tax"]["truckload"].get(t, 0); g = res["tax"]["greedy"].get(t, 0)
        mx = max(a, g, 1)
        tax_rows.append(f'<tr><td style="font-family:inherit;color:{TEXT}">{esc(t)}</td>'
                        f'<td><div class="tl-bar" style="width:110px"><i style="width:{a/mx*100:.0f}%;background:{AMBER}"></i></div></td>'
                        f'<td style="color:{AMBER}">{a}</td>'
                        f'<td><div class="tl-bar" style="width:110px"><i style="width:{g/mx*100:.0f}%;background:{BLUE}"></i></div></td>'
                        f'<td style="color:{BLUE}">{g}</td></tr>')
    tax = (f'<table class="tl-table"><tr><th>Failure taxonomy</th><th></th><th style="color:{AMBER}">TL</th><th></th><th style="color:{BLUE}">GR</th></tr>'
           + ("".join(tax_rows) or f'<tr><td colspan="5" style="color:{GREEN}">No failure events recorded 🎉</td></tr>') + "</table>")
    seed_rows = []
    for pol in ("truckload", "greedy"):
        for r in res["runs"][pol]:
            c = AMBER if pol == "truckload" else BLUE
            seed_rows.append(f'<tr><td style="color:{c}">{pol}</td><td>{r["seed"]}</td><td>{r["picks"]}</td>'
                             f'<td>{r["bph"]:.0f}</td><td>{r["coll"]:.1f}</td><td>{r["dmg"]:.1f}</td><td>{r["fallen"]}</td></tr>')
    per_seed = (f'<table class="tl-table"><tr><th>Policy</th><th>Seed</th><th>Picks</th><th>BPH</th>'
                f'<th>Coll/100</th><th>Dmg %</th><th>Fallen</th></tr>' + "".join(seed_rows) + "</table>")
    return summary, tax, per_seed


# ============================================================================
# PAGE SETUP / STATE / CALLBACKS
# ============================================================================
st.set_page_config(page_title="TruckLoad · Collapse-Risk Unloading", page_icon="🚚",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)


def bootstrap() -> None:
    ss = st.session_state
    ss.world_seed = 7; ss.episode = 1; ss.tick = 0
    ss.nx_wall, ss.nz_wall = 7, 2
    ss.running = True; ss.estop = False; ss.estop_reason = ""
    ss.pending_jolt = None; ss.replan_ms = 0.0
    ss.events = []; ss.toasts = []
    ss.fleet = dict(episodes=0, picks=0, coll_t=0, coll_g=0)
    ss.hist = dict(bph_t=[], bph_g=[], coll_t=[], coll_g=[], dmg_t=[], pose=[])
    ss.bench = None; ss.bench_request = False
    ss.worlds = dict(tl=spawn_world(7, 7, 2, "truckload", 0),
                     gr=spawn_world(7, 7, 2, "greedy", 1))
    add_ev("ok", "SIM", "Demo auto-started — seed 7 box wall spawned, perception graph built, unloading engaged")


if "worlds" not in st.session_state:
    bootstrap()


def cb_runpause() -> None:
    st.session_state.running = not st.session_state.running


def cb_step() -> None:
    if not st.session_state.running:
        step_all()


def cb_estop() -> None:
    if not st.session_state.estop:
        st.session_state.estop = True
        st.session_state.estop_reason = "Operator e-stop — controlled hold, drives safe"
        add_ev("danger", "SAFE", "Operator E-STOP pressed — safe-state hold engaged")


def cb_resume() -> None:
    st.session_state.estop = False
    st.session_state.estop_reason = ""
    add_ev("ok", "SAFE", "E-stop reset — watchdog re-armed, resuming operation")


def cb_jolt() -> None:
    st.session_state.pending_jolt = float(st.session_state.jolt_mag)


def cb_rebuild() -> None:
    ss = st.session_state
    ss.world_seed = int(ss.seed_num); ss.episode += 1
    ss.nx_wall, ss.nz_wall = int(ss.nx_wall_w), int(ss.nz_wall_w)
    ss.estop = False; ss.estop_reason = ""
    ss.hist = dict(bph_t=[], bph_g=[], coll_t=[], coll_g=[], dmg_t=[], pose=[])
    ss.worlds = dict(tl=spawn_world(ss.world_seed, ss.nx_wall, ss.nz_wall, ss.policy_run, 0),
                     gr=spawn_world(ss.world_seed, ss.nx_wall, ss.nz_wall, "greedy", 1))
    add_ev("ok", "SIM", f"Wall rebuilt — seed {ss.world_seed}, {ss.nx_wall} cols × {ss.nz_wall} layers")


def cb_dice() -> None:
    st.session_state.seed_num = int(np.random.default_rng().integers(1, 9999))


def cb_next() -> None:
    ss = st.session_state
    ss.world_seed += 1; ss.episode += 1
    ss.hist = dict(bph_t=[], bph_g=[], coll_t=[], coll_g=[], dmg_t=[], pose=[])
    ss.worlds = dict(tl=spawn_world(ss.world_seed, ss.nx_wall, ss.nz_wall, ss.policy_run, 0),
                     gr=spawn_world(ss.world_seed, ss.nx_wall, ss.nz_wall, "greedy", 1))
    add_ev("ok", "SIM", f"Next trailer — seed {ss.world_seed}")


def cb_bench() -> None:
    st.session_state.bench_request = True


# ---------------- SIDEBAR — permanent live control deck ----------------
with st.sidebar:
    st.markdown(f"""<div style="display:flex;align-items:center;gap:10px;margin-bottom:2px">
<svg width="34" height="34" viewBox="0 0 34 34"><rect x="2" y="8" width="24" height="18" rx="3" fill="none" stroke="{AMBER}" stroke-width="2.4"/><rect x="26" y="13" width="6" height="13" rx="2" fill="{ORANGE}"/><circle cx="9" cy="28" r="3" fill="{TEXT}"/><circle cx="22" cy="28" r="3" fill="{TEXT}"/><rect x="7" y="13" width="6" height="6" fill="{GREEN}"/><rect x="15" y="13" width="6" height="6" fill="{YELLOW}"/></svg>
<div><div style="font-weight:900;letter-spacing:.14em;font-size:1.0rem">TRUCKLOAD</div>
<div style="font-size:.6rem;color:{MUT};letter-spacing:.1em">MISSION CONTROL · v0.1-sim</div></div></div>
<div class="tl-hazard"></div>""", unsafe_allow_html=True)

    st.selectbox("Main-arm policy", ["truckload", "greedy", "random"], key="policy_run",
                 format_func=lambda p: {"truckload": "🧠 Stability-aware (TruckLoad)",
                                        "greedy": "📏 Top-down greedy", "random": "🎲 Random"}[p],
                 help="Switch the live arm's planner. The twin viewer always runs the greedy baseline.")
    st.slider("Collapse-risk threshold", 0.05, 0.60, 0.35, 0.01, key="thr_run",
              help="Boxes scoring above this removal risk are held (🔒) until dependents clear.")
    st.slider("Simulation speed ×", 1, 4, 2, key="speed_run")
    st.slider("Disturbance magnitude (g)", 0.10, 1.00, 0.45, 0.05, key="jolt_mag",
              help="≥ 0.70 g trips the watchdog protective stop.")
    st.button("⚡ Inject dock jolt", on_click=cb_jolt, use_container_width=True)
    st.toggle("Original concept art banner", True, key="concept_art",
              help="Shows the generated concept artwork (concept.png / CONCEPT_ART_URL) or its built-in vector twin above the live simulation.")
    st.markdown(f'<div class="tl-lab" style="margin:12px 0 4px">Wall generator · applies on rebuild</div>', unsafe_allow_html=True)
    st.slider("Columns", 5, 9, 7, key="nx_wall_w")
    st.slider("Depth layers", 1, 3, 2, key="nz_wall_w")
    c1, c2 = st.columns([2, 1])
    c1.number_input("Rebuild seed", 1, 9999, 7, key="seed_num")
    c2.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
    c2.button("🎲", on_click=cb_dice, help="Randomize seed")
    st.button("🧱 Rebuild box wall", on_click=cb_rebuild, type="primary", use_container_width=True)
    st.toggle("Box ID / mass labels", True, key="labels_on")
    st.toggle("Damage overlay + detection", True, key="dmg_on")
    st.toggle("Ambient dock vibration", True, key="vib_on",
              help="Periodic 0.12–0.30 g jolts topple marginal boxes — TruckLoad defuses them early.")
    st.toggle("Auto-dispatch next trailer", True, key="auto_next")
    st.markdown('<div class="tl-hazard"></div>', unsafe_allow_html=True)
    with st.container(key="estop_side"):
        st.button("⛔ E-STOP", on_click=cb_estop, use_container_width=True)
    if st.session_state.estop:
        with st.container(key="resume_side"):
            st.button("▶ RESET & RESUME", on_click=cb_resume, use_container_width=True)
    st.markdown(f'<div class="tl-lab" style="margin:12px 0 4px">Export episode</div>', unsafe_allow_html=True)
    tl = st.session_state.worlds["tl"]; gr = st.session_state.worlds["gr"]
    report = dict(
        project="TruckLoad", episode=st.session_state.episode, seed=st.session_state.world_seed,
        config=dict(threshold=st.session_state.thr_run, policy=st.session_state.policy_run,
                    columns=tl["nx"], layers=tl["nz"]),
        truckload=dict(picks=tl["picks"], collapses=tl["collapses"], fallen=tl["fallen"],
                       damage_new=tl["damage_new"], sim_time_s=round(tl["sim_t"], 1),
                       bph=round(tl["picks"] * 3600 / max(tl["sim_t"], 1), 1),
                       taxonomy=dict(tl["taxonomy"])),
        baseline=dict(picks=gr["picks"], collapses=gr["collapses"], fallen=gr["fallen"],
                      damage_new=gr["damage_new"], bph=round(gr["picks"] * 3600 / max(gr["sim_t"], 1), 1)),
        fleet=st.session_state.fleet,
        boxes=[dict(id=b["id"], mass=round(b["mass"], 1), fragile=b["fragile"],
                    status=b["status"], risk=round(b["risk"], 3)) for b in tl["boxes"]],
        events=st.session_state.events)
    st.download_button("⬇ Episode report (JSON)", json.dumps(report, indent=2, default=str),
                       f"truckload_episode_{st.session_state.episode}.json", "application/json",
                       use_container_width=True)
    buf = io.StringIO(); cw = csv.writer(buf)
    cw.writerow(["sim_time_s", "severity", "source", "message"])
    for ev in st.session_state.events:
        cw.writerow([round(ev["t"], 1), ev["sev"], ev["tag"], ev["msg"]])
    st.download_button("⬇ Event log (CSV)", buf.getvalue(), "truckload_events.csv", "text/csv",
                       use_container_width=True)
    st.caption("CPU-only · deterministic seeds · no API keys · physics-informed surrogate of the PyBullet / ROS 2 stack")

# advance one tick before rendering so the page is always live
if st.session_state.running:
    step_all()

ss = st.session_state
tl, gr = ss.worlds["tl"], ss.worlds["gr"]
tl["policy"] = ss.policy_run
thr = ss.thr_run

for sev, msg in ss.toasts[:2]:
    st.toast(msg, icon="🚨" if sev == "danger" else "⚠️")
ss.toasts = ss.toasts[2:]

# ============================================================================
# HEADER
# ============================================================================
safety_stat = "E-STOP" if ss.estop else ("CAUTION" if tl["shake"] > 0.2 else "NOMINAL")
safety_col = RED if ss.estop else (YELLOW if safety_stat == "CAUTION" else GREEN)
st.markdown(f"""<div class="tl-in" style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:10px">
<div>
 <div style="font-size:1.9rem;font-weight:900;letter-spacing:.16em;line-height:1">TRUCK<span style="color:{AMBER}">LOAD</span></div>
 <div style="font-size:.72rem;color:{MUT};letter-spacing:.22em;margin-top:4px">COLLAPSE-RISK REASONING · MIXED-CASE TRAILER UNLOADING</div>
</div>
<div style="display:flex;gap:8px;flex-wrap:wrap">
 <span class="tl-pill" style="color:{TEAL};border-color:{TEAL}66">MODE · SIMULATION</span>
 <span class="tl-pill">SEED {ss.world_seed}</span>
 <span class="tl-pill">T+{fmt_clock(tl["sim_t"])}</span>
 <span class="tl-pill">EP {ss.episode}</span>
 <span class="tl-pill" style="color:{safety_col};border-color:{safety_col}"><span class="tl-dot" style="background:{safety_col}"></span>{safety_stat}</span>
</div></div><div class="tl-hazard"></div>""", unsafe_allow_html=True)

# ============================================================================
# LIVE SIMULATION — original concept band + action row + pipeline + KPIs
# ============================================================================
st.markdown('<div class="tl-sec">LIVE SIMULATION · COLLAPSE-RISK UNLOADING</div>', unsafe_allow_html=True)
if st.session_state.get("concept_art", True):
    ci, ct = st.columns([1.8, 1.0], gap="small")
    with ci:
        src = concept_art_source()
        if src:
            st.image(src, use_container_width=True,
                     caption="Original visual concept — cutaway trailer, box wall coloured by collapse risk, "
                             "mobile arm lifting the lowest-risk (green) carton; locked keystones held.")
        else:
            st.markdown(concept_poster_svg(), unsafe_allow_html=True)
    with ct:
        st.markdown(f"""<div class="tl-card" style="height:100%">
<div class="tl-lab">🎨 Original visual concept · section 35</div>
<div style="font-size:.82rem;line-height:1.6;color:{TEXT};margin-top:6px">
Cutaway trailer · mixed-case wall tinted by <b>removal collapse risk</b> · red keystones with padlocks are
<b>held</b>, never picked first · the amber mobile manipulator lifts the <b style="color:{GREEN}">lowest-risk green carton</b>
out under a targeting reticle · kraft cartons exit on the conveyor · crushed cartons go to the red quarantine bin.
</div>
<div style="margin-top:8px">
<span class="tl-chip" style="color:{GREEN};border-color:{GREEN}66">■ 0.00–0.35 extract</span>
<span class="tl-chip" style="color:{YELLOW};border-color:{YELLOW}66">■ 0.35–0.65 slow extract</span>
<span class="tl-chip" style="color:{RED};border-color:{RED}66">■ 0.65–1.00 hold 🔒</span>
</div>
<div class="tl-sub" style="margin-top:8px">The panels below run the <b>live simulation</b> of this exact scene.
Artwork binding: drop the generated image as <b>concept.png</b> beside app.py (or set CONCEPT_ART_URL);
otherwise this vector twin renders — fully offline.</div>
</div>""", unsafe_allow_html=True)

a1, a2, a3, a4, a5 = st.columns([1.2, 1, 1.5, 1.2, 1.3])
a1.button("⏸ PAUSE" if ss.running else "▶ RUN", on_click=cb_runpause, type="primary", use_container_width=True)
a2.button("⏭ Step", on_click=cb_step, use_container_width=True, disabled=ss.running)
a3.button(f"⚡ Jolt {ss.jolt_mag:.2f} g", on_click=cb_jolt, use_container_width=True)
with a4:
    with st.container(key="estop_top"):
        st.button("⛔ E-STOP", on_click=cb_estop, use_container_width=True)
with a5:
    if ss.estop:
        with st.container(key="resume_top"):
            st.button("▶ RESUME", on_click=cb_resume, use_container_width=True)
    elif tl["done"] and gr["done"]:
        st.button("🚚 Next trailer", on_click=cb_next, type="primary", use_container_width=True)

stage_map = {"idle": 3, "reach": 5, "grasp": 5, "lift": 5, "place": 5, "return": 5}
active = stage_map.get(tl["phase"], 0)
p2a = 33 + 12 + 4 + ss.replan_ms + 2
stages = [("RGB-D", "30 Hz", TEAL), ("BOX FIT", "15 Hz", TEAL), ("STACK GRAPH", "15 Hz", VIOLET),
          ("STABILITY GNN", "15 Hz", VIOLET), ("PLANNER", f"{ss.replan_ms:.0f} ms", AMBER), ("CONTROL", "500 Hz", ORANGE)]
chips = []
for i, (n, hz, c) in enumerate(stages):
    chips.append(f'<span class="tl-pill" style="{"color:"+c+";border-color:"+c+";box-shadow:0 0 12px "+c+"44" if i==active else "color:"+MUT}">{n} <b style="color:{c}">{hz}</b></span>')
st.markdown('<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:4px 0 12px">'
            + f'<span style="color:{MUT};font-size:.7rem">→</span>'.join(chips)
            + f'<span class="tl-pill" style="margin-left:auto;color:{TEAL};border-color:{TEAL}66">P2A latency ≈ {p2a:.0f} ms</span></div>',
            unsafe_allow_html=True)

bph_t = tl["picks"] * 3600 / max(tl["sim_t"], 1)
bph_g = gr["picks"] * 3600 / max(gr["sim_t"], 1)
coll_t = 100 * tl["collapses"] / max(tl["picks"], 1)
coll_g = 100 * gr["collapses"] / max(gr["picks"], 1)
dmg_t = 100 * tl["damage_new"] / max(tl["picks"], 1)
pose = 100 * tl["pose_sum"] / max(tl["pose_n"], 1)
stacked = sum(1 for b in tl["boxes"] if b["status"] == "stacked")
total = len(tl["boxes"])
dbph = (bph_t - bph_g) / max(bph_g, 1) * 100
cards = [
    kpi_card("Boxes / hour", f"{bph_t:.0f}", "vs greedy", spark(ss.hist["bph_t"], AMBER),
             f"{dbph:+.0f}%", dbph > -15),
    kpi_card("Collapse events / 100 picks", f"{coll_t:.1f}", f"greedy {coll_g:.1f}",
             spark(ss.hist["coll_t"], RED), f"{coll_t-coll_g:+.1f}", coll_t <= coll_g),
    kpi_card("Damage rate", f"{dmg_t:.1f}%", f"{tl['damage_new']} new · {tl['quar']} quarantined",
             spark(ss.hist["dmg_t"], YELLOW), "", True),
    kpi_card("Perception accuracy", f"{pose:.1f}%", "pose fit · est. graph", spark(ss.hist["pose"], TEAL), "", True),
    kpi_card("Wall cleared", f"{total-stacked}/{total}", f"episode {ss.episode}",
             f'<div class="tl-bar" style="margin-top:10px"><i style="width:{(total-stacked)/max(total,1)*100:.0f}%;background:linear-gradient(90deg,{GREEN},{TEAL})"></i></div>', "", True),
]
st.markdown(f'<div class="tl-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

# ============================================================================
# LIVE VIEWERS + RIGHT RAIL
# ============================================================================
col_main, col_rail = st.columns([1.95, 1.0])
with col_main:
    st.markdown(render_scene(tl, "tl", ss.tick, thr, ss.labels_on, ss.dmg_on, True,
                             ss.episode, ss.estop), unsafe_allow_html=True)
    st.markdown(f'<div class="tl-note" style="margin-top:6px">Cutaway trailer · boxes coloured by <b style="color:{TEXT}">removal risk</b> · '
                f'🔒 = held above threshold · hatched = detected damage → quarantine · blue ring = planner target · '
                f'arm extracts to conveyor. Inject a jolt or raise the threshold to steer the reasoning.</div>',
                unsafe_allow_html=True)
with col_rail:
    st.markdown(pick_card(tl, thr), unsafe_allow_html=True)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    st.markdown(safety_card(tl), unsafe_allow_html=True)

st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
c_twin, c_hist, c_trend = st.columns([1.25, 1, 1])
with c_twin:
    st.markdown(f'<div class="tl-lab" style="margin-bottom:6px">📏 Shadow baseline · top-down greedy · same seed & physics</div>', unsafe_allow_html=True)
    st.markdown(render_scene(gr, "gr", ss.tick, 1.0, False, ss.dmg_on, False,
                             ss.episode, ss.estop), unsafe_allow_html=True)
with c_hist:
    st.markdown(f'<div class="tl-card"><div class="tl-lab">Risk landscape</div>{render_histogram(tl, thr)}</div>', unsafe_allow_html=True)
with c_trend:
    st.markdown(f'<div class="tl-card"><div class="tl-lab">Throughput race</div>{render_trend(ss.hist)}</div>', unsafe_allow_html=True)

st.markdown(f'<div class="tl-card" style="margin-top:12px"><div class="tl-lab" style="margin-bottom:6px">📡 Event stream · perception → plan → safety</div>{feed_html()}</div>',
            unsafe_allow_html=True)

fleet = ss.fleet
st.markdown(f'<div class="tl-note" style="margin-top:8px">Fleet session: <b style="color:{TEXT}">{fleet["episodes"]}</b> trailers completed · '
            f'{fleet["picks"]} picks · collapses <b style="color:{AMBER}">{fleet["coll_t"]}</b> (TruckLoad) vs '
            f'<b style="color:{BLUE}">{fleet["coll_g"]}</b> (greedy)</div>', unsafe_allow_html=True)

# ============================================================================
# BENCHMARK LAB
# ============================================================================
st.markdown('<div class="tl-sec">BENCHMARK LAB · MULTI-SEED EVALUATION</div>', unsafe_allow_html=True)
st.markdown(f'<div class="tl-note">Frozen holdout seeds {BENCH_SEEDS} · both policies · mean ± 95% CI (t, df=4) · '
            f'failure taxonomy · damage-detection precision/recall. Uses current wall config '
            f'({ss.nx_wall} cols × {ss.nz_wall} layers, threshold {thr:.2f}).</div>', unsafe_allow_html=True)
st.button("▶ Run 5-seed benchmark (TruckLoad vs top-down greedy)", on_click=cb_bench, type="primary")
if ss.bench_request:
    ss.bench_request = False
    with st.spinner("Rolling out 10 headless episodes across frozen seeds…"):
        ss.bench = run_benchmark(ss.nx_wall, ss.nz_wall, thr)
if ss.bench:
    res = ss.bench
    agg = res["agg"]
    mt, _ = agg["truckload"]["coll"]; mg, _ = agg["greedy"]["coll"]
    bt, _ = agg["truckload"]["bph"]; bg, _ = agg["greedy"]["bph"]
    red = (mg - mt) / max(mg, 1e-6) * 100
    ratio = bt / max(bg, 1e-6) * 100
    good = red > 0 and ratio >= 80
    bcol = GREEN if good else YELLOW
    st.markdown(f'<div class="tl-banner" style="border-color:{bcol};background:{bcol}12;color:{TEXT}">'
                f'<span style="font-size:1.3rem">{"✅" if good else "⚠️"}</span>'
                f'Collapse events <b style="color:{bcol}">−{red:.0f}%</b> at <b style="color:{TEXT}">{ratio:.0f}%</b> of greedy throughput '
                f'({bt:.0f} vs {bg:.0f} boxes/hr) — collapse-risk reasoning, not pick ordering.</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="tl-card">{render_bench_chart(agg)}</div>', unsafe_allow_html=True)
    summary, tax, per_seed = bench_tables(res)
    cb1, cb2 = st.columns([1.3, 1])
    with cb1:
        st.markdown(f'<div class="tl-card" style="margin-top:10px">{summary}</div>', unsafe_allow_html=True)
    with cb2:
        st.markdown(f'<div class="tl-card" style="margin-top:10px">{tax}'
                    f'<div style="margin-top:8px"><span class="tl-chip" style="color:{TEAL}">damage-det precision {res["prec"]:.2f}</span>'
                    f'<span class="tl-chip" style="color:{TEAL}">recall {res["rec"]:.2f}</span></div></div>',
                    unsafe_allow_html=True)
    with st.expander("Per-seed results (all 10 episodes)"):
        st.markdown(per_seed, unsafe_allow_html=True)
    buf = io.StringIO(); cw = csv.writer(buf)
    cw.writerow(["policy", "seed", "picks", "bph", "collapse_per100", "damage_pct", "pose_acc_pct", "fallen"])
    for pol in ("truckload", "greedy"):
        for r in res["runs"][pol]:
            cw.writerow([pol, r["seed"], r["picks"], round(r["bph"], 1), round(r["coll"], 2),
                         round(r["dmg"], 2), round(r["pose"], 2), r["fallen"]])
    st.download_button("⬇ Benchmark results (CSV)", buf.getvalue(), "truckload_benchmark.csv", "text/csv")

# ============================================================================
# SYSTEM / SAFETY / DOSSIER
# ============================================================================
st.markdown('<div class="tl-sec">SYSTEM ARCHITECTURE & SAFETY CASE</div>', unsafe_allow_html=True)
st.markdown(ARCH_SVG, unsafe_allow_html=True)

with st.expander("🗂 Project dossier — problem, users, data strategy, roadmap"):
    st.markdown(f"""
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;font-size:.8rem;line-height:1.55;color:{TEXT}">
<div><b style="color:{AMBER}">Problem.</b> Trailer unloading is one of the most physically demanding warehouse jobs.
Depalletizing solutions assume neat layers; irregular floor-loaded walls avalanche because collapse-risk is never modelled.<br><br>
<b style="color:{AMBER}">Solution.</b> Instance segmentation + 3D box fitting build a contact-graph stack model; a physics-informed
GNN stability predictor scores every removal; a lookahead planner sequences picks to maximise throughput subject to risk &lt; threshold,
with dynamic re-estimation after every pick.<br><br>
<b style="color:{AMBER}">Users.</b> Parcel carriers, retailers, 3PL operators. Business model: robot-cell sales + per-trailer software fees.</div>
<div><b style="color:{TEAL}">Data strategy.</b> Synthetic PyBullet stacks with randomised sizes/masses and collapse labels +
public mixed-case depalletizing sets → gold set of 200–500 hand-verified cases → opt-in customer data under DPAs.
Frozen held-out test set; every dataset DVC-versioned, every preprocessing stage a pure, schema-validated, content-hashed function.<br><br>
<b style="color:{TEAL}">Stack.</b> Python 3.11 · PyTorch · PyTorch Geometric · SAM / Mask R-CNN · PyBullet / MuJoCo · Gymnasium ·
ROS 2 (Humble/Jazzy) · Open3D · OpenCV · FastAPI + React · Docker · GitHub Actions · MLflow · PostgreSQL · MCAP/rosbag2 · S3 · DVC.</div>
<div><b style="color:{VIOLET}">Safety & ethics.</b> Independent watchdog (force/speed/torque limits, e-stop, safe-state fallback),
HARA/FMEA before hardware trials, staged sim → restricted hardware → supervised pilots, ISO 10218 / ISO/TS 15066 mapping.
Human override always available; camera data minimised, faces blurred, on-device processing, consent + retention rules;
SROS2/DDS security, signed OTA with canary robots and automatic rollback.<br><br>
<b style="color:{VIOLET}">Roadmap.</b> Q1 learned collapse-risk model · Q2 dynamic re-estimation · Q3 multi-robot coordination ·
Q4 marketplace/plugins, SOC 2, design-partner pilots.</div>
</div>""", unsafe_allow_html=True)

with st.expander("🔌 API surface — ROS 2 + REST"):
    st.code("""# ROS 2
action  /truckload/execute        goal → feedback(progress) → result(success, metrics)
topic   /truckload/state          stack graph, arm phase, episode clock
topic   /truckload/prediction     per-box removal risk, held set, next pick
topic   /truckload/safety_status  watchdog state, limits, e-stop reason
service /truckload/configure      mode: sim | hardware-in-loop | real

# REST (fleet / dashboard layer)
GET  /v1/truckload/episodes       episode logs (MCAP-backed)
GET  /v1/truckload/metrics        boxes/hr, collapse rate, damage rate, perception accuracy
POST /v1/truckload/runs           dispatch evaluation / training runs

# Auth: SROS2 (DDS) on-robot · OAuth2 cloud · versioned, schema-checked messages""", language="text")

st.markdown(f"""<div style="margin-top:26px;padding:14px 0;border-top:1px solid {LINE};display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:.7rem;color:{MUT}">
<span><b style="color:{AMBER}">TRUCKLOAD</b> v0.1 · stability-reasoning unloading · deterministic physics-informed surrogate — scores from the estimated graph, collapses resolved on ground-truth geometry</span>
<span>CPU-only · no API keys · single-file Streamlit · seed-reproducible</span></div>""", unsafe_allow_html=True)

# ============================================================================
# LIVE LOOP — one implicit rerun loop, no threads/timers
# ============================================================================
if ss.running:
    time.sleep(0.085)
    st.rerun()