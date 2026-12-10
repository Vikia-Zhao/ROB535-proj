"""Poster figure options for the CARLA results column (matches the MuJoCo column style).

    cd ROB535-proj-main && uv run --with matplotlib python poster_carla/tools/make_figures.py

Writes PNG (300 dpi) + PDF (vector) to poster_carla/figures/ and LaTeX snippets to
poster_carla/latex/.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from carla_safety.conformal import Calibration  # noqa: E402
from carla_safety.config import Config  # noqa: E402
from carla_safety.dataset import load_recording  # noqa: E402
from carla_safety.evaluate import make_predictor  # noqa: E402
from carla_safety.scenario import TrafficWorld, make_observation, sample_episode  # noqa: E402

OUT = ROOT / "poster_carla" / "figures"
TEX = ROOT / "poster_carla" / "latex"
OUT.mkdir(parents=True, exist_ok=True)
TEX.mkdir(parents=True, exist_ok=True)

# ---- poster palette (sampled from the poster) --------------------------------------------
NAVY, INK, MUTED = "#00274c", "#16242e", "#52606b"
EGO, PRED, OCC, LEAD = "#087fa6", "#8653a2", "#d7cee2", "#ce942f"
CRASH = "#b0582a"  # validated vs EGO: CVD dE 17.7, contrast >= 3:1
NEUTRAL = "#9aa5ae"
ROAD, ROAD_EDGE, SIDEWALK, CENTER = "#eef2f5", "#d7dbe0", "#f7f8f9", "#d4ba6a"
GRID = "#e2e6ea"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.titlecolor": NAVY, "savefig.dpi": 300,
})
SERIF = {"family": "DejaVu Serif", "weight": "bold", "color": NAVY}

CFG = Config()
CL = ROOT / "data" / "closed_loop"
CONTROLLERS = [
    ("nominal", "No safety filter"),
    ("gk_cv", "Gatekeeper + constant velocity"),
    ("gk_semantic", "Gatekeeper + hand-written rules"),
    ("gk_vlm_json_annot", "VLM + conformal + Gatekeeper"),
    ("gk_oracle", "Gatekeeper + true behaviors (bound)"),
]
HILITE = "gk_vlm_json_annot"
ABLATION = [  # what each safety layer buys: remove conformal, then the Gatekeeper too
    ("gk_vlm_json_annot", "VLM + conformal + Gatekeeper (full)"),
    ("gk_nocp_vlm_json_annot", "VLM + Gatekeeper, no conformal"),
    ("only_vlm_json_annot", "VLM only (no conformal, no Gatekeeper)"),
    ("nominal", "No VLM, no safety filter"),
]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def results(key):
    return [json.loads(line) for line in (CL / key / "results.jsonl").read_text().splitlines() if line.strip()]


def traj(key, seed):
    rows = np.genfromtxt(CL / key / f"seed_{seed:05d}" / "trajectory.csv", delimiter=",", names=True,
                         dtype=None, encoding=None)
    return rows


def summary():
    out = {}
    for key in [k for k, _ in CONTROLLERS] + [k for k, _ in ABLATION if (CL / k / "results.jsonl").exists()]:
        res = results(key)
        ttg = [r["time_to_goal"] for r in res if r["goal_reached"]]
        out[key] = dict(n=len(res), coll=sum(r["collision"] for r in res),
                        goals=sum(r["goal_reached"] for r in res),
                        ttg=float(np.mean(ttg)) if ttg else None, ttgs=ttg,
                        lost=sum(r["certificate_lost"] for r in res),
                        clr=float(min(r["min_clearance_m"] for r in res)))
    ev = {}
    for f in ("outputs/eval/summary_full.json", "outputs/eval_vlm/summary_full.json"):
        p = ROOT / f
        if p.exists():
            ev.update(json.loads(p.read_text()))
    return out, ev


S, EV = summary()
EVKEY = {"gk_cv": "cv", "gk_semantic": "semantic", "gk_vlm_json_annot": "vlm:json_annot", "gk_oracle": "oracle"}


# =========================================================================================
# 1. Results table (poster style, like the MuJoCo table) + LaTeX snippets
# =========================================================================================
def table_png(rows, cols, name, widths, note=None):
    fig_w = sum(widths)
    fig, ax = plt.subplots(figsize=(fig_w, 0.42 * (len(rows) + 1) + (0.5 if note else 0)))
    ax.axis("off")
    ax.set_xlim(0, fig_w)
    ax.set_ylim(len(rows) + 1, 0)
    ax.add_patch(Rectangle((0, 0), fig_w, 1, color="#eef2f5", lw=0))
    x = 0.1
    for c, w in zip(cols, widths):
        ha = "left" if c == cols[0] else "center"
        ax.text(x if ha == "left" else x - 0.1 + w / 2, 0.55, c, weight="bold", color=NAVY, va="center", ha=ha, fontsize=12)
        x += w
    for i, r in enumerate(rows, start=1):
        hl = r[0].startswith(("VLM + conformal", "VLM (Code-as-World)"))
        if hl:
            ax.add_patch(Rectangle((0, i), fig_w, 1, color="#fff4d6", lw=0))
        ax.plot([0, fig_w], [i + 1, i + 1], color=GRID, lw=1)
        x = 0.1
        for j, (c, w) in enumerate(zip(r, widths)):
            ha = "left" if j == 0 else "center"
            ax.text(x if ha == "left" else x - 0.1 + w / 2, i + 0.55, c, va="center", ha=ha, fontsize=12,
                    weight="bold" if j > 0 else "normal", color=NAVY if j > 0 else INK)
            x += w
    if note:
        ax.text(0.1, len(rows) + 1.45, note, color=MUTED, fontsize=10, va="center", family="DejaVu Serif")
        ax.set_ylim(len(rows) + 1.8, 0)
    save(fig, name)


def tables():
    n = S["nominal"]["n"]
    short = [("gk_vlm_json_annot", "VLM + conformal + Gatekeeper"), ("nominal", "Nominal (no safety filter)")]
    rows = [[lab, f"{S[k]['goals']}/{n}", f"{S[k]['coll']}"] for k, lab in short]
    table_png(rows, ["Controller", "Goals", "Collisions"], "table_A_two_rows_like_mujoco", [5.2, 1.6, 1.6],
              note="30 held-out seeds; physics ego; replayed exogenous traffic; cached VLM answers.")
    rows = []
    for k, lab in [("gk_vlm_json_annot", "VLM + conformal + Gatekeeper"), ("gk_cv", "Constant velocity + Gatekeeper"),
                   ("gk_semantic", "Hand-written rules + Gatekeeper"), ("gk_oracle", "True behaviors + Gatekeeper"),
                   ("nominal", "Nominal (no safety filter)")]:
        s = S[k]
        rows.append([lab, f"{s['goals']}/{n}", f"{s['coll']}", "–" if s["ttg"] is None else f"{s['ttg']:.1f} s"])
    table_png(rows, ["Controller", "Goals", "Collisions", "Time to goal"], "table_B_all_controllers",
              [4.8, 1.3, 1.5, 1.7])
    rows = []
    for k, lab in [("gk_vlm_json_annot", "VLM (Code-as-World)"), ("gk_cv", "Constant velocity"),
                   ("gk_semantic", "Hand-written rules"), ("gk_oracle", "True behaviors")]:
        e = EV.get(EVKEY[k], {})
        acc = (e.get("behavior") or {}).get("accuracy", {}).get("all")
        rows.append([lab, f"{e.get('test_coverage', float('nan')):.2f}", f"{e['displacement']['pedestrian']['ADE']:.2f} m",
                     "–" if acc is None else f"{100 * acc:.0f}%", f"{S[k]['ttg']:.1f} s"])
    table_png(rows, ["Predictor", "Coverage", "Ped. error", "Behavior acc.", "Time to goal"],
              "table_C_prediction_quality", [3.6, 1.5, 1.6, 1.9, 1.8], note="Coverage target 0.9 (alpha = 0.1).")

    # LaTeX snippets in the MuJoCo table style
    vl, nm = S["gk_vlm_json_annot"], S["nominal"]
    (TEX / "table_two_rows.tex").write_text(rf"""% CARLA results table, same layout as the MuJoCo table
\begin{{tabular}}{{lcc}}
\rowcolor{{gray!12}} \textbf{{Controller}} & \textbf{{Goals}} & \textbf{{Collisions}} \\
VLM + conformal + Gatekeeper & \textbf{{{vl['goals']}/{n}}} & \textbf{{{vl['coll']}}} \\
Nominal (no safety filter) & \textbf{{{nm['goals']}/{n}}} & \textbf{{{nm['coll']}}} \\
\end{{tabular}}
""")
    lines = []
    for k, lab in [("gk_vlm_json_annot", "VLM + conformal + Gatekeeper"), ("gk_cv", "Constant velocity + Gatekeeper"),
                   ("gk_semantic", "Hand-written rules + Gatekeeper"), ("gk_oracle", "True behaviors + Gatekeeper"),
                   ("nominal", "Nominal (no safety filter)")]:
        s = S[k]
        ttg = "--" if s["ttg"] is None else f"{s['ttg']:.1f}\\,s"
        lines.append(f"{lab} & \\textbf{{{s['goals']}/{n}}} & \\textbf{{{s['coll']}}} & {ttg} \\\\")
    (TEX / "table_all_controllers.tex").write_text(
        "% CARLA closed loop, 30 held-out seeds\n\\begin{tabular}{lccc}\n"
        "\\rowcolor{gray!12} \\textbf{Controller} & \\textbf{Goals} & \\textbf{Collisions} & \\textbf{Time to goal} \\\\\n"
        + "\n".join(lines) + "\n\\end{tabular}\n")
    (TEX / "caption_options.tex").write_text(r"""% Caption / footnote options for the CARLA column (pick one)
% (a) short, mirrors the MuJoCo footnote
30 held-out seeds: lead car, oncoming car, crosswalk pedestrian, 1--3 random pedestrians.\\
Failures: none; VLM waits longer than true-behavior bound (30.1 vs 25.4\,s).\\
Physics ego; replayed traffic; cached VLM answers (staged GPU use).
% (b) one-liner
CARLA Town15, 30 held-out seeds, physics ego: 0 collisions with the Gatekeeper vs 28/30 without.
% (c) coverage note
Conformal coverage 0.93 on test episodes (target 0.90) for the VLM predictor.
""")


# =========================================================================================
# 2. Bar charts (small multiples; color = emphasis only, labels carry identity)
# =========================================================================================
def bars():
    keys = [k for k, _ in CONTROLLERS][::-1]
    labels = dict(CONTROLLERS)
    n = S["nominal"]["n"]
    metrics = [("coll", f"Collisions (of {n})", n), ("goals", f"Goals reached (of {n})", n),
               ("ttg", "Mean time to goal (s)", 40)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (m, title, xmax) in zip(axes, metrics):
        for i, k in enumerate(keys):
            v = S[k][m]
            color = EGO if k == HILITE else (CRASH if (k == "nominal" and m == "coll") else NEUTRAL)
            if v is not None:
                ax.barh(i, v, height=0.55, color=color, lw=0)
                ax.text(v + xmax * 0.02, i, f"{v:.1f}" if m == "ttg" else f"{v}", va="center", fontsize=10,
                        color=INK, weight="bold" if k == HILITE else "normal")
            else:
                ax.text(xmax * 0.02, i, "–", va="center", color=MUTED)
        ax.set_xlim(0, xmax * 1.18)
        ax.set_title(title, loc="left", fontsize=12, **{k: v for k, v in SERIF.items() if k != "color"}, color=NAVY)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(keys)), [labels[k] for k in keys])
    save(fig, "bars_D_collisions_goals_time")

    # compact version: only collisions + goals, VLM vs nominal
    fig, ax = plt.subplots(figsize=(6.2, 1.9))
    rows = [("nominal", "Nominal (no safety filter)"), (HILITE, "VLM + conformal + Gatekeeper")]
    for i, (k, lab) in enumerate(rows):
        ax.barh(i + 0.16, S[k]["coll"], height=0.3, color=CRASH, lw=0)
        ax.barh(i - 0.16, S[k]["goals"], height=0.3, color=EGO, lw=0)
        ax.text(S[k]["coll"] + 0.5, i + 0.16, f"{S[k]['coll']} collisions", va="center", fontsize=10)
        ax.text(S[k]["goals"] + 0.5, i - 0.16, f"{S[k]['goals']} goals", va="center", fontsize=10)
    ax.set_yticks([0, 1], [r[1] for r in rows])
    ax.set_xlim(0, 40)
    ax.set_xlabel(f"episodes (of {n})")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    save(fig, "bars_E_compact_vlm_vs_nominal")


def strip():
    keys = [k for k, _ in CONTROLLERS if k != "nominal"][::-1]
    labels = dict(CONTROLLERS)
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    rng = np.random.default_rng(0)
    for i, k in enumerate(keys):
        t = np.array(S[k]["ttgs"])
        c = EGO if k == HILITE else NEUTRAL
        ax.scatter(t, i + rng.uniform(-0.15, 0.15, len(t)), s=26, color=c, edgecolor="white", linewidth=1, zorder=3)
        ax.plot([t.mean()] * 2, [i - 0.3, i + 0.3], color=NAVY, lw=2, zorder=4)
        ax.text(41.3, i, f"{t.mean():.1f} s", va="center", fontsize=10, weight="bold" if k == HILITE else "normal")
    ax.set_yticks(range(len(keys)), [labels[k] for k in keys])
    ax.set_xlim(10, 44)
    ax.set_xlabel("time to reach the goal (s); bar = mean, 40 s = timeout")
    ax.axvline(40, color=GRID, lw=1)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    save(fig, "strip_F_time_to_goal_per_episode")


def coverage():
    keys = ["gk_vlm_json_annot", "gk_semantic", "gk_oracle", "gk_cv"][::-1]
    labels = {"gk_vlm_json_annot": "VLM (Code-as-World)", "gk_semantic": "Hand-written rules",
              "gk_oracle": "True behaviors", "gk_cv": "Constant velocity"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.4), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (m, title, xmax) in zip(axes, [("cov", "Test coverage", 1.0), ("ade", "Pedestrian error, ADE (m)", 1.2)]):
        for i, k in enumerate(keys):
            e = EV[EVKEY[k]]
            v = e["test_coverage"] if m == "cov" else e["displacement"]["pedestrian"]["ADE"]
            ax.barh(i, v, height=0.55, color=EGO if k == HILITE else NEUTRAL, lw=0)
            ax.text(v + xmax * 0.02, i, f"{v:.2f}", va="center", fontsize=10, weight="bold" if k == HILITE else "normal",
                    zorder=5, bbox=dict(fc="white", ec="none", pad=1.5))
        if m == "cov":
            ax.axvline(0.9, color=NAVY, lw=1.5, ls=(0, (4, 3)), zorder=1)
            ax.text(0.92, -0.62, "target 0.90", ha="left", fontsize=9, color=NAVY)
        ax.set_xlim(0, xmax * 1.15)
        ax.set_title(title, loc="left", fontsize=12, family="DejaVu Serif", weight="bold", color=NAVY)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(keys)), [labels[k] for k in keys])
    save(fig, "bars_G_coverage_and_prediction_error")


def calibration_scores():
    md = Calibration.__init__  # noqa: F841 (keep import used)
    with np.load(ROOT / "data" / "calibration" / "vlm_json_annot.npz", allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        q = float(z["q"])
    scores = np.sort([s for s in meta["scores"] if s is not None])
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    ranks = np.arange(1, len(scores) + 1)
    ax.vlines(ranks, 0, scores, color=NEUTRAL, lw=3)
    ax.scatter(ranks, scores, s=40, color=PRED, edgecolor="white", linewidth=1.5, zorder=3)
    ax.axhline(q, color=EGO, lw=2)
    ax.text(0.6, q * 1.04, f"threshold q = {q:.2f}", color=INK, fontsize=10, va="bottom")
    ax.set_xlabel("calibration episode (sorted by score)")
    ax.set_ylabel("episode score R")
    ax.set_ylim(0, max(scores.max(), q) * 1.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Conformal calibration of the VLM predictor", loc="left", fontsize=12,
                 family="DejaVu Serif", weight="bold", color=NAVY)
    save(fig, "chart_H_calibration_scores")


# =========================================================================================
# 3. Speed profiles: nominal crash vs Gatekeeper + VLM
# =========================================================================================
def speed(seed, title):
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    nom, gk = traj("nominal", seed), traj(HILITE, seed)
    ax.plot(gk["t"], gk["speed"], color=EGO, lw=2, solid_capstyle="round")
    ax.plot(nom["t"], nom["speed"], color=CRASH, lw=2, solid_capstyle="round")
    ax.scatter([nom["t"][-1]], [nom["speed"][-1]], marker="X", s=120, color=CRASH, edgecolor="white", linewidth=1.5, zorder=4)
    ax.text(nom["t"][-1] + 0.6, nom["speed"][-1], "No safety filter:\ncollision", fontsize=10, va="center")
    ax.text(gk["t"][-1] + 0.4, gk["speed"][-1], "VLM + Gatekeeper:\ngoal", fontsize=10, va="center")
    hold = gk["speed"] < 0.05
    ax.fill_between(gk["t"], 0, 10, where=hold, color=OCC, alpha=0.6, lw=0)
    i = np.argmax(hold)
    ax.text(gk["t"][i] + 0.3, 9.3, "stopped, waiting", fontsize=9, color=MUTED)
    ax.set_xlim(0, max(gk["t"][-1], nom["t"][-1]) + 7)
    ax.set_ylim(0, 10)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("ego speed (m/s)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12, family="DejaVu Serif", weight="bold", color=NAVY)
    save(fig, f"speed_I_seed{seed}")


# =========================================================================================
# 4. Top-down scenario diagrams in the MuJoCo panel style, with real VLM forecasts + CP tubes
# =========================================================================================
_pred_cache = {}


def vlm_tube(seed, t, ego_xy, ego_v):
    if "p" not in _pred_cache:
        rec = [load_recording(ROOT / "data" / "recordings" / f"seed_{s:05d}", CFG) for s in (seed,)]
        pred, switch = make_predictor("vlm:json_annot", CFG, rec, str(ROOT / "data" / "vlm"))
        cal = Calibration.load(ROOT / "data" / "calibration" / "vlm_json_annot.npz", CFG, pred)
        _pred_cache.update(p=pred, s=switch, c=cal)
    pred, switch, cal = _pred_cache["p"], _pred_cache["s"], _pred_cache["c"]
    ep = sample_episode(seed, CFG)
    world = TrafficWorld(ep, CFG)
    switch.activate(seed)
    pred.reset()
    obs = make_observation(t, ep.agent_specs(), world.positions, seed, CFG, ego_xy, ego_v)
    forecast = pred.predict(obs)
    tube = cal.tube(forecast, ep.agent_specs(), CFG)
    events = switch.current(obs)
    return ep, world, forecast, tube, events


def car(ax, x, y, heading, color, filled=True, half=(2.4, 1.0), z=5):
    c, s = np.cos(heading), np.sin(heading)
    hx, hy = half
    pts = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    rot = pts @ np.array([[c, s], [-s, c]]) + [x, y]
    ax.add_patch(Polygon(rot, closed=True, fc=color if filled else "white", ec=color, lw=1.6, zorder=z))
    w = np.array([[hx * 0.35, -hy * 0.6], [hx * 0.6, -hy * 0.6], [hx * 0.6, hy * 0.6], [hx * 0.35, hy * 0.6]])
    ax.add_patch(Polygon(w @ np.array([[c, s], [-s, c]]) + [x, y], closed=True,
                         fc="white" if filled else "white", ec=color if not filled else "white", lw=1, zorder=z + 1))


def person(ax, x, y, color=PRED, filled=True, z=6):
    ax.add_patch(plt.Circle((x, y), 0.45, fc=color if filled else "white", ec=color, lw=1.6, zorder=z))


def road(ax, x0, x1):
    e = CFG.road_edge
    ax.add_patch(Rectangle((x0, -e - 2.2), x1 - x0, 2.2, fc=SIDEWALK, ec=ROAD_EDGE, lw=1))
    ax.add_patch(Rectangle((x0, e), x1 - x0, 2.2, fc=SIDEWALK, ec=ROAD_EDGE, lw=1))
    ax.add_patch(Rectangle((x0, -e), x1 - x0, 2 * e, fc=ROAD, ec=ROAD_EDGE, lw=1))
    ax.plot([x0, x1], [0, 0], color=CENTER, lw=1.4, ls=(0, (6, 4)))
    cx, hw = CFG.crosswalk_x, CFG.crosswalk_half_width
    for yy in np.arange(-e + 0.25, e, 0.9):
        ax.add_patch(Rectangle((cx - hw, yy), 2 * hw, 0.45, fc="white", ec="none", zorder=1))
    ax.set_xlim(x0, x1)
    ax.set_ylim(-e - 2.4, e + 2.4)
    ax.set_aspect("equal")
    ax.axis("off")


def topdown(seed, t0, x0, x1, name, title, sub, show_nominal=False, all_agents=True, win=2.0):
    gk = traj(HILITE, seed)
    k0 = int(np.argmin(np.abs(gk["t"] - t0)))
    t1 = min(t0 + win, gk["t"][-1])
    k1 = int(np.argmin(np.abs(gk["t"] - t1)))
    ep, world, forecast, tube, events = vlm_tube(seed, t0, (gk["x"][k0], gk["y"][k0]), gk["speed"][k0])
    fig, ax = plt.subplots(figsize=(10, 2.1))
    road(ax, x0, x1)
    specs = ep.agent_specs()
    K = int(round(win / CFG.forecast_dt))
    shown = []
    for spec in specs:
        j = spec.index
        p0 = world.positions(t0)[j]
        if not (x0 - 3 < p0[0] < x1 + 3):
            continue
        if not all_agents and j > 2:
            continue
        shown.append(j)
        # shaded calibrated occupancy at the end time + predicted centre path (purple dashed)
        c, h = tube.centers[K, j], tube.half_sizes[K, j]
        ax.add_patch(Rectangle(c - h, *(2 * h), fc=OCC, ec="none", alpha=0.85, zorder=2))
        m = forecast.mean[: K + 1, j]
        ax.plot(m[:, 0], m[:, 1], color=PRED, lw=1.3, ls=(0, (3, 2)), zorder=3)
        ax.scatter([m[-1, 0]], [m[-1, 1]], s=10, color=PRED, zorder=3)
        # actual motion of the agent over the same horizon (thin grey)
        tt = np.linspace(t0, t0 + win, 30)
        tr = world.positions(tt)[:, j]
        ax.plot(tr[:, 0], tr[:, 1], color=MUTED, lw=0.8, alpha=0.6, zorder=3)
        hd = world.headings(t0)[j]
        if spec.kind == "vehicle":
            car(ax, p0[0], p0[1], hd, LEAD if spec.role == "lead" else PRED)
        else:
            person(ax, p0[0], p0[1])
    # ego: recorded motion (blue), filled at t0, outlined at t1
    ax.plot(gk["x"][k0:k1 + 1], gk["y"][k0:k1 + 1], color=EGO, lw=2, zorder=4)
    car(ax, gk["x"][k1], gk["y"][k1], gk["yaw"][k1], EGO, filled=False, z=7)
    car(ax, gk["x"][k0], gk["y"][k0], gk["yaw"][k0], EGO, filled=True, z=8)
    ax.text(gk["x"][k0] - 2.4, -CFG.road_edge - 1.9, "Our car", color=EGO, fontsize=10, family="DejaVu Serif")
    if show_nominal:
        nom = traj("nominal", seed)
        ax.plot(nom["x"][k0:], nom["y"][k0:], color=CRASH, lw=1.6, ls=(0, (1, 2)), zorder=4)
        tc = float(nom["t"][-1])
        car(ax, nom["x"][-1], nom["y"][-1], nom["yaw"][-1], CRASH, filled=False, z=9)
        for spec in specs:
            pc = world.positions(tc)[spec.index]
            if spec.kind == "vehicle" and abs(pc[0] - nom["x"][-1]) < 8 and abs(pc[1] - nom["y"][-1]) < 2:
                car(ax, pc[0], pc[1], world.headings(tc)[spec.index], LEAD, filled=False, z=9)
            if spec.kind == "pedestrian" and abs(pc[0] - nom["x"][-1]) < 5 and abs(pc[1] - nom["y"][-1]) < 3:
                person(ax, pc[0], pc[1], filled=False, z=9)
        ax.scatter([nom["x"][-1] + 2.4], [nom["y"][-1]], marker="X", s=110, color=CRASH, edgecolor="white", zorder=10)
        ax.text(nom["x"][-1] - 2, CFG.road_edge + 0.7, f"no filter: collision at {tc:.1f} s", color=CRASH,
                fontsize=9, zorder=10)
    fig.text(0.0, 1.06, title, fontdict=dict(SERIF, size=14), transform=ax.transAxes)
    fig.text(1.0, 1.06, sub, color=MUTED, ha="right", fontsize=11, family="DejaVu Serif", transform=ax.transAxes)
    save(fig, name)
    return events


def vlm_io_panel(seed, t):
    """Model input (annotated chase-camera frame) + its JSON answer, like 'Example prompt / JSON response'."""
    rec = ROOT / "data" / "recordings" / f"seed_{seed:05d}"
    frames = [f for f in imageio.get_reader(rec / "clips_annot" / f"t_{t:04.1f}.mp4")]
    row = None
    for line in (ROOT / "data" / "vlm" / "json_annot" / f"seed_{seed:05d}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if abs(r["t"] - t) < 1e-6:
            row = r
    raw = row["raw"].split("</think>")[-1].strip()
    data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    keep = ("behavior", "reaction_s", "resume_after_s", "entry_delay_s", "speed_mps")
    lines = ['{"agents": [']
    for a in data["agents"]:
        tag = ("V" if a["id"] < 2 else "P") + str(a["id"])
        parts = [f'"id": {a["id"]}'] + [f'"{k}": {json.dumps(a[k])}' for k in keep if k in a and
                                        (k == "behavior" or a[k] not in (0, 0.0))]
        lines.append("  {" + ", ".join(parts) + "},  # " + tag)
    lines.append("]}")
    fig = plt.figure(figsize=(12, 3.6))
    for i, k in enumerate((0, 7, 15)):
        ax = fig.add_axes([0.0 + i * 0.205, 0.08, 0.2, 0.84])
        ax.imshow(frames[k])
        ax.axis("off")
        ax.set_title(f"t = {t - 1.5 + k * 0.1:.1f} s", fontsize=10, color=MUTED)
    ax = fig.add_axes([0.63, 0.0, 0.37, 1.0])
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.02, 0.05), 0.96, 0.85, boxstyle="round,pad=0.01", fc="#f1f3f5", ec=GRID))
    ax.text(0.05, 0.86, "\n".join(lines), family="DejaVu Sans Mono", fontsize=8.2, va="top", color=INK)
    ax.text(0.02, 0.95, "Code-as-World JSON response", fontdict=dict(SERIF, size=12))
    fig.text(0.0, 0.97, "16-frame chase-camera clip with labelled agents + measured tracks  →",
             fontdict=dict(SERIF, size=12))
    save(fig, f"vlm_J_input_output_seed{seed}_t{t:.0f}")


def scenario_schematic():
    """Generic CARLA scenario sketch (no data): what varies across seeds."""
    fig, ax = plt.subplots(figsize=(10, 2.3))
    road(ax, -2, 105)
    car(ax, 4, CFG.lane_y, 0, EGO)
    ax.text(1.6, -CFG.road_edge - 1.9, "Our car", color=EGO, fontsize=10, family="DejaVu Serif")
    car(ax, 22, CFG.lane_y, 0, LEAD)
    ax.text(19, -CFG.road_edge - 1.9, "Lead car (yields or not)", fontsize=9, color=MUTED)
    car(ax, 92, CFG.oncoming_y, np.pi, PRED)
    ax.text(80, 0.55, "Oncoming car", fontsize=9, color=MUTED)
    person(ax, 44.5, -CFG.road_edge - 1.2)
    ax.annotate("", (44.5, CFG.road_edge + 0.8), (44.5, -CFG.road_edge - 0.7),
                arrowprops=dict(arrowstyle="->", color=PRED, lw=1.3, ls="--"))
    ax.text(47, -CFG.road_edge - 1.9, "crosses / pauses / turns along sidewalk", fontsize=9, color=PRED)
    for x, y, d in ((63, CFG.road_edge + 1.3, 1), (30, CFG.road_edge + 1.3, 1), (88, CFG.road_edge + 1.0, -1)):
        person(ax, x, y)
        ax.annotate("", (x + 4 * d, y), (x + 0.6 * d, y), arrowprops=dict(arrowstyle="->", color=PRED, lw=1))
    ax.text(62, CFG.road_edge + 2.6, "1–3 random pedestrians: walk along, stand, or jaywalk", fontsize=9, color=PRED)
    ax.plot([95, 95], [-CFG.road_edge, 0], color=NAVY, lw=2)
    ax.text(95.5, -2.6, "goal", fontsize=9, color=NAVY)
    ax.set_ylim(-CFG.road_edge - 2.4, CFG.road_edge + 3.4)
    fig.text(0.0, 1.03, "CARLA scenario family (Town15)", fontdict=dict(SERIF, size=14), transform=ax.transAxes)
    save(fig, "schematic_K_scenario_family")


def ablation():
    rows_k = [(k, lab) for k, lab in ABLATION if k in S]
    if len(rows_k) < 3:
        print("ablation runs missing; skipped")
        return
    n = S["nominal"]["n"]
    rows = []
    for k, lab in rows_k:
        s = S[k]
        rows.append([lab, f"{s['goals']}/{n}", f"{s['coll']}", "–" if s["ttg"] is None else f"{s['ttg']:.1f} s",
                     f"{max(s['clr'], 0):.2f} m" if s["coll"] == 0 else "contact"])
    table_png(rows, ["Controller", "Goals", "Collisions", "Time to goal", "Min gap"], "table_N_ablation",
              [5.4, 1.3, 1.5, 1.7, 1.5], note=f"CARLA, {n} held-out seeds, same cached VLM answers in every row.")
    lines = []
    for k, lab in rows_k:
        ttg = "--" if S[k]["ttg"] is None else f"{S[k]['ttg']:.1f}\\,s"
        lines.append(f"{lab} & \\textbf{{{S[k]['goals']}/{n}}} & \\textbf{{{S[k]['coll']}}} & {ttg} \\\\")
    (TEX / "table_ablation.tex").write_text(
        "% Ablation: remove conformal prediction, then the Gatekeeper (CARLA, 30 held-out seeds)\n"
        "\\begin{tabular}{lccc}\n\\rowcolor{gray!12} \\textbf{Controller} & \\textbf{Goals} & "
        "\\textbf{Collisions} & \\textbf{Time to goal} \\\\\n" + "\n".join(lines) + "\n\\end{tabular}\n")

    keys = [k for k, _ in rows_k][::-1]
    labels = dict(rows_k)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 2.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (m, title, xmax) in zip(axes, [("coll", f"Collisions (of {n})", n), ("goals", f"Goals (of {n})", n),
                                           ("ttg", "Mean time to goal (s)", 40)]):
        for i, k in enumerate(keys):
            v = S[k][m]
            color = EGO if k == HILITE else (CRASH if (m == "coll" and v) else NEUTRAL)
            if v is None:
                ax.text(xmax * 0.02, i, "–", va="center", color=MUTED)
                continue
            ax.barh(i, v, height=0.55, color=color, lw=0)
            ax.text(v + xmax * 0.02, i, f"{v:.1f}" if m == "ttg" else f"{v}", va="center", fontsize=10,
                    weight="bold" if k == HILITE else "normal")
        ax.set_xlim(0, xmax * 1.2)
        ax.set_title(title, loc="left", fontsize=12, family="DejaVu Serif", weight="bold", color=NAVY)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(keys)), [labels[k] for k in keys])
    save(fig, "bars_O_ablation")


if __name__ == "__main__":
    ablation()
    tables()
    bars()
    strip()
    coverage()
    calibration_scores()
    speed(10019, "Lead car brakes for a pedestrian (seed 10019)")
    speed(10006, "Pedestrian crosses in front of us (seed 10006)")
    scenario_schematic()
    for seed, t0, x0, x1, sub in [(10019, 3.0, 5, 75, "lead car yields"), (10019, 8.0, 15, 85, "waiting"),
                                  (10006, 3.0, 5, 75, "pedestrian about to cross"), (10006, 6.0, 15, 85, "crossing")]:
        ev = topdown(seed, t0, x0, x1, f"topdown_L_seed{seed}_t{t0:.0f}",
                     f"Seed {seed}: forecast at t = {t0:.0f} s", f"{t0:.0f} to {t0 + 2:.0f} s  |  {sub}")
        print(" VLM said:", [(a.id, a.behavior) for a in ev.agents])
    topdown(10019, 3.0, 5, 75, "topdown_M_seed10019_t3_with_nominal_crash",
            "Seed 10019: with vs without Gatekeeper", "orange = no filter, X = collision", show_nominal=True)
    vlm_io_panel(10019, 3.0)
    vlm_io_panel(10006, 3.0)
