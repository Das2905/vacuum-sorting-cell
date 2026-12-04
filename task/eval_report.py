"""Evaluation dashboard from out/eval/ (task/evaluate.py) -> out/eval/dashboard.png.

    ./run.sh python task/eval_report.py

Headline tiles (sorting accuracy, first-attempt picks, cycle time, the steel block), then:
  * the pick-and-place cycle split into its phases (median times, one stacked bar);
  * grasp-point error (close-up detection vs the true top centre) and placement error (vs the chosen slot);
  * peak sideways cup acceleration per pick (part on the cup): the plan as it came from the planner vs what the
    controller commanded after the check had slowed it down, against the 1.0 m/s^2 holding limit;
  * accuracy per class and every failed cycle.
Colours: the documented dark categorical palette (slots 1-5 in their fixed order) on the dark chart surface.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "eval")
SURF, PAGE, INK, INK2, GRID, AXIS = "#191919", "#0b0b0b", "#efefef", "#9c9c9c", "#303030", "#474747"
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]          # dark slots 1-5, fixed order
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"
PHASES = [("look", "look"), ("closeup", "close-up"), ("pick", "pick"), ("carry", "carry"), ("place", "place")]

plt.rcParams.update({"font.family": ["Avenir Next", "Helvetica Neue", "DejaVu Sans"], "font.size": 11,
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": AXIS, "axes.facecolor": SURF, "figure.facecolor": PAGE,
                     "axes.titlecolor": INK, "axes.titlesize": 13, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlepad": 10})


def style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def tile(ax, value, label, sub, col=INK):
    ax.set_facecolor(SURF)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.text(0.06, 0.62, value, fontsize=30, fontweight="bold", color=col, transform=ax.transAxes, va="center")
    ax.text(0.06, 0.30, label, fontsize=12, color=INK, transform=ax.transAxes, va="center")
    ax.text(0.06, 0.12, sub, fontsize=10, color=INK2, transform=ax.transAxes, va="center")


def main():
    S = json.load(open(os.path.join(OUT, "summary.json")))
    runs = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.startswith("layout_")]
    runs = [r for r in runs if "picks" in r]
    picks = [p for r in runs for p in r["picks"]]
    placed = [p for p in picks if p["result"] == "placed"]

    fig = plt.figure(figsize=(16, 10.4), dpi=110)
    gs = fig.add_gridspec(3, 12, height_ratios=[0.5, 1, 1], hspace=0.5, wspace=1.2,
                          left=0.05, right=0.98, top=0.90, bottom=0.07)
    fig.text(0.05, 0.955, "Sorting cell evaluation", fontsize=22, fontweight="bold", color=INK)
    fig.text(0.05, 0.925, f"{S['layouts']} bin layouts (the cell's own + {S['layouts'] - 1} random), 12 objects each, "
             "scored against Gazebo ground truth · times in sim time", fontsize=12, color=INK2)

    # --- headline tiles
    t = [fig.add_subplot(gs[0, 3 * k:3 * k + 3]) for k in range(4)]
    ok_all = S["correct"] == S["objects"]
    tile(t[0], f"{S['correct']}/{S['objects']}", "objects where they belong",
         f"{S['layouts_all_correct']}/{S['layouts']} layouts fully correct", GOOD if ok_all else WARN)
    tile(t[1], f"{100 * S['first_attempt_success']:.0f} %", "picks placed at the first attempt",
         f"{S['placed']} of {S['pick_attempts']} pick attempts")
    tile(t[2], f"{S['cycle_s']['median']:.1f} s", "pick-and-place cycle (median)",
         f"p95 {S['cycle_s']['p95']:.1f} s · whole bin median {S['layout_total_s']['median']:.0f} s")
    tile(t[3], f"{S['steel_flagged_by_vision']}/{S['layouts']}", "steel block (2.4 kg) left in the bin",
         "vision estimate > 0.89 kg: never touched")

    # --- cycle phases: one stacked bar of median phase times
    ax = fig.add_subplot(gs[1, 0:6])
    style(ax, "x")
    left = 0.0
    for (key, lab), col in zip(PHASES, SERIES):
        v = S["phase_s"].get(key, {}).get("median") or 0.0
        ax.barh(0, v, left=left, height=0.5, color=col, edgecolor=SURF, linewidth=2)
        ax.text(left + v / 2, 0, f"{lab}\n{v:.1f} s", ha="center", va="center", fontsize=10.5, color="#ffffff")
        left += v
    ax.set_xlim(0, left * 1.02); ax.set_ylim(-0.75, 0.45); ax.set_yticks([])
    ax.set_xlabel("seconds (median of each phase)")
    ax.set_title("Where a pick-and-place cycle spends its time (moves blended, no stop between them)")
    ax.text(0.01, 0.13, "look: detection at the overview pose  ·  close-up: camera over the part, detect again  ·  "
            "pick: approach, seal,\nweigh, lift  ·  carry: over to the bin  ·  place: lower, vent, back to the overview "
            "pose",
            fontsize=9, color=INK2, transform=ax.transAxes, va="center")

    # --- grasp error / placement error histograms
    for k, (key, title, col, xmax) in enumerate([
            ("grasp_xy_mm", "Grasp point error (close-up vs true top centre)", SERIES[0], 8),
            ("place_xy_mm", "Placement error (part vs chosen slot)", SERIES[0], 16)]):
        ax = fig.add_subplot(gs[1, 6 + 3 * k:9 + 3 * k])
        style(ax)
        v = np.array([p[key] for p in picks if p.get(key) is not None])
        if len(v):
            ax.hist(np.clip(v, 0, xmax), bins=np.linspace(0, xmax, 17), color=col, edgecolor=SURF, linewidth=2)
            med, p95 = np.median(v), np.percentile(v, 95)
            top = ax.get_ylim()[1]
            ax.set_ylim(0, top * 1.25)
            for x, lab, yy in ((med, f"median {med:.1f}", 1.2), (p95, f"p95 {p95:.1f}", 1.06)):
                ax.axvline(x, color=INK2, linewidth=1.2, linestyle=(0, (3, 3)))
                ax.text(x, top * yy, f" {lab}", color=INK, fontsize=9.5, va="top")
        ax.set_xlabel("mm"); ax.set_ylabel("picks")
        ax.set_title(title, fontsize=11.5)

    # --- cup acceleration per carry: first plan vs executed (commanded)
    ax = fig.add_subplot(gs[2, 0:7])
    style(ax)
    pl = [p for p in placed if p.get("peak_h_planned_first") is not None and p.get("exec_cmd_h") is not None]
    x = np.arange(len(pl))
    first = np.array([p["peak_h_planned_first"] for p in pl]); ex = np.array([p["exec_cmd_h"] for p in pl])
    for xi, a, b in zip(x, first, ex):
        if a - b > 0.02:
            ax.plot([xi, xi], [b, a], color=AXIS, linewidth=1.5, zorder=1)
    ax.scatter(x, first, s=42, color=SERIES[1], edgecolor=SURF, linewidth=2, zorder=3, label="as planned")
    ax.scatter(x, ex, s=42, color=SERIES[0], edgecolor=SURF, linewidth=2, zorder=4,
               label="as run (commanded by the controller)")
    ax.axhline(1.0, color=INK, linewidth=1.2, linestyle=(0, (4, 3)), label="holding limit 1.0 m/s²")
    ax.set_ylim(0, max(2.0, first.max() * 1.25 if len(first) else 2.0))
    ax.set_xlim(-1, len(pl))
    ax.set_xticks([])
    ax.set_xlabel(f"picks in run order ({len(pl)}; slowed down before running: {S['carries_replanned']})")
    ax.set_ylabel("peak sideways cup acceleration, m/s²")
    ax.set_title("Holding limit: every move with a part on the cup is checked before it runs")
    ax.legend(loc="upper right", frameon=False, fontsize=10, ncol=3, labelcolor=INK)

    # --- per class + failures (a table, not a chart)
    ax = fig.add_subplot(gs[2, 7:12])
    ax.axis("off")
    ax.set_title("Per class and failures")
    rows = [("class", "correct", "")]
    for c in ("box", "can", "bottle", "fruit", "steel"):
        d = S["accuracy_by_class"].get(c)
        if d:
            rows.append((c, f"{d['correct']}/{d['objects']}", "left in the source bin" if c == "steel" else "in its bin"))
    for i, (a, b, c_) in enumerate(rows):
        y = 0.95 - 0.085 * i
        w = "bold" if i == 0 else "normal"
        ax.text(0.0, y, a, fontsize=11, color=INK2 if i == 0 else INK, fontweight=w, transform=ax.transAxes)
        ax.text(0.28, y, b, fontsize=11, color=INK2 if i == 0 else INK, fontweight=w, transform=ax.transAxes)
        ax.text(0.48, y, c_, fontsize=10, color=INK2, transform=ax.transAxes)
    y = 0.95 - 0.085 * len(rows) - 0.03
    fails = S["failures"]
    ax.text(0.0, y, f"failed cycles: {len(fails)}" + (" (part put back each time)" if fails else ""),
            fontsize=11, color=INK, fontweight="bold", transform=ax.transAxes)
    for k, f in enumerate(fails[:5]):
        ax.text(0.0, y - 0.08 * (k + 1), f"layout {f['layout']}, cycle {f['cycle']}: {f['result']}", fontsize=9.5,
                color=INK2, transform=ax.transAxes)
    fix = os.path.join(ROOT, "out", "eval_fixcheck")
    if fails and os.path.isdir(fix):
        fr = [json.load(open(os.path.join(fix, f))) for f in sorted(os.listdir(fix)) if f.startswith("layout_")]
        txt = ", ".join(f"layout {r['layout']} {r['correct']}/{r['objects']}" for r in fr if "layout" in r)
        ax.text(0.0, y - 0.08 * (min(len(fails), 5) + 1),
                "cause: neighbour shapes overlapped the held part, MoveIt refused the lift; fixed (overlapping",
                fontsize=9.5, color=INK2, transform=ax.transAxes)
        ax.text(0.0, y - 0.08 * (min(len(fails), 5) + 2), f"shapes cleared before the lift), re-run: {txt}",
                fontsize=9.5, color=GOOD, transform=ax.transAxes)
    fig.text(0.05, 0.012, f"grasp z error median {S['grasp_z_mm']['median']:.1f} mm · long side vs bin "
            f"≤ {S['long_side_deg']['max']:.1f}° · part on the cup: commanded vertical acceleration ≤ "
            f"{S['peak_cup_acc_commanded']['v_max']:.2f} m/s² (limit 2.0) · cup tracking error per pick median "
            f"{S['cup_tracking_error_mm']['median']:.0f} mm, p95 {S['cup_tracking_error_mm']['p95']:.0f} mm",
            fontsize=9.5, color=INK2)
    path = os.path.join(OUT, "dashboard.png")
    fig.savefig(path, facecolor=PAGE)
    print("wrote", path)


if __name__ == "__main__":
    main()
