"""Render a recorded sorting run (launch with record:=true, then task/sorter.py) to a 1920x1080 MP4.

    ./run.sh python task/render_video.py [recording folder, default: newest in out/recording] [--preview]

Layout: Gazebo scene camera (frames rendered during the run) | wrist camera with the YOLO + depth detections |
task status (cycle, phase, part, suction), and a strip with the bin tallies, the cup acceleration against the holding
limits and the vacuum at the cup. Played at 2x: every recorded frame (15 Hz sim time) is one video frame at 30 fps.
Signals come from the recording (signals.jsonl); the cup acceleration is the one commanded by the arm controller
(forward kinematics along its reference position, velocity and acceleration; older recordings without the controller
state: estimated from the joint angles). --preview renders 12 frames to out/video_preview/.
Writes out/sorting_cell.mp4.
"""
import json, os, sys
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from kinematics import fk  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
PREVIEW = "--preview" in sys.argv
REC_ROOT = os.path.join(ROOT, "out", "recording")
REC = os.path.abspath(args[0]) if args else os.path.join(REC_ROOT, open(os.path.join(REC_ROOT, "latest.txt")).read().strip())
CELL = json.load(open(os.path.join(ROOT, "worlds", "cell.json")))
W, H, FPS, SPEED = 1920, 1080, 30, 2.0
LIMIT_KG, ACC_H, ACC_V = 0.89, 1.0, 2.0

# ------------------------------------------------------------------ style (same palette as the drone project video)
FD = "/System/Library/Fonts/"


def font(name, size, idx=0):
    try:
        return ImageFont.truetype(FD + name, size, index=idx)
    except OSError:
        return ImageFont.load_default(size)


F_TITLE = font("Avenir Next.ttc", 28, 2); F_H = font("Avenir Next.ttc", 19, 2); F_S = font("Avenir Next.ttc", 16, 0)
F_XS = font("Avenir Next.ttc", 14, 0); F_NUM = font("Menlo.ttc", 17); F_NUMB = font("Menlo.ttc", 28, 1)
F_BIG = font("Avenir Next.ttc", 54, 2); F_MID = font("Avenir Next.ttc", 26, 0); F_BADGE = font("Avenir Next.ttc", 22, 2)
BG = (16, 20, 26); PANEL = (24, 29, 37); EDGE = (52, 60, 72); TXT = (226, 232, 240); DIM = (140, 152, 168)
ACC = (56, 189, 248); OK = (74, 222, 128); WARN = (251, 191, 36); BAD = (248, 113, 113); ORG = (251, 146, 60)
BIN_COL = {c: tuple(int(255 * v) for v in b["color"]) for c, b in CELL["bins"].items()}
BIN_COL["steel"] = (150, 156, 165)
PHASES = [("scan", "scan"), ("look", "look"), ("closeup", "close-up"), ("pick", "pick"), ("carry", "carry"), ("place", "place")]

# ------------------------------------------------------------------ recording
L = [json.loads(l) for l in open(os.path.join(REC, "signals.jsonl"))]
ST = [x for x in L if x["k"] == "status"]
t_start = next(x["t"] for x in ST if x["phase"] == "start")
t_end = next((x["t"] for x in ST if x["phase"] == "end"), ST[-1]["t"]) + 3.0
QT = np.array([x["t"] for x in L if x["k"] == "q"]); QQ = np.array([x["q"] for x in L if x["k"] == "q"])
SU = [x for x in L if x["k"] == "suction"]; SU_T = np.array([x["t"] for x in SU])


def frames(kind):
    d = os.path.join(REC, kind)
    fs = sorted(os.listdir(d)) if os.path.isdir(d) else []
    return np.array([int(f[:-4]) / 1000 for f in fs]), [os.path.join(d, f) for f in fs]


SC_T, SC_F = frames("scene"); WR_T, WR_F = frames("wrist"); DT_T, DT_F = frames("detect")
LV_T, LV_F = frames("live")                          # the live YOLO view (recordings from the detector's --live-hz)
sel = (SC_T >= t_start - 1.0) & (SC_T <= t_end)
SC_T, SC_F = SC_T[sel], [f for f, s in zip(SC_F, sel) if s]

# cup acceleration: commanded by the arm controller (second difference of the FK along its reference,
# q(+-h) = q +- v h + a h^2 / 2). Recordings without the controller state: estimated from the joint angles (FK,
# Savitzky-Golay second derivative; noisy, the joint_states stamps are irregular).
CTL = [x for x in L if x["k"] == "ctl" and len(x["ra"]) == 6]
if CTL:
    ACC_SRC = "commanded by the controller"
    TG = np.array([x["t"] for x in CTL])
    order = np.argsort(TG, kind="stable"); TG = TG[order]; CTL = [CTL[i] for i in order]
    A = []
    for x in CTL:
        q, v, a = np.zeros(7), np.zeros(7), np.zeros(7)
        q[:6], v[:6], a[:6] = x["rp"], x["rv"], x["ra"]
        P3 = [fk(q + k * v * 0.01 + 0.5 * a * (k * 0.01) ** 2)["tcp"][:3, 3] for k in (-1, 0, 1)]
        A.append((P3[0] - 2 * P3[1] + P3[2]) / 1e-4)
    A = np.array(A)
else:
    ACC_SRC = "estimated from the joint angles"
    TG = np.arange(QT[0], QT[-1], 0.02)
    QG = np.stack([np.interp(TG, QT, QQ[:, j]) for j in range(QQ.shape[1])], 1)
    P = np.array([fk(q)["tcp"][:3, 3] for q in QG])
    A = savgol_filter(P, 15, 3, deriv=2, delta=0.02, axis=0)
A_H, A_V = np.hypot(A[:, 0], A[:, 1]), np.abs(A[:, 2])
HOLD = np.zeros(len(TG), bool)                         # part on the cup (sealed)
for k, s in enumerate(SU):
    t1 = SU[k + 1]["t"] if k + 1 < len(SU) else TG[-1]
    if s["state"] == "sealed":
        HOLD[(TG >= s["t"]) & (TG < t1)] = True
VAC = np.array([s["vac"] for s in SU]); PAY = np.array([s["payload"] for s in SU])


def status_at(t):
    """Task state at sim time t from the status messages."""
    s = dict(cycle=0, phase="", cls="", est_kg=None, payload=None, flagged=[], placed={c: 0 for c in CELL["bins"]},
             last="", last_ok=True, end=None, seal=None)
    for x in ST:
        if x["t"] > t:
            break
        ph = x["phase"]
        if ph == "scan":
            s["phase"] = "scan"
            heavy = [p["cls"] for p in x.get("parts", []) if p.get("heavy")]
            s["last"] = f"scan: {x['n']} parts detected (" + ", ".join(f"{n} {c}" for c, n in sorted(
                x["counts"].items())) + ")" + (f"; {', '.join(heavy)} too heavy: stays in the bin" if heavy else "")
            s["last_ok"] = True
        if ph in ("look", "closeup", "pick", "carry", "place"):
            s["phase"] = ph
            if ph == "look":
                s.update(cls="", est_kg=None, payload=None, seal=None)
        s["cycle"] = x.get("cycle", s["cycle"])
        if "cls" in x and ph not in ("flagged", "result"):
            s["cls"] = x["cls"]
        if "est_kg" in x and ph != "flagged":
            s["est_kg"] = x["est_kg"]
        if ph == "flagged":
            s["flagged"].append((x["cls"], x["est_kg"]))
            s["last"], s["last_ok"] = f"{x['cls']} ~{x['est_kg']:.2f} kg > {LIMIT_KG} kg: flagged, not touched", False
        if ph == "seal":
            s["seal"] = x["ok"]
        if ph == "payload":
            s["payload"] = x["kg"]
        if ph == "result":
            s["last"], s["last_ok"] = (f"{x.get('cls', '')} placed" if x["ok"] else x["result"]), x["ok"]
            if x["ok"]:
                s["placed"][x["cls"]] += 1
            s["phase"] = "done"
        if ph in ("done", "end"):
            s["phase"] = "done"
        if ph == "end":
            s["end"] = x
    return s


def suction_at(t):
    k = int(np.searchsorted(SU_T, t, side="right") - 1)
    return SU[max(k, 0)]


# ------------------------------------------------------------------ drawing helpers
def panel(d, x0, y0, x1, y1, title=None):
    d.rounded_rectangle([x0, y0, x1, y1], 10, fill=PANEL, outline=EDGE)
    if title:
        d.text((x0 + 14, y0 + 9), title, font=F_H, fill=TXT)


def fit(path, w, h):
    img = cv2.imread(path)[:, :, ::-1]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def chart(d, x0, y0, x1, y1, t, series, ymax, limits=(), shade=None, ylabel="", window=30.0, step=None):
    """Strip chart of the last `window` seconds: series = [(T, Y, colour, label)], limits = [(y, colour, label)]."""
    d.rectangle([x0, y0, x1, y1], fill=(19, 23, 30), outline=EDGE)
    X = lambda tt: x0 + (tt - (t - window)) / window * (x1 - x0)            # noqa: E731
    Y = lambda v: y1 - np.clip(v / ymax, 0, 1) * (y1 - y0)                 # noqa: E731
    if shade is not None:
        TT, M = shade
        k = (TT > t - window) & (TT <= t)
        edges = np.flatnonzero(np.diff(np.r_[0, M[k].astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            d.rectangle([X(TT[k][a]), y0 + 1, X(TT[k][b - 1]), y1 - 1], fill=(34, 44, 40))
    for v in np.arange(0, ymax + 1e-9, step or ymax / 4):
        d.line([x0, Y(v), x1, Y(v)], fill=(34, 40, 50))
        d.text((x0 - 6, Y(v)), f"{v:g}", font=F_XS, fill=DIM, anchor="rm")
    for v, col, lab in limits:
        yy = Y(v)
        for xx in range(int(x0), int(x1), 12):
            d.line([xx, yy, min(xx + 6, x1), yy], fill=col, width=2)
        d.text((x1 - 6, yy - 3), lab, font=F_XS, fill=col, anchor="rb")
    for TT, YY, col, lab in series:
        k = (TT > t - window) & (TT <= t)
        if k.sum() > 1:
            d.line(list(zip(X(TT[k]), Y(YY[k]))), fill=col, width=2)
    d.text((x0 + 6, y0 + 4), ylabel, font=F_XS, fill=DIM)


def compose(t, f_scene, play):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    s = status_at(t)
    su = suction_at(t)
    # title bar
    d.text((22, 14), "Mixed-object sorting · UR10 + rotary vacuum gripper", font=F_TITLE, fill=TXT)
    d.text((W - 22, 20), f"ROS 2 Jazzy · MoveIt 2 · Gazebo Harmonic · YOLO      sim t {t - t_start:6.1f} s   "
           f"{play:g}× speed", font=F_S, fill=DIM, anchor="ra")
    # scene
    canvas.paste(Image.fromarray(fit(f_scene, 1280, 720)), (0, 60))
    if s["phase"] == "scan" and not s["cycle"]:
        lab = "scan  ·  YOLO + depth over the whole source bin, before anything is touched"
        bw = d.textlength(lab, font=F_BADGE) + 28
        d.rounded_rectangle([16, 76, 16 + bw, 114], 8, fill=(16, 20, 26))
        d.text((30, 95), lab, font=F_BADGE, fill=TXT, anchor="lm")
    if s["cycle"]:
        ph = dict(PHASES).get(s["phase"], s["phase"])
        lab = f"cycle {s['cycle']}" + (f"  ·  {ph}" if ph and ph != "done" else "") + \
              (f"  ·  {s['cls']}" if s["cls"] else "")
        bw = d.textlength(lab, font=F_BADGE) + 28
        d.rounded_rectangle([16, 76, 16 + bw, 114], 8, fill=(16, 20, 26))
        d.text((30, 95), lab, font=F_BADGE, fill=TXT, anchor="lm")
    if s["last"]:
        bw = d.textlength(s["last"], font=F_S) + 26
        d.rounded_rectangle([16, 122, 16 + bw, 152], 8, fill=(16, 20, 26))
        d.text((29, 137), s["last"], font=F_S, fill=OK if s["last_ok"] else WARN, anchor="lm")
    # wrist camera (detections for 2.5 s after each one)
    k = int(np.searchsorted(DT_T, t, side="right") - 1)
    kl = int(np.searchsorted(LV_T, t, side="right") - 1)
    if kl >= 0 and t - LV_T[kl] < 1.0:
        img, tag = fit(LV_F[kl], 640, 480), "wrist camera · live YOLO + depth: class, grasp point, next pick"
    elif k >= 0 and t - DT_T[k] < 2.5:
        img, tag = fit(DT_F[k], 640, 480), "wrist camera · YOLO + depth: class, grasp point"
    else:
        j = int(np.clip(np.searchsorted(WR_T, t, side="right") - 1, 0, len(WR_F) - 1))
        img, tag = fit(WR_F[j], 640, 480), "wrist camera (RGB-D, 67.5 mm beside the cup)"
    canvas.paste(Image.fromarray(img), (1280, 60))
    if not tag.startswith("wrist camera · live"):                 # the live view carries its own title bar
        d.rounded_rectangle([1290, 70, 1290 + d.textlength(tag, font=F_XS) + 20, 96], 6, fill=(16, 20, 26))
        d.text((1300, 83), tag, font=F_XS, fill=TXT, anchor="lm")
    # status panel
    x0, y0 = 1290, 550
    panel(d, x0, y0, W - 10, 770, "Task")
    xx = x0 + 16
    for key, lab in PHASES:
        on = s["phase"] == key
        w_ = d.textlength(lab, font=F_S) + 22
        d.rounded_rectangle([xx, y0 + 42, xx + w_, y0 + 70], 7, fill=ACC if on else (36, 43, 54))
        d.text((xx + w_ / 2, y0 + 56), lab, font=F_S, fill=BG if on else DIM, anchor="mm")
        xx += w_ + 8
    rows = [("part", (s["cls"] or "–") + (f"   est. {s['est_kg']:.2f} kg (vision)" if s["est_kg"] is not None else "")),
            ("suction", f"{su['state'] or 'off':<8} {su['vac']:5.1f} kPa abs"),
            ("payload", (f"{s['payload']:.2f} kg  (limit {LIMIT_KG} kg)" if s["payload"] is not None else "–"))]
    for i, (a, b) in enumerate(rows):
        d.text((x0 + 16, y0 + 86 + 32 * i), a, font=F_S, fill=DIM)
        col = TXT
        if a == "suction":
            col = OK if su["state"] == "sealed" else WARN if su["state"] in ("pumping", "no_seal") else TXT
        if a == "payload" and s["payload"] is not None:
            col = OK if s["payload"] <= LIMIT_KG else BAD
        d.text((x0 + 110, y0 + 84 + 32 * i), b, font=F_NUM, fill=col)
    d.text((x0 + 16, y0 + 186), "pump-down 0.4 s · vacuum confirmed before lifting · vented only on the bin floor",
           font=F_XS, fill=DIM)
    # bottom strip: bins | cup acceleration | vacuum
    yb0, yb1 = 784, H - 12
    panel(d, 10, yb0, 630, yb1, "Bins")
    for i, c in enumerate(["box", "can", "bottle", "fruit"]):
        bx, by = 30 + i * 150, yb0 + 56
        n_tot = sum(1 for o in CELL["objects"] if o["class"] == c)
        d.rounded_rectangle([bx, by, bx + 130, by + 120], 8, fill=(30, 36, 46), outline=BIN_COL[c], width=3)
        d.text((bx + 65, by + 22), c, font=F_H, fill=BIN_COL[c], anchor="mm")
        d.text((bx + 65, by + 70), f"{s['placed'][c]}/{n_tot}", font=F_NUMB, fill=TXT, anchor="mm")
    fl = ", ".join(f"{c} ~{kg:.1f} kg" for c, kg in s["flagged"]) or "–"
    d.text((30, yb0 + 192), f"left in the source bin (over {LIMIT_KG} kg): {fl}", font=F_S, fill=WARN if s["flagged"] else DIM)
    if s["end"]:
        e = s["end"]
        d.text((30, yb0 + 222), f"final check (Gazebo poses): {e['correct']}/{e['objects']} objects where they belong",
               font=F_H, fill=OK if e["correct"] == e["objects"] else BAD)
    panel(d, 640, yb0, 1280, yb1, f"Cup acceleration ({ACC_SRC})")
    chart(d, 690, yb0 + 44, 1262, yb1 - 30, t, [(TG, A_H, ACC, "sideways"), (TG, A_V, ORG, "vertical")], 2.5,
          limits=[(ACC_H, ACC, "sideways limit 1.0"), (ACC_V, ORG, "vertical limit 2.0")], shade=(TG, HOLD),
          ylabel="m/s²", step=0.5)
    d.text((690, yb1 - 24), "blue sideways · orange vertical · green band: part on the cup · last 30 s",
           font=F_XS, fill=DIM)
    panel(d, 1290, yb0, W - 10, yb1, "Vacuum at the cup")
    chart(d, 1340, yb0 + 44, W - 28, yb1 - 30, t, [(SU_T, 101.3 - VAC, OK, "vacuum")], 60.0,
          limits=[(101.3 - 56.3, OK, "sealed 56.3 kPa abs")], shade=(TG, HOLD), ylabel="kPa below atm.")
    d.text((1340, yb1 - 24), "pump-down on the part, hold, vent on the bin floor · last 30 s", font=F_XS, fill=DIM)
    return canvas


def card(lines, sub=None):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    y = 330
    for text, f, col in lines:
        d.text((W / 2, y), text, font=f, fill=col, anchor="mm")
        y += f.size * 1.6
    if sub:
        d.text((W / 2, H - 90), sub, font=F_S, fill=DIM, anchor="mm")
    return canvas


def outro_lines():
    e = next((x for x in ST if x["phase"] == "end"), None)
    lines = [("Result", F_BIG, TXT)]
    if e:
        lines.append((f"this run: {e['correct']}/{e['objects']} objects where they belong · "
                      f"{e['placed']} sorted, steel block (2.4 kg) left in the source bin", F_MID, OK))
    sp = os.path.join(ROOT, "out", "eval", "summary.json")
    if os.path.exists(sp):
        S = json.load(open(sp))
        lines.append((f"evaluation, {S['layouts']} bin layouts: {S['correct']}/{S['objects']} objects correct · "
                      f"pick cycle median {S['cycle_s']['median']:.1f} s", F_MID, TXT))
        lines.append((f"grasp point error median {S['grasp_xy_mm']['median']:.1f} mm · placement error median "
                      f"{S['place_xy_mm']['median']:.1f} mm", F_MID, TXT))
        lines.append((f"part on the cup: controller commanded ≤ {S['peak_cup_acc_commanded']['h_max']:.2f} m/s² "
                      f"sideways (limit 1.0), ≤ {S['peak_cup_acc_commanded']['v_max']:.2f} m/s² vertical (limit 2.0)",
                      F_MID, TXT))
    return lines


def main():
    out = os.path.join(ROOT, "out", "sorting_cell.mp4")
    idx = list(range(len(SC_F)))
    if PREVIEW:
        idx = [int(k) for k in np.linspace(0, len(SC_F) - 1, 12)]
        os.makedirs(os.path.join(ROOT, "out", "video_preview"), exist_ok=True)
        for n, i in enumerate(idx):
            compose(SC_T[i], SC_F[i], SPEED).save(os.path.join(ROOT, "out", "video_preview", f"frame_{n:02d}.jpg"),
                                                  quality=88)
        print(f"12 preview frames in out/video_preview (run {SC_T[-1] - SC_T[0]:.0f} s sim)")
        return
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
    intro = card([("Mixed-object sorting with a vacuum gripper", F_BIG, TXT),
                  ("UR10 with a custom rotary single-cup vacuum gripper and wrist RGB-D camera (from CAD)", F_MID, DIM),
                  ("YOLO + depth grasp points · MoveIt 2 (OMPL, Pilz) · ros2_control · Gazebo Harmonic", F_MID, DIM),
                  ("design limits: 31.8 N holding force · ≤ 0.89 kg in motion · 1 m/s² sideways · 2 m/s² lifting",
                   F_S, ACC)], sub=f"simulation recording, played at {SPEED:g}× speed")
    for _ in range(int(3.5 * FPS)):
        vw.write(np.asarray(intro)[:, :, ::-1])
    for n, i in enumerate(idx):
        vw.write(np.asarray(compose(SC_T[i], SC_F[i], SPEED))[:, :, ::-1])
        if n % 300 == 0:
            print(f"frame {n}/{len(idx)}", flush=True)
    outro = card(outro_lines(), sub="ROS 2 Jazzy · MoveIt 2 · ros2_control · Gazebo Harmonic · simulation")
    for _ in range(int(6 * FPS)):
        vw.write(np.asarray(outro)[:, :, ::-1])
    vw.release()
    print(f"wrote {out}: {(len(idx) + 9.5 * FPS) / FPS:.0f} s")


if __name__ == "__main__":
    main()
