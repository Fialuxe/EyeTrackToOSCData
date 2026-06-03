"""
Calibration & validation log analyzer — v8
============================================
Reads a JSONL log produced by CalibLogger and saves diagnostic PNG figures.

Usage
-----
    python -m gaze_tracker_v8.analyze                         # newest log
    python -m gaze_tracker_v8.analyze logs/calib_XXXX.jsonl  # specific file

Output (same directory as the log, all .gitignore'd as *.png)
------
    <stem>_1_calib_geometry.png   — 3D scatter, vergence, Z_mm timeline
    <stem>_2_corner_clouds.png    — per-corner XZ / XY / YZ scatter
    <stem>_3_validation.png       — screen map, error bars, error correlations
"""

import sys
import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

plt.style.use("dark_background")

# ── Log I/O ──────────────────────────────────────────────────────────

def load_log(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def find_newest_log() -> Path:
    log_dir = Path(__file__).resolve().parent.parent.parent / "logs"
    files = sorted(log_dir.glob("calib_*.jsonl"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No calib_*.jsonl in {log_dir}")
    return files[-1]


def split_by_type(records: list) -> dict:
    out = defaultdict(list)
    for r in records:
        out[r["type"]].append(r)
    return out


# ── Palette ───────────────────────────────────────────────────────────

_PAL = ["#00DC50", "#50B4FF", "#FFA03C", "#FF50B4",
        "#C8C8C8", "#3CDCFF", "#B450FF", "#FFDC3C", "#64FFA0"]

def _col(i): return _PAL[i % len(_PAL)]

def _err_col(e):
    if e < 60:  return "#00DC50"
    if e < 150: return "#50B4FF"
    return "#FF3232"


# ── Figure 1 — Calibration 3D geometry ───────────────────────────────

def fig_calib_geometry(by_type: dict, out: Path):
    frames    = by_type["frame"]
    summaries = {r["corner_idx"]: r for r in by_type["corner_summary"]}
    reproj    = by_type["reprojection"]

    # Group per corner
    acc_pts  = defaultdict(list)  # accepted binocular intersections
    all_verg = defaultdict(list)  # all vergence distances (accepted only)
    zmm_ts   = []                 # (wall_time, Z_mm, corner_idx)

    for r in frames:
        ci = r["corner_idx"]
        if r.get("pt3d") and r.get("accepted"):
            acc_pts[ci].append(r["pt3d"])
            all_verg[ci].append(r["vergence_dist_mm"])
        if r.get("Z_mm") is not None:
            zmm_ts.append((r["_ts"], r["Z_mm"], ci))

    n_corners = max(list(acc_pts) + list(all_verg), default=0) + 1

    fig = plt.figure(figsize=(20, 10))
    fig.suptitle("Calibration — 3D Geometry & Quality", fontsize=14, fontweight="bold")
    gs = GridSpec(2, 4, figure=fig, hspace=0.50, wspace=0.38)

    # ── XZ scatter (side view) ───────────────────────────────────────
    ax_xz = fig.add_subplot(gs[0, 0])
    for ci, pts in acc_pts.items():
        a = np.array(pts)
        ax_xz.scatter(a[:, 0], a[:, 2], s=6, alpha=0.5, color=_col(ci),
                      label=summaries.get(ci, {}).get("corner_name", f"C{ci}"))
    ax_xz.set_xlabel("X mm  (←left  right→)")
    ax_xz.set_ylabel("Z mm  (depth)")
    ax_xz.set_title("Side view XZ")
    ax_xz.legend(fontsize=7, markerscale=2)

    # ── XY scatter (front view) ──────────────────────────────────────
    ax_xy = fig.add_subplot(gs[0, 1])
    for ci, pts in acc_pts.items():
        a = np.array(pts)
        ax_xy.scatter(a[:, 0], a[:, 1], s=6, alpha=0.5, color=_col(ci))
    ax_xy.set_xlabel("X mm"); ax_xy.set_ylabel("Y mm  (↑up  down↓)")
    ax_xy.set_title("Front view XY")

    # ── YZ scatter (depth-vertical) ──────────────────────────────────
    ax_yz = fig.add_subplot(gs[0, 2])
    for ci, pts in acc_pts.items():
        a = np.array(pts)
        ax_yz.scatter(a[:, 2], a[:, 1], s=6, alpha=0.5, color=_col(ci))
    ax_yz.set_xlabel("Z mm  (depth)"); ax_yz.set_ylabel("Y mm")
    ax_yz.set_title("Depth-vertical YZ")

    # ── Vergence violin ──────────────────────────────────────────────
    ax_verg = fig.add_subplot(gs[0, 3])
    keys = sorted(all_verg)
    vdata  = [all_verg[k] for k in keys]
    vlabels = [summaries.get(k, {}).get("corner_name", f"C{k}") for k in keys]
    if vdata:
        vp = ax_verg.violinplot(vdata, positions=range(len(vdata)),
                                showmedians=True, showextrema=True)
        for body, k in zip(vp["bodies"], keys):
            body.set_facecolor(_col(k)); body.set_alpha(0.55)
        vp["cmedians"].set_color("white"); vp["cmedians"].set_lw(1.5)
    ax_verg.set_xticks(range(len(vlabels)))
    ax_verg.set_xticklabels(vlabels, fontsize=7, rotation=20)
    ax_verg.set_ylabel("Vergence distance (mm)")
    ax_verg.set_title("Vergence per corner")
    ax_verg.axhline(40, color="red", lw=1.2, linestyle="--", label="gate 40mm")
    ax_verg.legend(fontsize=7)

    # ── Z_mm timeline ────────────────────────────────────────────────
    ax_z = fig.add_subplot(gs[1, :2])
    if zmm_ts:
        t0 = zmm_ts[0][0]
        for ci in sorted(set(x[2] for x in zmm_ts)):
            sub = [(x[0] - t0, x[1]) for x in zmm_ts if x[2] == ci]
            ts_, zs_ = zip(*sub)
            name = summaries.get(ci, {}).get("corner_name", f"C{ci}")
            ax_z.plot(ts_, zs_, lw=0.8, alpha=0.8, color=_col(ci), label=name)
    ax_z.set_xlabel("Time (s)"); ax_z.set_ylabel("Z_mm  (head depth)")
    ax_z.set_title("Head depth Z_mm during calibration")
    ax_z.legend(fontsize=7, ncol=3)

    # ── Accepted / rejected / 3D std ─────────────────────────────────
    ax_cnt = fig.add_subplot(gs[1, 2])
    s_list = sorted(summaries.values(), key=lambda r: r["corner_idx"])
    if s_list:
        names = [r["corner_name"] for r in s_list]
        n_acc = [r["n_accepted"] for r in s_list]
        n_rej = [r["n_rejected"] for r in s_list]
        stds  = [r["std_3d_mm"]  for r in s_list]
        x = np.arange(len(names))
        ax_cnt.bar(x - 0.2, n_acc, 0.35, label="accepted", color="#50DC80")
        ax_cnt.bar(x + 0.2, n_rej, 0.35, label="rejected",  color="#FF6060")
        ax_cnt.set_xticks(x); ax_cnt.set_xticklabels(names, fontsize=7, rotation=20)
        ax_cnt.set_ylabel("Frames"); ax_cnt.set_title("Accepted vs rejected + 3D std")
        ax_cnt.legend(fontsize=7, loc="upper left")
        ax2 = ax_cnt.twinx()
        ax2.plot(x, stds, "o--", color="orange", lw=1.5, ms=5, label="std 3D (mm)")
        ax2.set_ylabel("Std 3D mm", color="orange"); ax2.tick_params(axis="y", colors="orange")
        ax2.legend(fontsize=7, loc="upper right")

    # ── Reprojection errors ──────────────────────────────────────────
    ax_rp = fig.add_subplot(gs[1, 3])
    if reproj:
        errs = [r["error_px"] for r in reproj]
        lbl  = [f"({int(r['target_px'][0])},\n{int(r['target_px'][1])})" for r in reproj]
        cols = [_err_col(e) for e in errs]
        ax_rp.bar(range(len(errs)), errs, color=cols, alpha=0.85)
        ax_rp.set_xticks(range(len(errs))); ax_rp.set_xticklabels(lbl, fontsize=6)
        ax_rp.set_ylabel("Reprojection error (px)"); ax_rp.set_title("Reprojection error")
        ax_rp.axhline(60,  color="orange", lw=1, linestyle="--", label="60px")
        ax_rp.axhline(120, color="red",    lw=1, linestyle="--", label="120px")
        ax_rp.legend(fontsize=7)

    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out.name}")


# ── Figure 2 — Per-corner 3D point clouds ────────────────────────────

def fig_corner_clouds(by_type: dict, out: Path):
    frames    = by_type["frame"]
    summaries = {r["corner_idx"]: r for r in by_type["corner_summary"]}

    corner_data = defaultdict(list)
    for r in frames:
        if r.get("pt3d") is not None:
            corner_data[r["corner_idx"]].append(r)

    n = max(corner_data, default=0) + 1
    cols_n = 3
    rows_n = math.ceil(n / cols_n)

    fig, axes = plt.subplots(rows_n, cols_n * 3,
                             figsize=(cols_n * 3 * 4, rows_n * 4))
    fig.suptitle("Per-corner 3D point clouds", fontsize=13, fontweight="bold")
    axes = np.array(axes).reshape(rows_n, cols_n, 3)

    for ci in range(n):
        row, col = divmod(ci, cols_n)
        ax_xz = axes[row, col, 0]
        ax_xy = axes[row, col, 1]
        ax_yz = axes[row, col, 2]

        data = corner_data[ci]
        name = summaries.get(ci, {}).get("corner_name", f"C{ci}")
        s    = summaries.get(ci, {})

        acc = np.array([r["pt3d"] for r in data if r.get("accepted") and r.get("pt3d")])
        rej = np.array([r["pt3d"] for r in data if not r.get("accepted") and r.get("pt3d")])

        title = f"{name}  std={s.get('std_3d_mm', 0):.1f}mm  n={s.get('n_accepted', 0)}"

        for ax, (xi, yi, xl, yl) in zip(
            [ax_xz, ax_xy, ax_yz],
            [(0, 2, "X mm", "Z mm"), (0, 1, "X mm", "Y mm"), (2, 1, "Z mm", "Y mm")],
        ):
            if len(acc):
                ax.scatter(acc[:, xi], acc[:, yi], s=8, alpha=0.55,
                           color="#50DC80", label=f"acc n={len(acc)}")
                ax.axvline(acc[:, xi].mean(), color="#50DC80", lw=0.8, linestyle="--", alpha=0.6)
                ax.axhline(acc[:, yi].mean(), color="#50DC80", lw=0.8, linestyle="--", alpha=0.6)
            if len(rej):
                ax.scatter(rej[:, xi], rej[:, yi], s=8, alpha=0.3,
                           color="#FF6060", label=f"rej n={len(rej)}")
            ax.set_xlabel(xl, fontsize=7); ax.set_ylabel(yl, fontsize=7)
            ax.tick_params(labelsize=6)

        ax_xz.set_title(title, fontsize=8)
        ax_xz.legend(fontsize=6)

    # Hide unused subplots
    for ci in range(n, rows_n * cols_n):
        row, col = divmod(ci, cols_n)
        for ax in axes[row, col]:
            ax.set_visible(False)

    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out.name}")


# ── Figure 3 — Validation accuracy ───────────────────────────────────

def fig_validation(by_type: dict, session: dict, out: Path):
    vf = by_type["validation_frame"]
    vt = sorted(by_type["validation_target"], key=lambda r: r["target_idx"])

    if not vt:
        print("  No validation records — skipping figure 3.")
        return

    W = session.get("screen_w", 1920)
    H = session.get("screen_h", 1080)

    fig = plt.figure(figsize=(20, 10))
    fig.suptitle("Validation — Gaze Accuracy", fontsize=14, fontweight="bold")
    gs = GridSpec(2, 4, figure=fig, hspace=0.50, wspace=0.38)

    # ── Screen map ───────────────────────────────────────────────────
    ax_map = fig.add_subplot(gs[:, :2])
    ax_map.set_xlim(0, W); ax_map.set_ylim(H, 0)
    ax_map.set_facecolor("#0d0d0d")
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_title(f"Screen map  ({W}×{H}px)\ncircle=target  dot=mean estimate  ring=1σ")
    ax_map.set_xlabel("Screen X (px)"); ax_map.set_ylabel("Screen Y (px)")

    # Draw screen border
    for spine in ax_map.spines.values():
        spine.set_edgecolor("#404040"); spine.set_lw(1.5)

    # Per-target ellipses for individual frame estimates
    for r in vt:
        ti = r["target_idx"]
        tx, ty = r["target_px"]
        col = _col(ti)
        # Draw all individual frame estimates lightly
        frames_ti = [f for f in vf if f["target_idx"] == ti and f.get("estimated_px")]
        if frames_ti:
            pts = np.array([f["estimated_px"] for f in frames_ti])
            ax_map.scatter(pts[:, 0], pts[:, 1], s=3, alpha=0.15, color=col)

        # Target ring
        circ = plt.Circle((tx, ty), 18, fill=False, edgecolor=col, lw=1.8)
        ax_map.add_patch(circ)
        ax_map.text(tx + 20, ty - 4, f"T{ti}", color=col, fontsize=6, alpha=0.8)

        if r["n_valid"] > 0:
            ex, ey = r["mean_est_px"]
            err = r["error_px"]
            std = r["std_px"]
            ec = _err_col(err)
            # 1-sigma ring
            if std > 2:
                sc = plt.Circle((ex, ey), std, fill=False, edgecolor=ec, lw=1, linestyle="--", alpha=0.6)
                ax_map.add_patch(sc)
            ax_map.plot(ex, ey, "o", color=ec, ms=8, zorder=5)
            ax_map.plot([tx, ex], [ty, ey], "-", color=ec, lw=1.2, alpha=0.7, zorder=4)
            ax_map.text(ex + 12, ey - 8, f"{err:.0f}px", color=ec, fontsize=7, fontweight="bold")

    # ── Error bar chart ──────────────────────────────────────────────
    ax_bar = fig.add_subplot(gs[0, 2])
    labels = [f"T{r['target_idx']}" for r in vt]
    errs   = [r["error_px"] for r in vt]
    stds   = [r["std_px"]   for r in vt]
    cols_b = [_err_col(e)   for e in errs]
    ax_bar.bar(range(len(errs)), errs, color=cols_b, alpha=0.85)
    ax_bar.errorbar(range(len(errs)), errs, yerr=stds,
                    fmt="none", ecolor="white", capsize=4, lw=1.2)
    ax_bar.set_xticks(range(len(labels))); ax_bar.set_xticklabels(labels, fontsize=8)
    ax_bar.set_ylabel("Mean error (px)"); ax_bar.set_title("Error per target  (±1σ)")
    ax_bar.axhline(60,  color="orange", lw=1.2, linestyle="--", label="60px")
    ax_bar.axhline(150, color="red",    lw=1.2, linestyle="--", label="150px")
    ax_bar.legend(fontsize=7)

    # ── Valid frame rate ──────────────────────────────────────────────
    ax_valid = fig.add_subplot(gs[1, 2])
    valid_pct = [100 * r["n_valid"] / max(r["n_frames"], 1) for r in vt]
    ax_valid.bar(range(len(vt)), valid_pct,
                 color=[_col(r["target_idx"]) for r in vt], alpha=0.8)
    ax_valid.set_xticks(range(len(labels))); ax_valid.set_xticklabels(labels, fontsize=8)
    ax_valid.set_ylim(0, 105); ax_valid.set_ylabel("Valid frames (%)")
    ax_valid.set_title("Gaze estimate success rate per target")
    ax_valid.axhline(80, color="orange", lw=1, linestyle="--", label="80%")
    ax_valid.legend(fontsize=7)

    # ── Error vs head_yaw ────────────────────────────────────────────
    ax_yaw = fig.add_subplot(gs[0, 3])
    vf_ok = [r for r in vf if r.get("estimated_px") and r.get("head_yaw") is not None]
    if vf_ok:
        hy  = [r["head_yaw"] for r in vf_ok]
        he  = [r["error_px"] for r in vf_ok]
        hc  = [_col(r["target_idx"]) for r in vf_ok]
        ax_yaw.scatter(hy, he, s=5, alpha=0.35, c=hc)
        z = np.polyfit(hy, he, 1)
        xr = np.linspace(min(hy), max(hy), 100)
        ax_yaw.plot(xr, np.polyval(z, xr), "w--", lw=1.5,
                    label=f"slope {z[0]:+.1f}px/deg")
        ax_yaw.legend(fontsize=7)
    ax_yaw.set_xlabel("Head yaw (deg)"); ax_yaw.set_ylabel("Error (px)")
    ax_yaw.set_title("Error vs head yaw")

    # ── Error vs vergence_deg ────────────────────────────────────────
    ax_verg = fig.add_subplot(gs[1, 3])
    vf_vg = [r for r in vf if r.get("estimated_px") and r.get("vergence_deg") is not None]
    if vf_vg:
        vv  = [r["vergence_deg"] for r in vf_vg]
        ve  = [r["error_px"] for r in vf_vg]
        vc  = [_col(r["target_idx"]) for r in vf_vg]
        ax_verg.scatter(vv, ve, s=5, alpha=0.35, c=vc)
        z = np.polyfit(vv, ve, 1)
        xr = np.linspace(min(vv), max(vv), 100)
        ax_verg.plot(xr, np.polyval(z, xr), "w--", lw=1.5,
                     label=f"slope {z[0]:+.1f}px/deg")
        ax_verg.legend(fontsize=7)
    ax_verg.set_xlabel("Vergence angle (deg)"); ax_verg.set_ylabel("Error (px)")
    ax_verg.set_title("Error vs vergence angle")

    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out.name}")


# ── Console summary ───────────────────────────────────────────────────

def print_summary(by_type: dict):
    summaries = sorted(by_type["corner_summary"], key=lambda r: r["corner_idx"])
    fit       = by_type["fit_result"][0] if by_type["fit_result"] else {}
    reproj    = by_type["reprojection"]
    vt        = by_type["validation_target"]

    print("\n── Calibration ─────────────────────────────────────────────")
    for s in summaries:
        flag = "!" if s["std_3d_mm"] > 20 else " "
        print(f"  {flag} {s['corner_name']:14s}  "
              f"acc={s['n_accepted']:3d}  rej={s['n_rejected']:3d}  "
              f"std={s['std_3d_mm']:5.1f}mm  "
              f"mean={[round(x,1) for x in s['mean_3d']]}")

    if fit:
        print(f"\n  Screen est. : {fit['est_screen_w_mm']:.0f}x{fit['est_screen_h_mm']:.0f}mm"
              f"  ({fit['est_screen_w_mm']/25.4:.1f}\"x{fit['est_screen_h_mm']/25.4:.1f}\")")
        print(f"  mm/px       : u={fit['u_len_mm_per_px']:.3f}  v={fit['v_len_mm_per_px']:.3f}"
              f"  (ratio {fit['v_len_mm_per_px']/max(fit['u_len_mm_per_px'],1e-9):.2f}x, ideal ~1.0)")

    if reproj:
        errs = [r["error_px"] for r in reproj]
        print(f"  Reprojection: mean={np.mean(errs):.1f}px  max={np.max(errs):.1f}px")

    if vt:
        print("\n── Validation ──────────────────────────────────────────────")
        verrs = []
        for r in sorted(vt, key=lambda r: r["target_idx"]):
            flag = "!" if r["error_px"] > 150 else " "
            print(f"  {flag} T{r['target_idx']}  "
                  f"({int(r['target_px'][0]):4d},{int(r['target_px'][1]):4d})  "
                  f"err={r['error_px']:6.1f}px  std={r['std_px']:5.1f}px  "
                  f"n={r['n_valid']}/{r['n_frames']}")
            verrs.append(r["error_px"])
        print(f"\n  Mean={np.mean(verrs):.1f}px  "
              f"Median={np.median(verrs):.1f}px  "
              f"Max={np.max(verrs):.1f}px")

    # Diagnose the left/right asymmetry
    print("\n── Diagnosis ───────────────────────────────────────────────")
    frames = by_type["frame"]
    for ci, name in {0: "TOP-LEFT", 1: "TOP-RIGHT", 2: "BOTTOM-RIGHT", 3: "BOTTOM-LEFT"}.items():
        pts = [r["pt3d"] for r in frames if r["corner_idx"] == ci
               and r.get("accepted") and r.get("pt3d")]
        if pts:
            arr = np.array(pts)
            z_range = arr[:, 2].max() - arr[:, 2].min()
            neg_z   = (arr[:, 2] < 50).sum()
            verg    = [r["vergence_dist_mm"] for r in frames
                       if r["corner_idx"] == ci and r.get("accepted") and r.get("vergence_dist_mm")]
            print(f"  {name:16s}: Z_range={z_range:.0f}mm  "
                  f"neg/shallow_Z={neg_z}  verg_median={np.median(verg):.1f}mm")


# ── Entry point ───────────────────────────────────────────────────────

def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else find_newest_log()
    print(f"Log : {path}")
    records = load_log(path)
    bt = split_by_type(records)
    session = bt["session_start"][0] if bt["session_start"] else {}

    out = path.parent
    stem = path.stem
    print(f"Saving figures to {out}/")

    fig_calib_geometry(bt, out / f"{stem}_1_calib_geometry.png")
    fig_corner_clouds (bt, out / f"{stem}_2_corner_clouds.png")
    fig_validation    (bt, session, out / f"{stem}_3_validation.png")
    print_summary(bt)


if __name__ == "__main__":
    main()
