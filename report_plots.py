"""Report figures for the Overleaf manuscript. Lengths are metres except image axes in millimetres."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from simulate import OUT, POLICIES

ROOT = OUT.parent
INK, MUTED, TEAL, CORAL, BLUE = "#192b3d", "#536677", "#087f76", "#c65334", "#305f9b"
POLICY_COLOR = {"scan": CORAL, "gimbal": BLUE, "mobile": TEAL}
POLICY_NAME = {"scan": "Periodic scan", "gimbal": "Feedback gimbal", "mobile": "Mobile + gimbal"}
BOX_XY = (-1.4, -0.8, 2.8, 2.0)


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.linewidth": 0.6,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _load(case, policy):
    return np.loadtxt(OUT / f"{case}_{policy}.csv", delimiter=",", skiprows=1)


def _save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def geometry():
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.05), sharex=True, sharey=True)
    sketches = (
        ("Fixed camera center", np.array([-6.2, -2.4]), np.array([4.4, 2.15]), False),
        ("Translated camera center", np.array([-6.0, 3.25]), np.array([4.8, 2.45]), True),
    )
    for ax, (title, cam, target, clear) in zip(axes, sketches):
        ax.set_aspect("equal")
        ax.add_patch(Rectangle((-1.15, -0.7), 2.3, 1.5, facecolor="#c5ced6", edgecolor=INK, lw=0.6, zorder=2))
        ax.annotate("obstacle", (0, 0.05), ha="center", va="center", fontsize=8, color=INK, zorder=3)
        ax.plot(*target, "o", color=CORAL, ms=7, zorder=4)
        ax.plot(*cam, "o", color=TEAL, ms=7, zorder=4)
        ax.plot([cam[0], target[0]], [cam[1], target[1]],
                color=TEAL if clear else CORAL, lw=1.6, ls="-" if clear else "--", zorder=1)
        ax.set_title(title, fontsize=10, color=INK, pad=6)
        ax.set_xlim(-8.2, 6.6)
        ax.set_ylim(-4.3, 4.5)
        ax.set_xlabel("x (m)")
        ax.tick_params(length=3)
    axes[0].set_ylabel("y (m)")
    axes[0].text(-6.2, -3.35, "ray blocked", color=CORAL, ha="center", fontsize=8)
    axes[1].text(-0.4, 3.85, "ray clear", color=TEAL, ha="center", fontsize=8)
    fig.tight_layout()
    _save(fig, "geometry.png")


def loop():
    fig, ax = plt.subplots(figsize=(6.7, 2.55))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    boxes = [
        (0.2, 2.45, 2.45, 1.15, "Target motion\n(simulator)"),
        (3.05, 2.45, 2.55, 1.15, "Pinhole, FOV,\nand occlusion"),
        (6.0, 2.45, 2.35, 1.15, "EKF update\nor predict"),
        (8.75, 2.45, 2.85, 1.15, "Score velocities,\nthen slew"),
        (3.15, 0.35, 3.15, 1.05, "Camera pose"),
    ]
    for x, y, w, h, text in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    facecolor="#e7f2f1", edgecolor=TEAL, lw=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color=INK)
    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=0.9, color=INK,
                                     connectionstyle="arc3,rad=0"))
    arrow((2.65, 3.02), (3.05, 3.02))
    arrow((5.6, 3.02), (6.0, 3.02))
    arrow((8.35, 3.02), (8.75, 3.02))
    ax.add_patch(FancyArrowPatch((10.15, 2.45), (6.05, 1.4), arrowstyle="-|>", mutation_scale=11,
                                 lw=0.9, color=INK, connectionstyle="arc3,rad=0.12"))
    ax.add_patch(FancyArrowPatch((4.3, 1.4), (4.3, 2.45), arrowstyle="-|>", mutation_scale=11,
                                 lw=0.9, color=INK))
    ax.text(6.0, 3.9, "Ground truth enters the sensor simulator and the logged error only",
            ha="center", fontsize=8, color=MUTED)
    _save(fig, "loop.png")


def _shade_gimbal(ax, case):
    if case == "box":
        ax.axvspan(18.6, 31.0, color=CORAL, alpha=0.12, lw=0)
    elif case == "turn":
        ax.axvspan(21.8, 31.0, color=CORAL, alpha=0.12, lw=0)


def error_cases():
    fig, axes = plt.subplots(3, 1, figsize=(6.7, 6.15), sharex=True)
    titles = {"clear": "Clear ground", "box": "Straight path behind the box", "turn": "Turning path behind the box"}
    for ax, case in zip(axes, ("clear", "box", "turn")):
        _shade_gimbal(ax, case)
        for policy in POLICIES:
            rows = _load(case, policy)
            ax.plot(rows[:, 0], rows[:, 12], color=POLICY_COLOR[policy], lw=1.35, label=POLICY_NAME[policy])
        ax.set_ylabel("Error (m)")
        ax.set_title(titles[case], loc="left", fontsize=10, color=INK)
        ax.set_xlim(0, 31)
        ax.tick_params(length=3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.52, 1.02))
    axes[2].set_xlabel("Time (s)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, "errors_cases.png")


def uncertainty():
    fig, ax = plt.subplots(figsize=(6.7, 3.15))
    ax.axvspan(21.8, 31.0, color=CORAL, alpha=0.12, lw=0)
    for policy in POLICIES:
        rows = _load("turn", policy)
        ax.plot(rows[:, 0], rows[:, 13], color=POLICY_COLOR[policy], lw=1.45, label=POLICY_NAME[policy])
    ax.set_xlim(0, 31)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"Planar $1\sigma$ bound (m)")
    ax.set_title("Turning trial, seed 0", loc="left", fontsize=10)
    ax.legend(frameon=False, loc="upper left")
    ax.tick_params(length=3)
    fig.tight_layout()
    _save(fig, "uncertainty.png")


def image_plane():
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.25))
    panels = (
        ("clear", "scan", "Clear ground, periodic scan", "Samples outside the rectangle are dropped"),
        ("turn", "gimbal", "Turning path, fixed gimbal", "Later outage occurs while the image is centered"),
    )
    for ax, (case, policy, title, note) in zip(axes, panels):
        rows = _load(case, policy)
        visible = rows[:, 9].astype(bool)
        ax.add_patch(Rectangle((-18, -12), 36, 24, fill=False, edgecolor=INK, lw=1.0))
        ax.plot(rows[visible, 10] * 1000, rows[visible, 11] * 1000, ".", color=POLICY_COLOR[policy], ms=3.5)
        ax.set_aspect("equal")
        ax.set_xlim(-24, 24)
        ax.set_ylim(-16, 16)
        ax.set_xlabel("u (mm)")
        ax.set_title(title + "\n" + note, fontsize=8.6)
        ax.tick_params(length=3)
    axes[0].set_ylabel("v (mm)")
    fig.tight_layout()
    _save(fig, "image_plane.png")


def scene(k=120):
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 3.15), sharex=True, sharey=True)
    loaded = [_load("turn", policy) for policy in POLICIES]
    for ax, rows, policy in zip(axes, loaded, POLICIES):
        ax.set_aspect("equal")
        row = rows[k]
        ax.add_patch(Rectangle(BOX_XY[:2], BOX_XY[2], BOX_XY[3], facecolor="#c5ced6", edgecolor=INK, lw=0.5, zorder=2))
        ax.plot(rows[:k + 1, 1], rows[:k + 1, 2], color="#e0b2a4", lw=1.2, zorder=1)
        ax.plot(rows[:k + 1, 5], rows[:k + 1, 6], color="#8fc4ba", lw=1.2, zorder=1)
        visible = bool(row[9])
        ax.plot([row[5], row[1]], [row[6], row[2]], color=TEAL if visible else CORAL,
                lw=1.15, ls="-" if visible else "--", zorder=3)
        heading = row[7]
        ax.plot([row[5], row[5] + 1.15 * np.sin(heading)],
                [row[6], row[6] + 1.15 * np.cos(heading)], color=TEAL, lw=1.8, zorder=4)
        ax.plot(row[5], row[6], "o", color=TEAL, ms=5, zorder=5)
        ax.plot(row[1], row[2], "o", color=CORAL, ms=5, zorder=5)
        ax.plot(row[3], row[4], "x", color=BLUE, ms=6, mew=1.4, zorder=5)
        ax.set_title(POLICY_NAME[policy], fontsize=9.5)
        ax.set_xlim(-11.5, 9.5)
        ax.set_ylim(-6.2, 7.6)
        ax.tick_params(length=2, labelsize=7.5)
        ax.set_xlabel("x (m)", fontsize=8)
    axes[0].set_ylabel("y (m)", fontsize=8)
    fig.tight_layout()
    _save(fig, "scene.png")


def build():
    _style()
    geometry()
    loop()
    error_cases()
    uncertainty()
    image_plane()
    scene()


if __name__ == "__main__":
    build()
