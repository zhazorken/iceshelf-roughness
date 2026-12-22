"""Schematic panel (a) of Fig. 3: a recess in the ice base before (dashed) and after (solid) an interval of melt.
Every surface element moves along its normal by its own melt: m0 on flat ice, mf on the faces. Left: mf = 3 m0, so
faces retreat sideways faster than flat ice melts upward and the recess widens. Right: mf = m0, so the recess moves up
and barely changes shape. Displacements are exact for the drawn slope (45 deg); not to scale with the runs."""
import numpy as np

ICE, SEA, LOST = "#e9f2f7", "#c9e1e6", "#f6d9b8"
M0, TH, HW = 0.26, np.deg2rad(45), 0.55        # flat-ice melt, face slope, half-width of the roof (recess depth = 1)
XL, YB, YT = 3.6, -0.45, 1.85


def recess(mf, m0):
    """Base (x, y) of a symmetric recess of depth 1 after normal retreat mf on the faces and m0 on flat ice."""
    f = lambda y: HW + 1 / np.tan(TH) + (mf / np.cos(TH) - y) / np.tan(TH)     # right-hand face
    a, b = f(m0), f(1 + m0)
    return np.array([-XL, -a, -b, b, a, XL]), np.array([m0, m0, 1 + m0, 1 + m0, m0, m0])


def draw(ax, mf, title, color, face_label, INK):
    x0, y0 = recess(0, 0); x1, y1 = recess(mf, M0); xx = np.linspace(-XL, XL, 1441)
    b0, b1 = np.interp(xx, x0, y0), np.interp(xx, x1, y1)
    ax.fill_between(xx, YB, b0, color=SEA, lw=0); ax.fill_between(xx, b0, b1, color=LOST, lw=0)
    ax.fill_between(xx, b1, YT, color=ICE, lw=0)
    ax.plot(x0, y0, ls=(0, (3, 2)), color="#6b6b6b", lw=0.9); ax.plot(x1, y1, color=INK, lw=1.3)
    arr = dict(arrowstyle="-|>", lw=1.0, color=color, shrinkA=0, shrinkB=0, mutation_scale=6)
    for s in (-1, 1):
        xm = s * (HW + 0.5 / np.tan(TH))
        ax.annotate("", xy=(xm + s * mf * np.sin(TH), 0.5 + mf * np.cos(TH)), xytext=(xm, 0.5), arrowprops=arr)
        ax.annotate("", xy=(s * 2.95, M0), xytext=(s * 2.95, 0), arrowprops=arr)
    ax.annotate("", xy=(0, 1 + M0), xytext=(0, 1), arrowprops=arr)
    ax.text(-XL + 0.08, YT - 0.1, "ice", fontsize=6, color=INK, va="top")
    ax.text(0, 0.05, "ocean", fontsize=6, color=INK, ha="center", va="center")
    ax.text(2.95, -0.08, "flat ice", fontsize=6, color=INK, ha="center", va="top")
    ax.text(XL - 0.08, YT - 0.1, face_label, fontsize=6, color=INK, ha="right", va="top", linespacing=1.1)
    ax.set_xlim(-XL, XL); ax.set_ylim(YB, YT); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.set_title(title, fontsize=6.8, fontweight="semibold", color=INK, loc="left", pad=3)


def panel(fig, rect_l, rect_r, INK):
    al, ar = fig.add_axes(rect_l), fig.add_axes(rect_r)
    draw(al, 3 * M0, "Slopes melt faster than flat ice: recess widens", "#b4441f", "face retreats\nsideways", INK)
    draw(ar, M0, "Same melt at every slope: recess barely widens", "#1f5f99", "face melts at the\nflat-ice rate", INK)
    return al, ar
