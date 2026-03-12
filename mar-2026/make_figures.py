"""Generate figures for the Planetary Parade blog post."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches


def tower_geometry():
    """Show the tower's expanded viewing cap on a cross-section of the sphere."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    ax.set_aspect('equal')
    ax.set_xlim(-1.65, 1.65)
    ax.set_ylim(-1.65, 1.65)
    ax.axis('off')

    R = 1.0

    # Draw the sphere (circle)
    theta = np.linspace(0, 2 * np.pi, 300)
    ax.plot(R * np.cos(theta), R * np.sin(theta), 'k-', lw=2)

    # Friend's position at the top
    friend_angle = np.pi / 2  # top of sphere
    fx, fy = R * np.cos(friend_angle), R * np.sin(friend_angle)

    # Zenith direction (outward normal)
    zenith = np.array([np.cos(friend_angle), np.sin(friend_angle)])

    # --- Original hemisphere (horizon line) ---
    # Horizon is perpendicular to zenith through the friend's position
    # On the cross-section, the horizon is a horizontal line through the center
    # (for a point at the top, the horizon plane passes through the center)
    horizon_perp = np.array([-zenith[1], zenith[0]])

    # Draw horizon line (tangent plane seen edge-on = line through center perp to zenith)
    h_len = 1.4
    ax.plot([-h_len * horizon_perp[0], h_len * horizon_perp[0]],
            [-h_len * horizon_perp[1], h_len * horizon_perp[1]],
            'k--', lw=1, alpha=0.4)
    ax.text(h_len * horizon_perp[0] + 0.08, 0.06, 'horizon', fontsize=9,
            color='gray', ha='left', va='bottom')

    # --- Shade the visible hemisphere (above horizon) ---
    # Upper semicircle of celestial sphere (unit circle centered at origin)
    cs_r = 1.45  # celestial sphere radius for drawing
    theta_hemi = np.linspace(0, np.pi, 200)
    xs_hemi = cs_r * np.cos(theta_hemi)
    ys_hemi = cs_r * np.sin(theta_hemi)

    # --- Expanded cap ---
    eps = 0.28  # exaggerated for visibility
    theta_cap = np.linspace(-eps, np.pi + eps, 200)
    xs_cap = cs_r * np.cos(theta_cap)
    ys_cap = cs_r * np.sin(theta_cap)

    # Shade the expanded region (the extra strip)
    # Fill between the hemisphere boundary and the expanded cap boundary
    # Left strip
    strip_theta_left = np.linspace(np.pi, np.pi + eps, 50)
    strip_theta_right = np.linspace(-eps, 0, 50)
    strip_theta_top = np.linspace(0, np.pi, 100)

    # Full expanded cap fill (light)
    cap_fill_theta = np.linspace(-eps, np.pi + eps, 200)
    cap_xs = np.concatenate([[0], cs_r * np.cos(cap_fill_theta), [0]])
    cap_ys = np.concatenate([[0], cs_r * np.sin(cap_fill_theta), [0]])
    ax.fill(cap_xs, cap_ys, alpha=0.08, color='#2196F3')

    # Original hemisphere fill (slightly darker)
    hemi_fill_theta = np.linspace(0, np.pi, 200)
    hemi_xs = np.concatenate([[0], cs_r * np.cos(hemi_fill_theta), [0]])
    hemi_ys = np.concatenate([[0], cs_r * np.sin(hemi_fill_theta), [0]])
    ax.fill(hemi_xs, hemi_ys, alpha=0.10, color='#4CAF50')

    # Draw the expanded cap boundary
    ax.plot(xs_cap, ys_cap, '-', color='#2196F3', lw=2, alpha=0.8)

    # Draw the hemisphere boundary
    ax.plot(xs_hemi, ys_hemi, '-', color='#4CAF50', lw=2, alpha=0.8)

    # --- Friend's position ---
    ax.plot(fx, fy, 'ko', ms=8, zorder=5)
    ax.annotate('friend', (fx, fy), (fx - 0.35, fy + 0.15),
                fontsize=11, fontweight='bold', ha='center')

    # --- Nearby surface point (tilted) ---
    tilt_angle = friend_angle - eps * 1.8
    tx, ty = R * np.cos(tilt_angle), R * np.sin(tilt_angle)
    ax.plot(tx, ty, 's', color='#FF9800', ms=7, zorder=5)
    ax.annotate('nearby\npoint', (tx, ty), (tx + 0.28, ty + 0.12),
                fontsize=9, color='#FF9800', ha='left', va='bottom')

    # --- Draw the geodesic distance r ---
    arc_angles = np.linspace(tilt_angle, friend_angle, 30)
    arc_x = 1.06 * R * np.cos(arc_angles)
    arc_y = 1.06 * R * np.sin(arc_angles)
    ax.plot(arc_x, arc_y, '-', color='#FF9800', lw=2)
    mid_a = (tilt_angle + friend_angle) / 2
    ax.text(1.14 * np.cos(mid_a), 1.14 * np.sin(mid_a), 'r',
            fontsize=12, color='#FF9800', ha='center', va='center',
            fontweight='bold', fontstyle='italic')

    # --- Angle labels ---
    # epsilon angle below horizon
    angle_r = 0.6
    eps_arc_angles = np.linspace(-eps, 0, 30)
    eps_arc_x = angle_r * np.cos(eps_arc_angles)
    eps_arc_y = angle_r * np.sin(eps_arc_angles)
    ax.plot(eps_arc_x, eps_arc_y, '-', color='#2196F3', lw=1.5)
    ax.text(angle_r * np.cos(-eps / 2) + 0.08,
            angle_r * np.sin(-eps / 2) - 0.06,
            r'$\varepsilon$', fontsize=14, color='#2196F3',
            ha='left', va='top')

    # --- Labels for regions ---
    ax.text(0, 0.9 * cs_r, "friend's\nhemisphere",
            fontsize=10, ha='center', va='center', color='#388E3C',
            fontstyle='italic')
    ax.text(-1.05, -0.25, 'tower\nextension',
            fontsize=9, ha='center', va='center', color='#1976D2',
            fontstyle='italic')

    # --- Legend ---
    legend_elements = [
        Line2D([0], [0], color='#4CAF50', lw=2,
               label=r'hemisphere (half-angle $\pi/2$)'),
        Line2D([0], [0], color='#2196F3', lw=2,
               label=r'tower cap (half-angle $\pi/2 + \varepsilon$)'),
    ]
    ax.legend(handles=legend_elements, loc='lower center',
              fontsize=9, framealpha=0.9)

    # Planet markers scattered in the visible region
    rng = np.random.default_rng(17)
    planet_colors = ['#E91E63', '#9C27B0', '#FF5722', '#009688', '#795548', '#607D8B']
    planet_angles = [0.35, 0.75, 1.15, 1.65, 2.05, 2.65]
    planet_radii = [1.3, 1.38, 1.42, 1.35, 1.28, 1.4]
    for i, (pa, pr) in enumerate(zip(planet_angles, planet_radii)):
        px, py = pr * np.cos(pa), pr * np.sin(pa)
        ax.plot(px, py, '*', color=planet_colors[i], ms=12, zorder=5,
                markeredgecolor='k', markeredgewidth=0.3)

    ax.set_title("Tower Viewing Geometry (cross-section)",
                 fontsize=13, fontweight='bold', pad=15)

    plt.tight_layout()
    plt.savefig('E:/work/projects/jane-street/mar-2026/tower-geometry.png',
                dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print("Saved tower-geometry.png")


def wendel_coincidence():
    """Plot P(n points on S^2 in some hemisphere) vs n, highlighting n=6."""
    from math import comb

    ns = list(range(1, 16))
    ps = []
    for n in ns:
        p = 2 ** (1 - n) * sum(comb(n - 1, k) for k in range(3))
        ps.append(p)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ns, ps, 'o-', color='#455A64', ms=6, lw=1.5, zorder=3)

    # Highlight n=6
    ax.plot(6, 0.5, 'o', color='#E91E63', ms=14, zorder=4,
            markeredgecolor='k', markeredgewidth=1.5)
    ax.annotate('n = 6: exactly 1/2',
                (6, 0.5), (8, 0.62),
                fontsize=11, fontweight='bold', color='#E91E63',
                arrowprops=dict(arrowstyle='->', color='#E91E63', lw=1.5),
                ha='left')

    # Reference line at 1/2
    ax.axhline(0.5, color='gray', ls=':', lw=1, alpha=0.5)

    ax.set_xlabel('n (number of random points on S²)', fontsize=11)
    ax.set_ylabel('P(all in some hemisphere)', fontsize=11)
    ax.set_title("Wendel's Formula on S²", fontsize=13, fontweight='bold')
    ax.set_ylim(-0.02, 1.05)
    ax.set_xticks(ns)
    ax.grid(True, alpha=0.2)

    # Annotate a few values
    for n, p in [(1, 1.0), (2, 1.0), (3, 0.75), (7, 11/32)]:
        if n != 6:
            from fractions import Fraction
            f = Fraction(p).limit_denominator(100)
            ax.annotate(f'{f}', (n, p), (n, p + 0.04),
                        fontsize=8, ha='center', color='#666')

    plt.tight_layout()
    plt.savefig('E:/work/projects/jane-street/mar-2026/wendel-plot.png',
                dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print("Saved wendel-plot.png")


if __name__ == "__main__":
    tower_geometry()
    wendel_coincidence()
    print("Done.")
