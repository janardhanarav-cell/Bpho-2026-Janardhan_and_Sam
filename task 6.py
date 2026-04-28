"""
BPhO Computational Challenge 2026 - Task #6: Electron Diffraction
==================================================================
Models electron diffraction rings on a phosphor screen.
Accelerating voltage V (1kV to 5kV), graphite layer spacings.

Physics:
  de Broglie: λ = h / p = h / sqrt(2meV)
  Bragg:      2d sin(θ) = nλ  →  sin(θ) = λ/(2d)
  Ring radius: x = r * sin(2φ)  where r = 65mm (tube radius)
  Verification: 1/√V vs sin(½φ) should be linear

Graphite spacings: d1 = 0.123 nm, d2 = 0.213 nm
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from matplotlib.widgets import Slider

# ── Constants ──────────────────────────────────────────────────────────────────
h  = 6.62607015e-34   # J·s
m_e = 9.10938e-31     # kg
e  = 1.602176634e-19  # C
r_tube = 65e-3        # m  (spherical glass tube radius)

D1 = 0.123e-9   # m  (graphite layer spacing 1)
D2 = 0.213e-9   # m  (graphite layer spacing 2)

# ── de Broglie wavelength ──────────────────────────────────────────────────────
def de_broglie(V_volts):
    """Electron de Broglie wavelength (non-relativistic)."""
    return h / np.sqrt(2 * m_e * e * V_volts)

# ── Diffraction angle (1st order Bragg) ───────────────────────────────────────
def bragg_angle(lam, d):
    """Half-angle of diffraction cone: sin(φ) = λ/(2d)."""
    sin_phi = lam / (2 * d)
    if np.any(np.abs(sin_phi) > 1):
        return None
    return np.arcsin(sin_phi)

# ── Ring radius on screen ──────────────────────────────────────────────────────
def ring_radius(V, d):
    """x = r * sin(2φ) in metres."""
    lam = de_broglie(V)
    phi = bragg_angle(lam, d)
    if phi is None:
        return None
    return r_tube * np.sin(2 * phi)

# ── Figure 1: Diffraction pattern image ───────────────────────────────────────
def plot_diffraction_pattern(V=3000):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.patch.set_facecolor('#050508')

    ax_screen, ax_graph = axes
    ax_screen.set_facecolor('black')
    ax_screen.set_aspect('equal')
    ax_screen.set_xlim(-80, 80)
    ax_screen.set_ylim(-80, 80)
    ax_screen.set_xticks([]); ax_screen.set_yticks([])
    ax_screen.set_title(f'Electron Diffraction Pattern\nV = {V} V', color='white', fontsize=12)

    lam = de_broglie(V)

    # Green phosphor glow background
    from matplotlib.colors import LinearSegmentedColormap
    theta_arr = np.linspace(0, 2 * np.pi, 360)

    for d, col, lbl in [(D1, '#00ff66', f'd₁={D1*1e9:.3f} nm'),
                         (D2, '#00ccff', f'd₂={D2*1e9:.3f} nm')]:
        x_r = ring_radius(V, d)
        if x_r is None:
            continue
        r_mm = x_r * 1e3  # convert to mm for plotting
        ax_screen.plot(r_mm * np.cos(theta_arr),
                       r_mm * np.sin(theta_arr),
                       color=col, lw=2, label=lbl, alpha=0.9)
        # Glow effect (wider, transparent)
        for width, alpha in [(5, 0.15), (3, 0.25), (1.5, 0.6)]:
            ax_screen.plot(r_mm * np.cos(theta_arr),
                           r_mm * np.sin(theta_arr),
                           color=col, lw=width, alpha=alpha)

    # Central bright spot
    central_glow = plt.Circle((0, 0), 4, color='white', alpha=0.8)
    ax_screen.add_patch(central_glow)
    for r_g, al in [(8, 0.3), (12, 0.1)]:
        ax_screen.add_patch(plt.Circle((0, 0), r_g, color='white', alpha=al, fill=True))

    ax_screen.legend(facecolor='black', edgecolor='#333', labelcolor='white',
                     fontsize=9, loc='lower right')

    # ── Verification graph: 1/√V vs sin(½φ) ──────────────────────────────────
    ax_graph.set_facecolor('#090910')
    ax_graph.tick_params(colors='white')
    for sp in ax_graph.spines.values(): sp.set_edgecolor('#333')

    V_arr = np.linspace(1000, 5000, 200)
    lam_arr = de_broglie(V_arr)

    for d, col, lbl in [(D1, '#00ff66', f'd₁ = {D1*1e9:.3f} nm'),
                         (D2, '#00ccff', f'd₂ = {D2*1e9:.3f} nm')]:
        sin_half_phi = lam_arr / (2 * d)
        mask = sin_half_phi <= 1
        inv_sqrtV = 1 / np.sqrt(V_arr[mask])
        ax_graph.plot(sin_half_phi[mask], inv_sqrtV,
                      color=col, lw=2, label=lbl)

        # Gradient annotation: slope = 2d * sqrt(2me) / h
        m_slope = 2 * d * np.sqrt(2 * m_e * e) / h
        ax_graph.text(0.05, 0.9 - list([D1, D2]).index(d) * 0.12,
                      f'slope = {m_slope:.2e}  (= 2d√(2me)/h)',
                      transform=ax_graph.transAxes, color=col, fontsize=8)

    ax_graph.set_xlabel('sin(½φ)', color='white', fontsize=11)
    ax_graph.set_ylabel('1/√V  (V⁻½)', color='white', fontsize=11)
    ax_graph.set_title('Verification: 1/√V vs sin(½φ) — should be linear',
                       color='white', fontsize=11)
    ax_graph.legend(facecolor='#0d0d20', edgecolor='#444', labelcolor='white')

    plt.suptitle(f'Task #6 — Electron Diffraction  (λ = {lam*1e12:.3f} pm at {V} V)',
                 color='white', fontsize=13)
    plt.tight_layout()
    plt.savefig('task6_diffraction.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task6_diffraction.png")
    plt.show()

# ── Figure 2: Ring radius vs voltage ──────────────────────────────────────────
def plot_radius_vs_voltage():
    V_arr = np.linspace(1000, 5000, 500)
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('#050508')
    ax.set_facecolor('#090910')

    for d, col, lbl in [(D1, '#00ff66', f'd₁ = {D1*1e9:.3f} nm'),
                         (D2, '#00ccff', f'd₂ = {D2*1e9:.3f} nm')]:
        radii = np.array([ring_radius(V, d) for V in V_arr]) * 1e3  # mm
        ax.plot(V_arr, radii, color=col, lw=2, label=lbl)

    ax.set_xlabel('Accelerating Voltage V (V)', color='white', fontsize=11)
    ax.set_ylabel('Ring Radius x (mm)', color='white', fontsize=11)
    ax.set_title('Diffraction Ring Radius vs Voltage', color='white', fontsize=12)
    ax.tick_params(colors='white')
    for sp in ax.spines.values(): sp.set_edgecolor('#333')
    ax.legend(facecolor='#0d0d20', edgecolor='#444', labelcolor='white')

    plt.tight_layout()
    plt.savefig('task6_radius_vs_voltage.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task6_radius_vs_voltage.png")
    plt.show()

# ── Print table ────────────────────────────────────────────────────────────────
def print_table():
    print(f"\n{'V (kV)':>8} {'λ (pm)':>10} {'x₁ (mm)':>10} {'x₂ (mm)':>10}")
    print("-" * 42)
    for V in [1000, 1500, 2000, 2500, 3000, 4000, 5000]:
        lam = de_broglie(V) * 1e12
        x1  = ring_radius(V, D1)
        x2  = ring_radius(V, D2)
        x1s = f"{x1*1e3:.2f}" if x1 else "N/A"
        x2s = f"{x2*1e3:.2f}" if x2 else "N/A"
        print(f"{V/1000:>8.1f} {lam:>10.3f} {x1s:>10} {x2s:>10}")

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Task #6: Electron Diffraction ===")
    plot_diffraction_pattern(V=3000)
    plot_radius_vs_voltage()
    print_table()
    print("Done.")