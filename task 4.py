"""
BPhO Computational Challenge 2026 - Task #4: Photoelectric Effect
==================================================================
Plots photoelectron stopping voltage vs frequency/wavelength for various metals.
Gold-level: Interactive matplotlib app with animated photon stream.

Physics:
  eV_stop = h*f - phi
  => V_stop = (h/e)*f - phi/e

where phi is the work function of the metal (in eV, convert to Joules).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
from matplotlib.widgets import Slider, RadioButtons

# ── Physical constants ─────────────────────────────────────────────────────────
h = 6.62607015e-34    # J·s
c = 2.99792458e8      # m/s
e = 1.602176634e-19   # C (elementary charge)
eV = e                # 1 eV in Joules

# ── Work functions in eV ───────────────────────────────────────────────────────
METALS = {
    'Caesium (Cs)':   2.10,
    'Potassium (K)':  2.30,
    'Sodium (Na)':    2.75,
    'Zinc (Zn)':      4.30,
    'Aluminium (Al)': 4.08,
    'Copper (Cu)':    4.70,
    'Silver (Ag)':    4.73,
    'Gold (Au)':      5.10,
    'Platinum (Pt)':  5.65,
}

def threshold_freq(phi_eV):
    """Minimum frequency for emission: f0 = phi/h."""
    return (phi_eV * eV) / h

def threshold_wavelength(phi_eV):
    """Maximum (in-vacuum) wavelength for emission: lam0 = hc/phi."""
    return h * c / (phi_eV * eV)

def stopping_voltage(f, phi_eV):
    """V_stop(f) = (h/e)*f - phi/e.  Returns 0 below threshold."""
    V = (h / e) * f - phi_eV
    return np.maximum(V, 0)

# ── Figure 1: V_stop vs frequency ─────────────────────────────────────────────
def plot_vstop_vs_freq():
    f_max = 3.0e15  # Hz
    f_arr = np.linspace(0, f_max, 2000)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.patch.set_facecolor('#060a14')
    for ax in axes:
        ax.set_facecolor('#060a14')
        ax.tick_params(colors='white')
        for sp in ax.spines.values(): sp.set_edgecolor('#2a2a40')

    ax1, ax2 = axes
    cmap = plt.cm.rainbow
    n = len(METALS)

    for i, (name, phi) in enumerate(METALS.items()):
        col = cmap(i / (n - 1))
        V = stopping_voltage(f_arr, phi)
        lam_arr = np.where(f_arr > 0, c / f_arr, np.inf) * 1e9  # nm

        # vs frequency
        ax1.plot(f_arr * 1e-14, V, color=col, lw=1.8, label=f'{name}  φ={phi} eV')
        f0 = threshold_freq(phi)
        ax1.plot(f0 * 1e-14, 0, 'o', color=col, ms=4, zorder=5)

        # vs wavelength (only where above threshold)
        lam_thresh = threshold_wavelength(phi) * 1e9
        mask = (lam_arr < lam_thresh) & (lam_arr > 50)
        ax2.plot(lam_arr[mask], V[mask], color=col, lw=1.8)

    # Gradient h/e annotation
    slope = h / e
    f_ref = np.array([1e14, 3e15])
    phi_ref = list(METALS.values())[0]
    ax1.plot(f_ref * 1e-14, stopping_voltage(f_ref, phi_ref),
             'w--', lw=1, alpha=0.4)
    ax1.text(0.55, 0.85, f'Gradient = h/e = {slope:.3e} V·s',
             transform=ax1.transAxes, color='white', fontsize=9, alpha=0.8)

    # Visible light region
    ax2.axvspan(380, 750, alpha=0.07, color='white')
    ax2.set_xlim(50, 600)

    ax1.set_xlabel('Frequency f (×10¹⁴ Hz)', color='white', fontsize=11)
    ax1.set_ylabel('Stopping Voltage V_stop (V)', color='white', fontsize=11)
    ax1.set_title('V_stop vs Frequency', color='white', fontsize=13)
    ax1.legend(facecolor='#0d0d20', edgecolor='#444', labelcolor='white', fontsize=7.5,
               loc='upper left')

    ax2.set_xlabel('Wavelength λ (nm)', color='white', fontsize=11)
    ax2.set_ylabel('Stopping Voltage V_stop (V)', color='white', fontsize=11)
    ax2.set_title('V_stop vs Wavelength', color='white', fontsize=13)

    plt.suptitle('Task #4 — Photoelectric Effect', color='white', fontsize=14)
    plt.tight_layout()
    plt.savefig('task4_photoelectric.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task4_photoelectric.png")
    plt.show()

# ── Interactive slider app ─────────────────────────────────────────────────────
def interactive_app():
    """Slider for frequency; shows stopping voltage and whether emission occurs."""
    fig, ax = plt.subplots(figsize=(9, 6))
    plt.subplots_adjust(left=0.1, bottom=0.35)
    fig.patch.set_facecolor('#060a14')
    ax.set_facecolor('#060a14')

    METAL = 'Zinc (Zn)'
    phi   = METALS[METAL]

    f_arr = np.linspace(1e13, 3e15, 2000)
    V_arr = stopping_voltage(f_arr, phi)

    line, = ax.plot(f_arr * 1e-14, V_arr, color='#f72585', lw=2)
    vline = ax.axvline(threshold_freq(phi) * 1e-14, color='cyan', ls='--', lw=1, alpha=0.7)
    dot,  = ax.plot([threshold_freq(phi) * 1e-14], [0], 'yo', ms=10, zorder=6)
    info  = ax.text(0.55, 0.85, '', transform=ax.transAxes, color='white', fontsize=11)

    ax.set_xlabel('Frequency f (×10¹⁴ Hz)', color='white', fontsize=11)
    ax.set_ylabel('V_stop (V)', color='white', fontsize=11)
    ax.set_title(f'Photoelectric Effect: {METAL}  φ = {phi} eV', color='white')
    ax.tick_params(colors='white')
    for sp in ax.spines.values(): sp.set_edgecolor('#333')

    # Frequency slider
    ax_freq = plt.axes([0.15, 0.20, 0.7, 0.04], facecolor='#1a1a2e')
    s_freq  = Slider(ax_freq, 'f (×10¹⁴ Hz)', 0.5, 30, valinit=10, color='#f72585')
    s_freq.label.set_color('white'); s_freq.valtext.set_color('white')

    def update(val):
        f_cur = s_freq.val * 1e14
        V_cur = stopping_voltage(f_cur, phi)
        dot.set_data([s_freq.val], [V_cur])
        lam_nm = c / f_cur * 1e9
        if V_cur > 0:
            msg = f'f = {f_cur:.2e} Hz\nλ = {lam_nm:.0f} nm\nV_stop = {V_cur:.3f} V  ✓ emission'
            dot.set_color('lime')
        else:
            msg = f'f = {f_cur:.2e} Hz\nλ = {lam_nm:.0f} nm\nNo emission ✗'
            dot.set_color('red')
        info.set_text(msg)
        fig.canvas.draw_idle()

    s_freq.on_changed(update)
    update(None)
    plt.show()

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Task #4: Photoelectric Effect ===")
    plot_vstop_vs_freq()

    # Print threshold values table
    print(f"\n{'Metal':<20} {'φ (eV)':>8} {'f₀ (×10¹⁴ Hz)':>16} {'λ_max (nm)':>12}")
    print("-" * 60)
    for name, phi in METALS.items():
        f0  = threshold_freq(phi)
        l0  = threshold_wavelength(phi) * 1e9
        print(f"{name:<20} {phi:>8.2f} {f0*1e-14:>16.3f} {l0:>12.1f}")

    # interactive_app()  # Uncomment for slider GUI
    print("Done.")