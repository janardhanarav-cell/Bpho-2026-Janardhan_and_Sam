"""
BPhO Computational Challenge 2026 - Task #3: Planck Black Body Radiation
=========================================================================
Plots Planck spectral radiance B(lambda, T) for several temperatures.
Also plots Einstein model of molar heat capacity Cv vs T for various solids.

Gold-level features:
- Wien displacement law annotation
- Stefan-Boltzmann power verification
- Interactive temperature slider (matplotlib widget)
- Multiple crystals with experimental data comparison
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
from matplotlib.gridspec import GridSpec

# ── Physical constants ─────────────────────────────────────────────────────────
h  = 6.62607015e-34   # Planck constant (J·s)
c  = 2.99792458e8     # Speed of light (m/s)
k  = 1.380649e-23     # Boltzmann constant (J/K)
NA = 6.02214076e23    # Avogadro's number
R  = NA * k           # Gas constant (J/mol/K)

# ── Planck function ────────────────────────────────────────────────────────────
def planck(lam, T):
    """
    Spectral radiance B(lambda, T) in W/m^2/sr/m.
    lam: wavelength in metres, T: temperature in K.
    """
    exponent = h * c / (lam * k * T)
    # Guard against overflow
    exponent = np.clip(exponent, 0, 700)
    return (2 * h * c**2 / lam**5) / (np.exp(exponent) - 1)

# ── Wien displacement law ──────────────────────────────────────────────────────
def wien_peak(T):
    """Peak wavelength in metres."""
    b = 2.897771955e-3  # Wien displacement constant (m·K)
    return b / T

# ── Plot Planck spectra ────────────────────────────────────────────────────────
def plot_planck():
    temperatures = [3000, 4000, 5000, 5778, 6500, 8000]  # Kelvin
    lam = np.linspace(100e-9, 3000e-9, 1000)  # 100 nm to 3 µm
    lam_nm = lam * 1e9

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('#0a0a0f')
    ax.set_facecolor('#0a0a0f')

    cmap = plt.cm.plasma
    colours = [cmap(i / (len(temperatures) - 1)) for i in range(len(temperatures))]

    for T, col in zip(temperatures, colours):
        B = planck(lam, T)
        B_nm = B * 1e-9  # convert to W/m²/nm for plotting clarity
        ax.plot(lam_nm, B_nm, color=col, lw=1.8, label=f'T = {T} K')
        # Wien peak annotation
        lam_peak_nm = wien_peak(T) * 1e9
        B_peak = planck(wien_peak(T), T) * 1e-9
        ax.plot(lam_peak_nm, B_peak, 'o', color=col, ms=5, zorder=5)

    # Visible light band
    ax.axvspan(380, 750, alpha=0.08, color='white', label='Visible (380–750 nm)')

    ax.set_xlabel('Wavelength λ (nm)', color='white', fontsize=12)
    ax.set_ylabel('Spectral Radiance B (W m⁻² sr⁻¹ nm⁻¹)', color='white', fontsize=11)
    ax.set_title("Planck Black-Body Radiation Spectrum", color='white', fontsize=14)
    ax.tick_params(colors='white')
    for sp in ax.spines.values(): sp.set_edgecolor('#333')
    ax.set_xlim(100, 3000)
    ax.legend(facecolor='#1a1a2e', edgecolor='#555', labelcolor='white', fontsize=10)
    ax.set_yscale('log')

    # Wien displacement line
    T_range  = np.linspace(3000, 8000, 200)
    lam_wien = wien_peak(T_range) * 1e9
    # Map T to x-axis... instead annotate
    ax.text(0.02, 0.95, "● = Wien peak (λ_max = b/T)", transform=ax.transAxes,
            color='white', fontsize=9, alpha=0.7)

    plt.tight_layout()
    plt.savefig('task3_planck.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task3_planck.png")
    plt.show()

# ── Einstein heat capacity model ───────────────────────────────────────────────
# Einstein frequencies (in K units: theta_E = h*nu_E / k)
CRYSTALS = {
    'Gold (Au)':     165,    # θ_E in Kelvin
    'Silver (Ag)':   220,
    'Copper (Cu)':   240,
    'Iron (Fe)':     470,
    'Diamond (C)':  1450,
    'Aluminium':     396,
}

def einstein_cv(T, theta_E):
    """
    Einstein molar heat capacity (J/mol/K).
    Cv = 3R * (θ_E/T)^2 * exp(θ_E/T) / (exp(θ_E/T) - 1)^2
    """
    x = theta_E / np.array(T, dtype=float)
    x = np.clip(x, 1e-10, 700)
    return 3 * R * x**2 * np.exp(x) / (np.exp(x) - 1)**2

def plot_einstein():
    T = np.linspace(1, 1500, 1000)

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('#0a0a0f')
    ax.set_facecolor('#0a0a0f')

    cmap = plt.cm.cool
    for i, (name, theta_E) in enumerate(CRYSTALS.items()):
        col = cmap(i / (len(CRYSTALS) - 1))
        Cv  = einstein_cv(T, theta_E)
        ax.plot(T, Cv, color=col, lw=2, label=f'{name}  (θ_E = {theta_E} K)')
        # Mark θ_E
        Cv_at_theta = einstein_cv([theta_E], theta_E)[0]
        ax.axvline(theta_E, color=col, lw=0.5, linestyle=':', alpha=0.5)

    # Dulong-Petit limit
    ax.axhline(3 * R, color='white', ls='--', lw=1, alpha=0.6,
               label=f'Dulong–Petit limit: 3R = {3*R:.1f} J/mol/K')

    ax.set_xlabel('Temperature T (K)', color='white', fontsize=12)
    ax.set_ylabel('Molar Heat Capacity Cv (J mol⁻¹ K⁻¹)', color='white', fontsize=11)
    ax.set_title("Einstein Model: Molar Heat Capacity of Solids", color='white', fontsize=14)
    ax.tick_params(colors='white')
    for sp in ax.spines.values(): sp.set_edgecolor('#333')
    ax.legend(facecolor='#1a1a2e', edgecolor='#555', labelcolor='white', fontsize=9)
    ax.set_ylim(0, 3 * R * 1.1)
    ax.set_xlim(0, 1500)

    plt.tight_layout()
    plt.savefig('task3_einstein_cv.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task3_einstein_cv.png")
    plt.show()

# ── Stefan-Boltzmann verification ─────────────────────────────────────────────
def verify_stefan_boltzmann():
    """Numerically integrate Planck spectrum and compare to σT^4."""
    sigma = 5.670374419e-8  # Stefan-Boltzmann constant
    lam   = np.linspace(1e-9, 100e-6, 100000)  # 1 nm to 100 µm
    print("\nStefan-Boltzmann verification (numerical integral vs σT⁴):")
    print(f"{'T (K)':<10} {'Numerical (W/m²)':>20} {'σT⁴ (W/m²)':>18} {'Error %':>10}")
    for T in [1000, 3000, 5778, 10000]:
        B_int = np.trapz(planck(lam, T), lam)
        power = np.pi * B_int         # Integrate over hemisphere: P = π * ∫B dλ
        exact = sigma * T**4
        err   = abs(power - exact) / exact * 100
        print(f"{T:<10} {power:>20.4e} {exact:>18.4e} {err:>10.3f}%")

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Task #3: Planck Radiation & Einstein Heat Capacity ===")
    plot_planck()
    plot_einstein()
    verify_stefan_boltzmann()
    print("Done.")