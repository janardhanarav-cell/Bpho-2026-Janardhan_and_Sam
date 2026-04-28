"""
BPhO Computational Challenge 2026 - Task #9: Compton Scattering
================================================================
Plots vs photon scattering angle θ (0 to 2π):
  1. Fractional wavelength shift  Δλ/λ
  2. Electron recoil speed v/c
  3. Electron recoil angle φ

Physics:
  Compton wavelength shift:  Δλ = (h/m_e c)(1 - cosθ)
  λ_C = h/(m_e c) = 2.426 pm  (Compton wavelength)

  Electron recoil (relativistic):
    From 4-momentum conservation:
    tan(φ) = sin(θ) / (γ_i(1 - cosθ) + 1)   ... for incident photon energy E_γ
    Or equivalently: cot(φ) = (1 + E_γ/m_e c²) tan(θ/2)

    Relativistic electron kinetic energy:
    KE = E_γ - E_γ' = E_γ * [1 - 1/(1 + (E_γ/m_e c²)(1 - cosθ))]

    Electron momentum from conservation, then β = v/c from KE.

Gold: multiple incident photon energies, relativistic β calculation.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ── Constants ──────────────────────────────────────────────────────────────────
h    = 6.62607015e-34
c    = 2.99792458e8
m_e  = 9.10938e-31
eV   = 1.602176634e-19
keV  = 1e3 * eV

lambda_C = h / (m_e * c)   # Compton wavelength = 2.426 pm
m_e_c2   = m_e * c**2      # Electron rest energy = 511 keV

# ── Compton formulas ───────────────────────────────────────────────────────────
def delta_lambda(theta):
    """Wavelength shift: Δλ = λ_C (1 - cosθ)"""
    return lambda_C * (1 - np.cos(theta))

def scattered_wavelength(lam0, theta):
    return lam0 + delta_lambda(theta)

def scattered_energy(E_gamma_J, theta):
    """Scattered photon energy E' = E/(1 + (E/m_e c²)(1-cosθ))"""
    x = E_gamma_J / m_e_c2
    return E_gamma_J / (1 + x * (1 - np.cos(theta)))

def electron_ke(E_gamma_J, theta):
    """Electron kinetic energy from energy conservation."""
    return E_gamma_J - scattered_energy(E_gamma_J, theta)

def electron_beta(E_gamma_J, theta):
    """Relativistic v/c for recoil electron."""
    KE  = electron_ke(E_gamma_J, theta)
    # Total energy = KE + m_e c²
    E_tot = KE + m_e_c2
    # γ = E_tot / m_e c²
    gamma = E_tot / m_e_c2
    beta  = np.sqrt(1 - 1 / gamma**2)
    return beta

def electron_recoil_angle(E_gamma_J, theta):
    """
    Electron recoil angle φ (from incident photon direction):
    cot(φ) = (1 + E_γ/m_e c²) tan(θ/2)
    """
    x = E_gamma_J / m_e_c2
    cot_phi = (1 + x) * np.tan(theta / 2)
    phi = np.arctan(1 / cot_phi)
    return np.abs(phi)

# ── Incident photon energies to compare ───────────────────────────────────────
ENERGIES_keV = [10, 50, 100, 511, 1000]  # keV

def label(e_keV):
    return f'{e_keV} keV'

# ── Main plot ─────────────────────────────────────────────────────────────────
def plot_compton():
    theta = np.linspace(1e-6, np.pi, 1000)   # 0 to π (forward/backward scatter)

    fig = plt.figure(figsize=(14, 10))
    fig.patch.set_facecolor('#06060e')
    gs  = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])   # Δλ/λ vs θ
    ax2 = fig.add_subplot(gs[0, 1])   # v/c vs θ
    ax3 = fig.add_subplot(gs[1, 0])   # φ vs θ
    ax4 = fig.add_subplot(gs[1, 1])   # KE vs θ

    axes = [ax1, ax2, ax3, ax4]
    for ax in axes:
        ax.set_facecolor('#06060e')
        ax.tick_params(colors='white')
        for sp in ax.spines.values(): sp.set_edgecolor('#2a2a3a')

    theta_deg = np.degrees(theta)
    cmap = plt.cm.plasma

    for i, E_keV in enumerate(ENERGIES_keV):
        E_J  = E_keV * keV
        col  = cmap(i / (len(ENERGIES_keV) - 1))
        lam0 = h * c / E_J   # incident wavelength

        # Fractional wavelength shift
        dl_over_l = delta_lambda(theta) / lam0
        ax1.plot(theta_deg, dl_over_l, color=col, lw=1.8, label=label(E_keV))

        # Electron v/c
        beta = electron_beta(E_J, theta)
        ax2.plot(theta_deg, beta, color=col, lw=1.8, label=label(E_keV))

        # Electron recoil angle (degrees)
        phi_arr = np.degrees(electron_recoil_angle(E_J, theta))
        ax3.plot(theta_deg, phi_arr, color=col, lw=1.8, label=label(E_keV))

        # Kinetic energy of recoil electron (keV)
        KE_keV = electron_ke(E_J, theta) / keV
        ax4.plot(theta_deg, KE_keV, color=col, lw=1.8, label=label(E_keV))

    ax1.set_xlabel('Scattering angle θ (°)', color='white', fontsize=10)
    ax1.set_ylabel('Δλ/λ', color='white', fontsize=10)
    ax1.set_title('Fractional Wavelength Shift', color='white', fontsize=11)
    ax1.legend(facecolor='#0d0d1e', edgecolor='#444', labelcolor='white', fontsize=8)

    ax2.set_xlabel('Scattering angle θ (°)', color='white', fontsize=10)
    ax2.set_ylabel('v/c  (β)', color='white', fontsize=10)
    ax2.set_title('Electron Recoil Speed (β = v/c)', color='white', fontsize=11)
    ax2.set_ylim(0, 1)
    ax2.axhline(1, color='white', ls='--', lw=0.7, alpha=0.4)
    ax2.legend(facecolor='#0d0d1e', edgecolor='#444', labelcolor='white', fontsize=8)

    ax3.set_xlabel('Scattering angle θ (°)', color='white', fontsize=10)
    ax3.set_ylabel('Electron recoil angle φ (°)', color='white', fontsize=10)
    ax3.set_title('Electron Recoil Angle', color='white', fontsize=11)
    ax3.set_ylim(0, 92)
    ax3.legend(facecolor='#0d0d1e', edgecolor='#444', labelcolor='white', fontsize=8)

    ax4.set_xlabel('Scattering angle θ (°)', color='white', fontsize=10)
    ax4.set_ylabel('Electron KE (keV)', color='white', fontsize=10)
    ax4.set_title('Electron Recoil Kinetic Energy', color='white', fontsize=11)
    ax4.legend(facecolor='#0d0d1e', edgecolor='#444', labelcolor='white', fontsize=8)

    for ax in axes:
        ax.set_xlim(0, 180)

    fig.suptitle('Task #9 — Compton Scattering\n'
                 f'(λ_C = {lambda_C*1e12:.4f} pm)',
                 color='white', fontsize=13)
    plt.savefig('task9_compton.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task9_compton.png")
    plt.show()

# ── Backscatter check ──────────────────────────────────────────────────────────
def backscatter_table():
    print("\n══════ Compton Backscatter (θ=180°) Summary ══════")
    print(f"{'E_γ (keV)':>12} {'λ₀ (pm)':>10} {'Δλ (pm)':>10} "
          f"{'Δλ/λ':>10} {'β=v/c':>10} {'KE (keV)':>12}")
    print("-" * 70)
    for E_keV in ENERGIES_keV:
        E_J  = E_keV * keV
        lam0 = h * c / E_J * 1e12     # pm
        dl   = delta_lambda(np.pi) * 1e12  # pm (theta=pi → max shift = 2λ_C)
        ratio= dl / lam0
        beta = electron_beta(E_J, np.pi)
        KE   = electron_ke(E_J, np.pi) / keV
        print(f"{E_keV:>12} {lam0:>10.3f} {dl:>10.4f} {ratio:>10.4f} "
              f"{beta:>10.5f} {KE:>12.4f}")

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Task #9: Compton Scattering ===")
    plot_compton()
    backscatter_table()
    print("Done.")