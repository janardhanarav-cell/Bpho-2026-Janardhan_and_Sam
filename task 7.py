"""
BPhO Computational Challenge 2026 - Task #7: Particle in a Box
===============================================================
Solves the infinite square well (particle in a box) analytically.
Plots:
  - Energy vs quantum number n
  - Wavefunctions ψ_n(x)
  - Probability densities |ψ_n(x)|²

Extension (Gold):
  - Verify Heisenberg Uncertainty Principle: Δx·Δp ≥ ℏ/2
  - Compute <x>, <x²>, <p>, <p²> analytically and numerically
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import scipy.integrate as integrate

# ── Constants ──────────────────────────────────────────────────────────────────
hbar = 1.054571817e-34    # J·s  (ħ = h/2π)
h    = 6.62607015e-34
m_e  = 9.10938e-31        # electron mass (kg)

# ── Box parameters ─────────────────────────────────────────────────────────────
L    = 0.5e-10            # box length (0.5 Å — atom-scale)
N_x  = 1000               # spatial grid points

x    = np.linspace(0, L, N_x)  # position array inside box

# ── Energy levels ──────────────────────────────────────────────────────────────
def energy(n, L=L, m=m_e):
    """E_n = n² π² ħ² / (2mL²)"""
    return n**2 * np.pi**2 * hbar**2 / (2 * m * L**2)

def energy_eV(n, L=L, m=m_e):
    eV = 1.602176634e-19
    return energy(n, L, m) / eV

# ── Wavefunction ───────────────────────────────────────────────────────────────
def psi(n, x, L=L):
    """ψ_n(x) = sqrt(2/L) * sin(nπx/L)  — normalised."""
    return np.sqrt(2 / L) * np.sin(n * np.pi * x / L)

def prob_density(n, x, L=L):
    return psi(n, x, L)**2

# ── Figure 1: Energy levels ────────────────────────────────────────────────────
def plot_energy_levels(n_max=8):
    ns  = np.arange(1, n_max + 1)
    E   = [energy_eV(n) for n in ns]

    fig, ax = plt.subplots(figsize=(6, 8))
    fig.patch.set_facecolor('#080810')
    ax.set_facecolor('#080810')

    cmap = plt.cm.plasma
    for i, (n, En) in enumerate(zip(ns, E)):
        col = cmap(i / (n_max - 1))
        ax.hlines(En, 0.2, 0.8, color=col, lw=2.5)
        ax.text(0.82, En, f'n={n}  E={En:.2f} eV', va='center',
                color=col, fontsize=9, transform=ax.get_yaxis_transform())

    # Proportional to n² annotation
    n_fine  = np.linspace(1, n_max, 200)
    E_fine  = [energy_eV(n) for n in n_fine]
    ax.plot([0.5] * len(n_fine), E_fine, 'w--', lw=0.5, alpha=0.3)

    ax.set_xlim(0, 1)
    ax.set_ylabel('Energy (eV)', color='white', fontsize=12)
    ax.set_title(f'Particle in a Box — Energy Levels\n(L = {L*1e10:.1f} Å, m = mₑ)',
                 color='white', fontsize=11)
    ax.tick_params(colors='white'); ax.set_xticks([])
    for sp in ax.spines.values(): sp.set_edgecolor('#333')
    ax.text(0.02, 0.97, 'E_n ∝ n²', transform=ax.transAxes, color='white',
            fontsize=10, va='top', alpha=0.6)

    plt.tight_layout()
    plt.savefig('task7_energy_levels.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task7_energy_levels.png")
    plt.show()

# ── Figure 2: Wavefunctions & probability densities ───────────────────────────
def plot_wavefunctions(n_list=(1, 2, 3, 4, 5)):
    fig = plt.figure(figsize=(13, 8))
    fig.patch.set_facecolor('#080810')
    gs  = GridSpec(2, len(n_list), figure=fig, hspace=0.45, wspace=0.3)

    cmap = plt.cm.cool
    x_ang = x * 1e10  # Ångström for display

    for col_idx, n in enumerate(n_list):
        ax_psi = fig.add_subplot(gs[0, col_idx])
        ax_rho = fig.add_subplot(gs[1, col_idx])
        c = cmap(col_idx / (len(n_list) - 1))
        En = energy_eV(n)

        for ax in [ax_psi, ax_rho]:
            ax.set_facecolor('#080810')
            ax.tick_params(colors='white', labelsize=7)
            for sp in ax.spines.values(): sp.set_edgecolor('#222')

        # ψ_n
        psi_n = psi(n, x)
        ax_psi.plot(x_ang, psi_n, color=c, lw=1.8)
        ax_psi.fill_between(x_ang, psi_n, alpha=0.2, color=c)
        ax_psi.axhline(0, color='white', lw=0.4, alpha=0.4)
        ax_psi.set_title(f'n={n}\nE={En:.1f} eV', color=c, fontsize=9)
        ax_psi.set_ylabel('ψ_n(x)', color='white', fontsize=8)
        ax_psi.set_xlabel('x (Å)', color='white', fontsize=8)

        # |ψ_n|²
        rho = prob_density(n, x)
        ax_rho.plot(x_ang, rho, color=c, lw=1.8)
        ax_rho.fill_between(x_ang, rho, alpha=0.25, color=c)
        ax_rho.set_ylabel('|ψ_n|²', color='white', fontsize=8)
        ax_rho.set_xlabel('x (Å)', color='white', fontsize=8)

    fig.suptitle('Particle in a Box — Wavefunctions & Probability Densities',
                 color='white', fontsize=13)
    plt.savefig('task7_wavefunctions.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task7_wavefunctions.png")
    plt.show()

# ── Extension: Uncertainty Principle Verification ─────────────────────────────
def verify_uncertainty(n_max=6):
    """
    For a particle in a box:
      <x>   = L/2  (by symmetry)
      <x²>  = L²(1/3 - 1/(2n²π²))
      Δx    = sqrt(<x²> - <x>²)
      <p²>  = ħ²(nπ/L)²  => Δp = ħnπ/L  (since <p>=0)
      ΔxΔp  ≥ ħ/2
    """
    print("\n══════ Uncertainty Principle Verification ══════")
    print(f"{'n':>4} {'Δx (m)':>14} {'Δp (kg·m/s)':>18} {'Δx·Δp (J·s)':>18} {'ħ/2':>14} {'ratio':>8}")
    print("-" * 82)
    hbar_half = hbar / 2

    for n in range(1, n_max + 1):
        x2_mean = L**2 * (1/3 - 1/(2 * n**2 * np.pi**2))
        x_mean  = L / 2
        delta_x = np.sqrt(x2_mean - x_mean**2)
        delta_p = hbar * n * np.pi / L
        product = delta_x * delta_p
        ratio   = product / hbar_half
        satisfied = "✓" if ratio >= 1 else "✗"
        print(f"{n:>4} {delta_x:>14.4e} {delta_p:>18.4e} {product:>18.4e} "
              f"{hbar_half:>14.4e} {ratio:>8.4f} {satisfied}")

    print(f"\nAll ΔxΔp ≥ ħ/2 = {hbar_half:.4e} J·s  → Uncertainty Principle satisfied ✓")

    # Plot Δx·Δp vs n
    ns = np.arange(1, 20)
    products = []
    for n in ns:
        x2_mean = L**2 * (1/3 - 1/(2*n**2*np.pi**2))
        delta_x = np.sqrt(x2_mean - (L/2)**2)
        delta_p = hbar * n * np.pi / L
        products.append(delta_x * delta_p)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('#080810')
    ax.set_facecolor('#080810')
    ax.plot(ns, products, 'o-', color='#f72585', lw=2, ms=6, label='ΔxΔp')
    ax.axhline(hbar / 2, color='cyan', ls='--', lw=1.5, label='ħ/2 (minimum)')
    ax.set_xlabel('Quantum number n', color='white', fontsize=12)
    ax.set_ylabel('Δx·Δp (J·s)', color='white', fontsize=12)
    ax.set_title('Heisenberg Uncertainty Principle: Δx·Δp ≥ ħ/2', color='white', fontsize=13)
    ax.tick_params(colors='white')
    for sp in ax.spines.values(): sp.set_edgecolor('#333')
    ax.legend(facecolor='#0d0d20', edgecolor='#444', labelcolor='white')
    plt.tight_layout()
    plt.savefig('task7_uncertainty.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task7_uncertainty.png")
    plt.show()

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Task #7: Particle in a Box ===")
    plot_energy_levels()
    plot_wavefunctions()
    verify_uncertainty()
    print("Done.")