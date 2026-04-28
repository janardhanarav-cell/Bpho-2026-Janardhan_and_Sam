"""
BPhO Computational Challenge 2026 - Task #10: Hydrogenic Orbitals
==================================================================
2D slices and 3D visualizations of |ψ|² for electron orbitals in
hydrogen-like atoms, given quantum numbers n, l, m.
"""

import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
import scipy.special as ssp

plt.style.use('dark_background') 
plt.rcParams.update({
    "text.usetex": False, # Set to True only if you have a full TeX distribution installed
    "font.family": "serif",
    "axes.labelcolor": "white",
    "axes.edgecolor": "#333333"

})

# ── Constants ──────────────────────────────────────────────────────────────────
a0 = 5.29177210903e-11   # Bohr radius (m)
a0_A = a0 * 1e10         # Bohr radius in Ångström = 0.529 Å

# ── Radial wavefunction R_{n,l}(r) ─────────────────────────────────────────────
def radial_wf(n, l, r_over_a0):
    """
    Normalised radial wavefunction R_{n,l}(ρ) where ρ = r/a₀.
    Returns real values.
    """
    rho = r_over_a0
    
    # FIX: Use math.factorial instead of np.math.factorial
    num = (2.0 / n)**3 * math.factorial(n - l - 1)
    den = 2.0 * n * (math.factorial(n + l))
    norm = np.sqrt(num / den)
    
    # Associated Laguerre polynomial L^(2l+1)_{n-l-1}(2ρ/n)
    x = 2 * rho / n
    lag = ssp.assoc_laguerre(x, n - l - 1, 2 * l + 1)
    return norm * np.exp(-rho / n) * (2 * rho / n)**l * lag

# ── Full wavefunction |ψ|² ─────────────────────────────────────────────────────
def psi_squared(n, l, m, r, theta, phi):
    """
    |ψ_{n,l,m}|² at spherical coordinates (r, theta, phi).
    r in metres.
    """
    rho  = r / a0
    R    = radial_wf(n, l, rho)
    Y = ssp.sph_harm_y(l, m, theta, phi)   # scipy convention: (m, l, phi, theta)
    psi  = R * Y
    return np.abs(psi)**2

# ── 2D slice: z=0 plane (x-y plane) ───────────────────────────────────────────
def compute_2d_slice_xy(n, l, m, grid_range_A=None, N=300):
    if grid_range_A is None:
        grid_range_A = 4 * n**2  # Adjusted scale for better visibility
    x = np.linspace(-grid_range_A, grid_range_A, N) * 1e-10
    y = np.linspace(-grid_range_A, grid_range_A, N) * 1e-10
    X, Y = np.meshgrid(x, y)
    R_xy = np.sqrt(X**2 + Y**2)
    Theta_xy = np.full_like(R_xy, np.pi / 2)
    Phi_xy   = np.arctan2(Y, X)
    R_xy = np.where(R_xy == 0, 1e-30, R_xy)
    density = psi_squared(n, l, m, R_xy, Theta_xy, Phi_xy)
    return np.linspace(-grid_range_A, grid_range_A, N), density

# ── 2D slice: x=0 plane (y-z plane) ───────────────────────────────────────────
def compute_2d_slice_yz(n, l, m, grid_range_A=None, N=300):
    if grid_range_A is None:
        grid_range_A = 4 * n**2
    y = np.linspace(-grid_range_A, grid_range_A, N) * 1e-10
    z = np.linspace(-grid_range_A, grid_range_A, N) * 1e-10
    Y, Z = np.meshgrid(y, z)
    R_yz = np.sqrt(Y**2 + Z**2)
    Theta_yz = np.arccos(np.clip(Z / np.where(R_yz == 0, 1e-30, R_yz), -1, 1))
    Phi_yz   = np.where(Y >= 0, np.pi / 2, -np.pi / 2)
    R_yz     = np.where(R_yz == 0, 1e-30, R_yz)
    density  = psi_squared(n, l, m, R_yz, Theta_yz, Phi_yz)
    return np.linspace(-grid_range_A, grid_range_A, N), density

# ── Plot a single orbital (2 slices + radial) ─────────────────────────────────
def plot_orbital(n, l, m, save=True):
    E_eV = -13.6 / n**2

    fig = plt.figure(figsize=(14, 5))
    fig.patch.set_facecolor('#050508')
    gs   = GridSpec(1, 3, figure=fig, wspace=0.35)

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    for ax in [ax1, ax2, ax3]:
        ax.set_facecolor('#050508')
        ax.tick_params(colors='white', labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor('#333')

    # xy slice
    coords, density_xy = compute_2d_slice_xy(n, l, m)
    im1 = ax1.imshow(density_xy, extent=[coords[0], coords[-1], coords[0], coords[-1]],
                     origin='lower', cmap='inferno', aspect='equal')
    ax1.set_xlabel('x (Å)', color='white')
    ax1.set_ylabel('y (Å)', color='white')
    ax1.set_title('z=0 plane (x-y)', color='white')

    # yz slice
    coords2, density_yz = compute_2d_slice_yz(n, l, m)
    im2 = ax2.imshow(density_yz, extent=[coords2[0], coords2[-1], coords2[0], coords2[-1]],
                     origin='lower', cmap='inferno', aspect='equal')
    ax2.set_xlabel('y (Å)', color='white')
    ax2.set_ylabel('z (Å)', color='white')
    ax2.set_title('x=0 plane (y-z)', color='white')

    # Radial probability
    r_max_A = 6 * n**2
    r_A = np.linspace(0, r_max_A, 1000)
    rho = r_A / a0_A
    R_nl = radial_wf(n, l, rho)
    P_r = r_A**2 * R_nl**2 

    ax3.plot(r_A, P_r, color='#f72585', lw=2)
    ax3.fill_between(r_A, P_r, alpha=0.25, color='#f72585')
    r_mp = n**2 * a0_A
    ax3.axvline(r_mp, color='cyan', ls='--', lw=1.2, label=f'n²a₀ = {r_mp:.1f} Å')
    ax3.set_xlabel('r (Å)', color='white')
    ax3.set_ylabel('P(r)', color='white')
    ax3.legend(facecolor='#0d0d1e', labelcolor='white', fontsize=8)

    orbital_names = {0:'s', 1:'p', 2:'d', 3:'f'}
    o_type = orbital_names.get(l, f'l={l}')
    fig.suptitle(f'Hydrogenic Orbital {n}{o_type} (m={m}) | E = {E_eV:.2f} eV', 
                 color='white', fontsize=14)

    if save:
        plt.savefig(f'task10_n{n}l{l}m{m}.png', dpi=150, facecolor=fig.get_facecolor())
    plt.show()

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Task #10: Hydrogenic Orbitals ===")
    # Visualise common orbitals
    targets = [(1,0,0), (2,1,0), (3,2,0)]
    for n, l, m in targets:
        plot_orbital(n, l, m)
    print("Done.")