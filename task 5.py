"""
BPhO Computational Challenge 2026 - Task #5: Hydrogen Emission Spectrum
========================================================================
Bohr model of hydrogenic atoms (Z=1 for hydrogen).
Plots photon energy vs wavelength for all spectral series.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Set global font to Arial as per preference
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.family'] = 'sans-serif'

# ── Constants ──────────────────────────────────────────────────────────────────
h      = 6.62607015e-34
c      = 2.99792458e8
eV     = 1.602176634e-19
E1_eV  = -13.6056923   # Ground state energy of hydrogen (eV)
R_inf  = 1.0973731568e7  # Rydberg constant (m⁻¹)

# ── Bohr energy levels ─────────────────────────────────────────────────────────
def energy_eV(n, Z=1):
    return E1_eV * Z**2 / n**2

def photon_wavelength(n_upper, n_lower, Z=1):
    """Returns wavelength in metres using Rydberg formula."""
    inv_lam = R_inf * Z**2 * (1/n_lower**2 - 1/n_upper**2)
    return 1 / inv_lam

def photon_energy_eV(n_upper, n_lower, Z=1):
    return energy_eV(n_lower, Z) - energy_eV(n_upper, Z)

# ── Spectral series definitions ────────────────────────────────────────────────
# High range increased to 20 to ensure no KeyErrors during plotting/labels
SERIES = {
    'Lyman':    {'n_low': 1, 'color': '#9900ff', 'n_high_range': range(2, 20)},
    'Balmer':   {'n_low': 2, 'color': '#0088ff', 'n_high_range': range(3, 20)},
    'Paschen':  {'n_low': 3, 'color': '#ff4400', 'n_high_range': range(4, 20)},
    'Brackett': {'n_low': 4, 'color': '#ff8800', 'n_high_range': range(5, 20)},
    'Pfund':    {'n_low': 5, 'color': '#ffcc00', 'n_high_range': range(6, 20)},
}

# ── Wavelength-to-visible-colour mapping ──────────────────────────────────────
def wavelength_to_rgb(wavelength_nm):
    """Rough perceptual RGB for a visible wavelength (380–750 nm)."""
    w = wavelength_nm
    if   380 <= w < 440:  r,g,b = (440-w)/(440-380), 0, 1
    elif 440 <= w < 490:  r,g,b = 0, (w-440)/(490-440), 1
    elif 490 <= w < 510:  r,g,b = 0, 1, (510-w)/(510-490)
    elif 510 <= w < 580:  r,g,b = (w-510)/(580-510), 1, 0
    elif 580 <= w < 645:  r,g,b = 1, (645-w)/(645-580), 0
    elif 645 <= w <= 750: r,g,b = 1, 0, 0
    else:                   r,g,b = 0.5, 0.5, 0.5
    return (r, g, b)

# ── Figure 1: Energy level diagram ────────────────────────────────────────────
def plot_energy_levels(Z=1, n_max=15):
    fig, ax = plt.subplots(figsize=(8, 10))
    fig.patch.set_facecolor('#090910')
    ax.set_facecolor('#090910')

    # Generate energies dynamically based on n_max
    energies = {n: energy_eV(n, Z) for n in range(1, n_max + 1)}
    
    for n, E in energies.items():
        # Only draw lines for the first few levels to avoid clutter, 
        # but keep data for all n_up transitions.
        if n <= 10:
            ax.axhline(E, xmin=0.1, xmax=0.9, color='white', lw=1.2, alpha=0.8)
            ax.text(0.92, E, f'n = {n}  ({E:.2f} eV)', va='center',
                    color='white', fontsize=9, transform=ax.get_yaxis_transform())

    # Draw transitions
    for sname, sdata in SERIES.items():
        n_low = sdata['n_low']
        col   = sdata['color']
        
        if n_low not in energies:
            continue

        # Show first 4 transitions of each series
        for n_up in list(sdata['n_high_range'])[:4]:
            if n_up in energies:
                E_low = energies[n_low]
                E_up  = energies[n_up]
                
                # Stagger arrows horizontally using n_up
                x_pos = n_up * 0.04 + 0.25 
                ax.annotate('', xy=(x_pos, E_low),
                            xytext=(x_pos, E_up),
                            arrowprops=dict(arrowstyle='->', color=col, lw=1.5, alpha=0.8))
        
        # Series label placement
        if n_low + 1 in energies:
            label_y = (energies[n_low] + energies[n_low + 1]) / 2
            ax.text(0.05, label_y, sname, color=col, fontsize=9, 
                    va='center', transform=ax.get_yaxis_transform(), weight='bold')

    ax.axhline(0, color='gray', lw=0.5, ls='--', alpha=0.5)
    ax.text(0.05, 0.05, 'Ionization (E = 0 eV)', color='gray', fontsize=8,
            transform=ax.get_yaxis_transform())  
    
    ax.set_ylabel('Energy (eV)', color='white', fontsize=12)
    ax.set_title(f'Energy Level Diagram (Z={Z})', color='white', fontsize=14, pad=20)
    ax.tick_params(colors='white')
    ax.set_xticks([])
    for sp in ax.spines.values(): sp.set_edgecolor('#333')
    ax.set_ylim(energy_eV(1, Z) - 1, 1)

    plt.tight_layout()
    plt.savefig('task5_energy_levels.png', dpi=150, facecolor=fig.get_facecolor())
    plt.show()

# ── Figure 2: Photon energy vs wavelength (all series) ─────────────────────────
def plot_spectrum(Z=1):
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor('#090910')
    ax.set_facecolor('#090910')

    legend_patches = []
    for sname, sdata in SERIES.items():
        n_low = sdata['n_low']
        col   = sdata['color']
        legend_patches.append(mpatches.Patch(color=col, label=sname))
        
        for n_up in sdata['n_high_range']:
            lam_m   = photon_wavelength(n_up, n_low, Z)
            lam_nm  = lam_m * 1e9
            E_eV_p  = photon_energy_eV(n_up, n_low, Z)

            # Spectral rendering logic
            if 380 <= lam_nm <= 750:
                marker_col = wavelength_to_rgb(lam_nm)
            else:
                marker_col = col

            ax.scatter(lam_nm, E_eV_p, color=marker_col, s=50, zorder=5,
                        edgecolors='white', linewidths=0.3)
            ax.vlines(lam_nm, 0, E_eV_p, color=col, lw=1, alpha=0.3)

    ax.axvspan(380, 750, alpha=0.1, color='gray', label='Visible Range')
    
    ax.set_xlim(0, 8000)
    ax.set_ylim(0, photon_energy_eV(20, 1, Z) + 1)
    ax.set_xlabel('Wavelength λ (nm)', color='white', fontsize=12)
    ax.set_ylabel('Photon Energy (eV)', color='white', fontsize=12)
    ax.set_title(f'Photon Energy vs Wavelength (Z={Z})', color='white', fontsize=14)
    ax.tick_params(colors='white')
    for sp in ax.spines.values(): sp.set_edgecolor('#444')
    
    ax.legend(handles=legend_patches, facecolor='#0d0d20', edgecolor='#444',
              labelcolor='white', fontsize=10, loc='upper right')

    plt.tight_layout()
    plt.savefig('task5_spectrum.png', dpi=150, facecolor=fig.get_facecolor())
    plt.show()

# ── Figure 3: Visible Balmer lines ────────────────────────────────────────────
def plot_balmer_lines():
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor('#090910')
    ax.set_facecolor('#050508')

    for n_up in range(3, 11):
        lam = photon_wavelength(n_up, 2) * 1e9
        if 380 <= lam <= 750:
            col = wavelength_to_rgb(lam)
            ax.axvline(lam, ymin=0.1, ymax=0.7, color=col, lw=4, alpha=1.0)
            ax.text(lam, 0.75, f'n={n_up}→2\n{lam:.1f}nm',
                    ha='center', va='bottom', color='white', fontsize=8,
                    transform=ax.get_xaxis_transform())

    ax.set_xlim(380, 750)
    ax.set_yticks([])
    ax.set_xlabel('Wavelength (nm)', color='white', fontsize=11)
    ax.set_title('Hydrogen Balmer Series (Visible Spectrum)', color='white', fontsize=13, pad=20)
    ax.tick_params(colors='white')
    for sp in ax.spines.values(): sp.set_edgecolor('#333')
    
    plt.tight_layout()
    plt.savefig('task5_balmer.png', dpi=150, facecolor=fig.get_facecolor())
    plt.show()

def print_table(Z=1):
    print(f"\nHydrogen Emission Lines (Z={Z}):")
    header = f"{'Series':<12} {'n_up':>6} {'n_low':>6} {'λ (nm)':>10} {'E (eV)':>10} {'Region'}"
    print(header)
    print("-" * len(header))
    for sname, sdata in SERIES.items():
        for n_up in list(sdata['n_high_range'])[:5]:
            lam = photon_wavelength(n_up, sdata['n_low'], Z) * 1e9
            E   = photon_energy_eV(n_up, sdata['n_low'], Z)
            region = 'UV' if lam < 380 else ('Visible' if lam < 750 else 'IR')
            print(f"{sname:<12} {n_up:>6} {sdata['n_low']:>6} {lam:>10.2f} {E:>10.4f}  {region}")

if __name__ == '__main__':
    Z_val = 1 
    print(f"=== Running Task #5 for Z={Z_val} ===")
    plot_energy_levels(Z=Z_val)
    plot_spectrum(Z=Z_val)
    plot_balmer_lines()
    print_table(Z=Z_val)
    print("\nAll plots and tables generated successfully.")