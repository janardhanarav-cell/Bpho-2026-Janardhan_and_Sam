"""
BPhO Computational Challenge 2026 - Task #8: Quantum Cryptography
==================================================================
Visual calculator of classical and quantum mismatch probabilities
for detection of polarized entangled photons (Bell-test / BB84 context).

Physics:
  Two detectors A and B measure polarization of entangled photon pairs.
  Detector A at angle θ_A, Detector B at angle θ_B.
  
  Classical (hidden variable):
    P_mismatch_classical = |θ_A - θ_B| / 90°   (for 0 ≤ Δθ ≤ 90°)
  
  Quantum (QM prediction):
    P_mismatch_QM = sin²(θ_A - θ_B)
  
  Bell inequality violation: QM > classical for certain angle ranges.
  
  BB84 Protocol:
    - Alice sends photons in one of 4 polarizations: 0°, 45°, 90°, 135°
    - Bob measures in random basis (0/90 or 45/135)
    - Mismatch probability when bases differ = 0.5
    - Secure key rate ≈ 50% of bits after sifting
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, Arc
import matplotlib.widgets as widgets

# ── Probability functions ──────────────────────────────────────────────────────
def p_mismatch_classical(delta_deg):
    """Classical hidden-variable prediction (triangle wave)."""
    d = np.abs(delta_deg % 180)
    d = np.where(d > 90, 180 - d, d)
    return d / 90.0

def p_mismatch_quantum(delta_deg):
    """QM prediction for entangled photons: sin²(Δθ)."""
    return np.sin(np.radians(delta_deg))**2

def p_coincidence_quantum(delta_deg):
    """Probability of same measurement result: cos²(Δθ)."""
    return np.cos(np.radians(delta_deg))**2

# ── Figure 1: Classical vs Quantum mismatch ────────────────────────────────────
def plot_mismatch_comparison():
    delta = np.linspace(0, 180, 1000)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.patch.set_facecolor('#07080f')
    for ax in axes:
        ax.set_facecolor('#07080f')
        ax.tick_params(colors='white')
        for sp in ax.spines.values(): sp.set_edgecolor('#2a2a40')

    ax1, ax2 = axes

    p_cl = p_mismatch_classical(delta)
    p_qm = p_mismatch_quantum(delta)

    ax1.plot(delta, p_cl, color='#ff6b35', lw=2.5, label='Classical (hidden variable)')
    ax1.plot(delta, p_qm, color='#4cc9f0', lw=2.5, label='Quantum Mechanics')
    ax1.fill_between(delta, p_cl, p_qm,
                     where=(p_qm > p_cl), alpha=0.15, color='#4cc9f0',
                     label='QM > Classical (Bell violation)')
    ax1.fill_between(delta, p_cl, p_qm,
                     where=(p_qm < p_cl), alpha=0.15, color='#ff6b35')

    # Bell angles
    for ang, lbl in [(22.5, '22.5°'), (45, '45°'), (67.5, '67.5°')]:
        ax1.axvline(ang, color='white', lw=0.6, ls=':', alpha=0.5)
        ax1.text(ang + 1, 0.02, lbl, color='white', fontsize=8, alpha=0.6)

    ax1.set_xlabel('Angle difference Δθ (degrees)', color='white', fontsize=11)
    ax1.set_ylabel('Mismatch Probability', color='white', fontsize=11)
    ax1.set_title('Classical vs QM Mismatch Probability\n(Entangled Photon Pairs)',
                  color='white', fontsize=12)
    ax1.legend(facecolor='#0d0d1e', edgecolor='#444', labelcolor='white', fontsize=9)
    ax1.set_xlim(0, 180); ax1.set_ylim(0, 1.05)

    # ── Bell inequality violation region ──────────────────────────────────────
    bell_diff = p_qm - p_cl
    ax2.plot(delta, bell_diff, color='#f72585', lw=2.5)
    ax2.fill_between(delta, bell_diff, 0,
                     where=(bell_diff > 0), alpha=0.3, color='#f72585',
                     label='QM exceeds classical')
    ax2.fill_between(delta, bell_diff, 0,
                     where=(bell_diff < 0), alpha=0.3, color='#4cc9f0',
                     label='Classical exceeds QM')
    ax2.axhline(0, color='white', lw=0.8, alpha=0.5)

    max_violation = np.max(bell_diff)
    max_angle = delta[np.argmax(bell_diff)]
    ax2.annotate(f'Max violation\n{max_violation:.3f} at {max_angle:.1f}°',
                 xy=(max_angle, max_violation),
                 xytext=(max_angle + 15, max_violation - 0.05),
                 color='white', fontsize=9, alpha=0.9,
                 arrowprops=dict(arrowstyle='->', color='white', lw=1))

    ax2.set_xlabel('Angle difference Δθ (degrees)', color='white', fontsize=11)
    ax2.set_ylabel('P_QM − P_Classical', color='white', fontsize=11)
    ax2.set_title('Bell Inequality Violation Magnitude', color='white', fontsize=12)
    ax2.legend(facecolor='#0d0d1e', edgecolor='#444', labelcolor='white', fontsize=9)
    ax2.set_xlim(0, 180)

    plt.suptitle('Task #8 — Quantum Cryptography: Polarization Mismatch Probabilities',
                 color='white', fontsize=13)
    plt.tight_layout()
    plt.savefig('task8_mismatch.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task8_mismatch.png")
    plt.show()

# ── Figure 2: Detector geometry visualiser ────────────────────────────────────
def plot_detector_geometry(theta_A=0, theta_B=45):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.patch.set_facecolor('#07080f')

    ax_A, ax_mid, ax_B = axes
    for ax in axes:
        ax.set_facecolor('#0a0a14')
        ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
        ax.set_aspect('equal'); ax.axis('off')

    def draw_polarizer(ax, angle_deg, colour, label):
        """Draw a polarizer disc with polarization direction."""
        circ = plt.Circle((0, 0), 1.1, color='#1a1a2e', linewidth=2,
                          edgecolor=colour, zorder=1)
        ax.add_patch(circ)
        th = np.radians(angle_deg)
        ax.annotate('', xy=(np.cos(th), np.sin(th)),
                    xytext=(-np.cos(th), -np.sin(th)),
                    arrowprops=dict(arrowstyle='<->', color=colour, lw=2.5))
        ax.text(0, -1.35, f'{label}\nθ = {angle_deg}°', ha='center',
                color=colour, fontsize=11, fontweight='bold')

    draw_polarizer(ax_A, theta_A, '#f72585', 'Detector A')
    draw_polarizer(ax_B, theta_B, '#4cc9f0', 'Detector B')

    # Middle panel: probability gauge
    delta = abs(theta_A - theta_B) % 180
    p_cl  = p_mismatch_classical(delta)
    p_qm  = p_mismatch_quantum(delta)

    ax_mid.set_facecolor('#07080f')
    ax_mid.axis('on')
    ax_mid.tick_params(colors='white')
    for sp in ax_mid.spines.values(): sp.set_edgecolor('#333')

    bars = ax_mid.bar(['Classical', 'Quantum'], [p_cl, p_qm],
                      color=['#ff6b35', '#4cc9f0'], edgecolor='white',
                      linewidth=0.5, width=0.5)
    ax_mid.set_ylim(0, 1)
    ax_mid.set_ylabel('Mismatch Probability', color='white', fontsize=10)
    ax_mid.set_title(f'Δθ = {delta}°', color='white', fontsize=12)
    for bar, val in zip(bars, [p_cl, p_qm]):
        ax_mid.text(bar.get_x() + bar.get_width()/2, val + 0.02,
                    f'{val:.3f}', ha='center', color='white', fontsize=11)
    ax_mid.tick_params(colors='white')

    plt.suptitle('Task #8 — Quantum Cryptography: Detector Geometry',
                 color='white', fontsize=13)
    plt.tight_layout()
    plt.savefig('task8_geometry.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task8_geometry.png")
    plt.show()

# ── BB84 Protocol Simulation ───────────────────────────────────────────────────
def simulate_bb84(n_bits=1000, seed=42):
    rng = np.random.default_rng(seed)
    # Alice: random bits and random bases (0=rectilinear, 1=diagonal)
    alice_bits  = rng.integers(0, 2, n_bits)
    alice_bases = rng.integers(0, 2, n_bits)
    # Bob: random bases
    bob_bases   = rng.integers(0, 2, n_bits)
    # Bob measures — correct result when bases match, 50/50 otherwise
    match        = alice_bases == bob_bases
    bob_bits     = np.where(match, alice_bits,
                            rng.integers(0, 2, n_bits))
    # Sifting: keep bits where bases matched
    sifted_alice = alice_bits[match]
    sifted_bob   = bob_bits[match]
    n_sifted     = np.sum(match)
    n_errors     = np.sum(sifted_alice != sifted_bob)  # should be 0 (no eavesdropper)
    key_rate     = n_sifted / n_bits

    print("\n══════ BB84 Protocol Simulation ══════")
    print(f"Total bits sent       : {n_bits}")
    print(f"Sifted key length     : {n_sifted}  ({key_rate*100:.1f}% efficiency)")
    print(f"Errors in sifted key  : {n_errors}  (should be 0 without eavesdropper)")
    print(f"First 20 sifted bits  : {sifted_alice[:20].tolist()}")
    return sifted_alice, sifted_bob

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Task #8: Quantum Cryptography ===")
    plot_mismatch_comparison()
    plot_detector_geometry(theta_A=0, theta_B=22.5)
    simulate_bb84()
    print("Done.")