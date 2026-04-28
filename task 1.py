"""
BPhO Computational Challenge 2026 - Task #1: Random Walk
=========================================================
Creates a model of a random walk of N steps of size s.
Each step is in a random direction, angle theta from horizontal,
chosen from a uniform distribution between 0 and 2*pi radians.

Gold-level features:
- Multiple simultaneous walks with statistics
- RMS displacement analysis (sqrt(N)*s theoretical)
- Animated walk with trail
- Distribution of final positions
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
from matplotlib.gridspec import GridSpec

# ── Constants ──────────────────────────────────────────────────────────────────
N_STEPS   = 1000   # number of steps
STEP_SIZE = 1.0    # s
N_WALKS   = 200    # number of independent walks for statistics
SEED      = 42
rng = np.random.default_rng(SEED)

# ─── Helper ───────────────────────────────────────────────────────────────────
def random_walk(n, s, rng):
    """Return (x, y) arrays of cumulative position for one walk."""
    angles = rng.uniform(0, 2 * np.pi, n)
    dx = s * np.cos(angles)
    dy = s * np.sin(angles)
    x = np.concatenate([[0], np.cumsum(dx)])
    y = np.concatenate([[0], np.cumsum(dy)])
    return x, y

# ─── Figure 1: Single annotated walk ──────────────────────────────────────────
def plot_single_walk():
    x, y = random_walk(N_STEPS, STEP_SIZE, rng)
    rms_theory = STEP_SIZE * np.sqrt(N_STEPS)

    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor('#0d0d1a')
    ax.set_facecolor('#0d0d1a')

    # Colour walk by step number
    points  = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    from matplotlib.collections import LineCollection
    lc = LineCollection(segments, cmap='plasma', linewidth=0.8, alpha=0.9)
    lc.set_array(np.linspace(0, 1, N_STEPS))
    ax.add_collection(lc)

    # Start / end markers
    ax.scatter(*[x[0]], *[y[0]], color='lime',   s=80, zorder=5, label='Start')
    ax.scatter(*[x[-1]], *[y[-1]], color='red',  s=80, zorder=5, label='End')

    # RMS circle
    circle = Circle((0, 0), rms_theory, color='cyan', fill=False,
                    linestyle='--', linewidth=1.2, alpha=0.6,
                    label=f'RMS radius = √N·s = {rms_theory:.1f}')
    ax.add_patch(circle)

    displacement = np.sqrt(x[-1]**2 + y[-1]**2)
    ax.set_xlim(-1.6*rms_theory, 1.6*rms_theory)
    ax.set_ylim(-1.6*rms_theory, 1.6*rms_theory)
    ax.set_aspect('equal')
    ax.set_title(f'Random Walk  |  N={N_STEPS} steps, s={STEP_SIZE}',
                 color='white', fontsize=14)
    ax.set_xlabel('x', color='white'); ax.set_ylabel('y', color='white')
    ax.tick_params(colors='white')
    for spine in ax.spines.values(): spine.set_edgecolor('#333')
    legend = ax.legend(facecolor='#1a1a2e', edgecolor='#444', labelcolor='white')
    ax.text(0.02, 0.02, f'Final displacement = {displacement:.1f}',
            transform=ax.transAxes, color='white', fontsize=10, alpha=0.8)
    plt.colorbar(lc, ax=ax, label='Step fraction').ax.yaxis.label.set_color('white')
    plt.tight_layout()
    plt.savefig('task1_single_walk.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task1_single_walk.png")
    plt.show()

# ─── Figure 2: Statistical analysis over many walks ───────────────────────────
def plot_statistics():
    final_x = np.zeros(N_WALKS)
    final_y = np.zeros(N_WALKS)
    rms_vs_n = []

    # Also track RMS displacement as function of step for ONE walk
    steps_arr = np.arange(1, N_STEPS + 1)

    for i in range(N_WALKS):
        x, y = random_walk(N_STEPS, STEP_SIZE, rng)
        final_x[i] = x[-1]
        final_y[i] = y[-1]

    # RMS displacement vs N (ensemble average over walks)
    # Compute for a smaller set for speed
    N_check = 300
    mean_r2  = []
    step_pts = np.arange(10, N_check + 1, 10)
    for n in step_pts:
        r2 = []
        for _ in range(500):
            xx, yy = random_walk(n, STEP_SIZE, rng)
            r2.append(xx[-1]**2 + yy[-1]**2)
        mean_r2.append(np.sqrt(np.mean(r2)))

    fig = plt.figure(figsize=(14, 5))
    fig.patch.set_facecolor('#0d0d1a')
    gs = GridSpec(1, 3, figure=fig, wspace=0.35)

    ax1 = fig.add_subplot(gs[0])   # Final positions scatter
    ax2 = fig.add_subplot(gs[1])   # RMS vs N
    ax3 = fig.add_subplot(gs[2])   # Distribution of |r|

    for ax in [ax1, ax2, ax3]:
        ax.set_facecolor('#0d0d1a')
        ax.tick_params(colors='white')
        for spine in ax.spines.values(): spine.set_edgecolor('#333')

    # Scatter of final positions
    r_final = np.sqrt(final_x**2 + final_y**2)
    sc = ax1.scatter(final_x, final_y, c=r_final, cmap='plasma', s=15, alpha=0.7)
    rms_theory = STEP_SIZE * np.sqrt(N_STEPS)
    circle = Circle((0, 0), rms_theory, color='cyan', fill=False, lw=1.2,
                    linestyle='--', label=f'RMS = {rms_theory:.1f}')
    ax1.add_patch(circle)
    ax1.set_aspect('equal')
    ax1.set_title(f'Final positions ({N_WALKS} walks)', color='white')
    ax1.set_xlabel('x', color='white'); ax1.set_ylabel('y', color='white')
    ax1.legend(facecolor='#1a1a2e', edgecolor='#444', labelcolor='white')

    # RMS vs N
    theory_line = STEP_SIZE * np.sqrt(step_pts)
    ax2.plot(step_pts, mean_r2, 'o', color='#f72585', ms=3, label='Simulation')
    ax2.plot(step_pts, theory_line, '--', color='cyan', lw=1.5,
             label=r'Theory: $s\sqrt{N}$')
    ax2.set_title('RMS displacement vs N', color='white')
    ax2.set_xlabel('Number of steps N', color='white')
    ax2.set_ylabel(r'$\langle r \rangle_{rms}$', color='white')
    ax2.legend(facecolor='#1a1a2e', edgecolor='#444', labelcolor='white')

    # Histogram of |r|
    ax3.hist(r_final, bins=25, color='#7209b7', edgecolor='white', linewidth=0.5,
             density=True, alpha=0.85, label='Simulation')
    # Rayleigh distribution (theoretical for 2D random walk)
    from scipy.stats import rayleigh
    sigma = STEP_SIZE * np.sqrt(N_STEPS / 2)
    rv = rayleigh(scale=sigma)
    r_range = np.linspace(0, r_final.max() * 1.2, 300)
    ax3.plot(r_range, rv.pdf(r_range), 'c--', lw=1.5, label='Rayleigh PDF')
    ax3.set_title('Distribution of final |r|', color='white')
    ax3.set_xlabel('|r|', color='white'); ax3.set_ylabel('Density', color='white')
    ax3.legend(facecolor='#1a1a2e', edgecolor='#444', labelcolor='white')

    for ax in [ax1, ax2, ax3]:
        ax.title.set_color('white')

    plt.suptitle('Task #1 — Random Walk Statistics', color='white', fontsize=13, y=1.01)
    plt.savefig('task1_statistics.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task1_statistics.png")
    plt.show()

# ─── Figure 3: Animation ──────────────────────────────────────────────────────
def animate_walk(save=False):
    x, y = random_walk(N_STEPS, STEP_SIZE, rng)
    rms_theory = STEP_SIZE * np.sqrt(N_STEPS)
    lim = 1.6 * rms_theory

    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor('#0d0d1a')
    ax.set_facecolor('#0d0d1a')
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.tick_params(colors='white')
    for sp in ax.spines.values(): sp.set_edgecolor('#333')
    circle = Circle((0, 0), rms_theory, color='cyan', fill=False, lw=1, ls='--', alpha=0.5)
    ax.add_patch(circle)
    line, = ax.plot([], [], lw=0.8, color='#f72585', alpha=0.9)
    dot,  = ax.plot([], [], 'o', color='yellow', ms=5)
    title = ax.set_title('Step 0', color='white')

    SKIP = 5  # plot every SKIP steps for speed

    def init():
        line.set_data([], [])
        dot.set_data([], [])
        return line, dot

    def update(frame):
        idx = frame * SKIP
        line.set_data(x[:idx], y[:idx])
        dot.set_data([x[idx]], [y[idx]])
        title.set_text(f'Step {idx}')
        return line, dot, title

    ani = animation.FuncAnimation(fig, update, frames=N_STEPS // SKIP,
                                  init_func=init, blit=True, interval=10)
    if save:
        ani.save('task1_animation.gif', writer='pillow', fps=30)
        print("Saved task1_animation.gif")
    plt.show()
    return ani

# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Task #1: Random Walk ===")
    plot_single_walk()
    plot_statistics()
    # animate_walk(save=True)  # Uncomment to generate GIF (takes a moment)
    print("Done.")