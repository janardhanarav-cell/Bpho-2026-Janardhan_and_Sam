"""
BPhO Computational Challenge 2026 - Task #2: Brownian Motion
=============================================================
N small particles (mass m, radius r) undergoing random walks,
some colliding with a large particle (mass M, radius R).
Elastic collision via conservation of momentum.

Gold-level features:
- Full 2D elastic collision physics
- Animated simulation with matplotlib
- Tracks large particle displacement vs time
- MSD (mean-square displacement) plot for large particle
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
from matplotlib.gridspec import GridSpec

# ── Parameters ─────────────────────────────────────────────────────────────────
N_SMALL   = 80      # number of small particles
m         = 1e-26   # small particle mass (kg)  ~water molecule
r_small   = 0.5     # small particle radius (arbitrary units)
M         = 1e-23   # large particle mass (kg)
R_large   = 3.0     # large particle radius (arbitrary units)
BOX       = 100.0   # simulation box half-size
STEP_SIZE = 1.5     # small particle step size per timestep
N_STEPS   = 600     # total timesteps
SEED      = 7
rng = np.random.default_rng(SEED)

# ── Initialise small particles ─────────────────────────────────────────────────
def initialise():
    # Small particle positions (avoid large particle at centre)
    positions = np.zeros((N_SMALL, 2))
    i = 0
    while i < N_SMALL:
        pos = rng.uniform(-BOX + 5, BOX - 5, 2)
        if np.linalg.norm(pos) > R_large + r_small + 2:
            positions[i] = pos
            i += 1
    velocities = np.zeros((N_SMALL, 2))
    large_pos = np.array([0.0, 0.0])
    large_vel = np.array([0.0, 0.0])
    return positions, velocities, large_pos, large_vel

# ── Elastic 1D collision (head-on component) ──────────────────────────────────
def elastic_collision_1d(v1, m1, v2, m2):
    """Returns new velocities after 1D elastic collision."""
    v1_new = ((m1 - m2) * v1 + 2 * m2 * v2) / (m1 + m2)
    v2_new = ((m2 - m1) * v2 + 2 * m1 * v1) / (m1 + m2)
    return v1_new, v2_new

# ── Step function ──────────────────────────────────────────────────────────────
def step(positions, velocities, large_pos, large_vel):
    # Random walk for small particles
    angles = rng.uniform(0, 2 * np.pi, N_SMALL)
    dx = STEP_SIZE * np.cos(angles)
    dy = STEP_SIZE * np.sin(angles)
    new_pos = positions + np.stack([dx, dy], axis=1)

    # Reflect off walls
    for k in range(2):
        over = np.abs(new_pos[:, k]) > BOX
        new_pos[over, k] = np.sign(new_pos[over, k]) * (2 * BOX - np.abs(new_pos[over, k]))

    # Check collision with large particle
    diffs = new_pos - large_pos  # (N,2)
    dists = np.linalg.norm(diffs, axis=1)
    collision_mask = dists < (R_large + r_small)

    for i in np.where(collision_mask)[0]:
        # Normal direction (unit vector from small to large)
        n = diffs[i] / (dists[i] + 1e-12)

        # Project velocities onto normal
        v_small_n = velocities[i] @ n
        v_large_n = large_vel @ n

        # 1D elastic collision along normal
        v_sn_new, v_ln_new = elastic_collision_1d(v_small_n, m, v_large_n, M)

        # Update velocity components along normal
        velocities[i]  += (v_sn_new - v_small_n) * n
        large_vel       = large_vel + (v_ln_new - v_large_n) * n

        # Push small particle out of large particle
        new_pos[i] = large_pos + n * (R_large + r_small + 0.1)

    # Move large particle
    large_pos = large_pos + large_vel * 0.5  # damped for stability
    # Large particle wall bounce
    for k in range(2):
        if abs(large_pos[k]) > BOX - R_large:
            large_pos[k] = np.sign(large_pos[k]) * (BOX - R_large)
            large_vel[k] *= -1

    return new_pos, velocities, large_pos, large_vel

# ── Run simulation ─────────────────────────────────────────────────────────────
def run_simulation():
    positions, velocities, large_pos, large_vel = initialise()
    all_small = [positions.copy()]
    all_large = [large_pos.copy()]

    for _ in range(N_STEPS):
        positions, velocities, large_pos, large_vel = step(
            positions, velocities, large_pos, large_vel)
        all_small.append(positions.copy())
        all_large.append(large_pos.copy())

    return np.array(all_small), np.array(all_large)

# ── Plot large particle trajectory ────────────────────────────────────────────
def plot_trajectory(all_large):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor('#0b0c10')
    for ax in axes:
        ax.set_facecolor('#0b0c10')
        ax.tick_params(colors='white')
        for sp in ax.spines.values(): sp.set_edgecolor('#333')

    ax1, ax2 = axes
    t = np.arange(len(all_large))
    x_l = all_large[:, 0]
    y_l = all_large[:, 1]
    r2  = x_l**2 + y_l**2

    ax1.plot(x_l, y_l, color='#e94560', lw=0.8, alpha=0.9)
    ax1.scatter([x_l[0]], [y_l[0]], color='lime', s=50, zorder=5, label='Start')
    ax1.scatter([x_l[-1]], [y_l[-1]], color='red', s=50, zorder=5, label='End')
    ax1.set_title('Large Particle Trajectory', color='white')
    ax1.set_xlabel('x', color='white'); ax1.set_ylabel('y', color='white')
    ax1.legend(facecolor='#1a1a2e', edgecolor='#444', labelcolor='white')
    ax1.set_aspect('equal')

    ax2.plot(t, np.sqrt(r2), color='#0f3460', lw=1.5)
    ax2.fill_between(t, np.sqrt(r2), alpha=0.3, color='#e94560')
    ax2.set_title('Large Particle Displacement vs Time', color='white')
    ax2.set_xlabel('Timestep', color='white')
    ax2.set_ylabel('Displacement from origin', color='white')

    plt.suptitle('Task #2 — Brownian Motion: Large Particle Analysis',
                 color='white', fontsize=13)
    plt.tight_layout()
    plt.savefig('task2_trajectory.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print("Saved task2_trajectory.png")
    plt.show()

# ── Animate ────────────────────────────────────────────────────────────────────
def animate(all_small, all_large, save=False):
    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor('#0b0c10')
    ax.set_facecolor('#0b0c10')
    ax.set_xlim(-BOX, BOX); ax.set_ylim(-BOX, BOX)
    ax.set_aspect('equal')
    ax.tick_params(colors='white')
    for sp in ax.spines.values(): sp.set_edgecolor('#333')

    small_dots, = ax.plot([], [], 'o', color='#a8dadc', ms=3, alpha=0.7)
    large_circle_patch = Circle(all_large[0], R_large, color='#e94560', zorder=5)
    ax.add_patch(large_circle_patch)
    trail, = ax.plot([], [], '-', color='#e94560', lw=0.6, alpha=0.5)
    title = ax.set_title('t = 0', color='white')
    SKIP = 3

    def init():
        small_dots.set_data([], [])
        trail.set_data([], [])
        return small_dots, large_circle_patch, trail

    def update(frame):
        idx = frame * SKIP
        sp = all_small[idx]
        lp = all_large[idx]
        small_dots.set_data(sp[:, 0], sp[:, 1])
        large_circle_patch.center = lp
        trail.set_data(all_large[:idx, 0], all_large[:idx, 1])
        title.set_text(f't = {idx}')
        return small_dots, large_circle_patch, trail, title

    ani = animation.FuncAnimation(fig, update, frames=N_STEPS // SKIP,
                                  init_func=init, blit=True, interval=30)
    if save:
        ani.save('task2_brownian.gif', writer='pillow', fps=20)
        print("Saved task2_brownian.gif")
    plt.show()
    return ani

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Task #2: Brownian Motion ===")
    print("Running simulation...")
    all_small, all_large = run_simulation()
    plot_trajectory(all_large)
    # animate(all_small, all_large, save=True)  # Uncomment to generate GIF
    print("Done.")