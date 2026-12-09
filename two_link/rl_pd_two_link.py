"""
RL tuning of PD gains for a 2-link arm (Python version)
=======================================================

What this code does, in short:
  The computer finds the best PD gains (Kp1, Kp2, Kd1, Kd2) for a 2-link arm
  by trial and error. Each round it:
    1. nudges the gains a little up and a little down (randomly),
    2. moves the arm with each nudged set of gains,
    3. scores each move with a cost J (big error = bad, big torque = bad),
    4. moves the gains a small step toward the better nudge.
  When no nudge makes J smaller anymore, the gains stop changing ("converged").

The 3 main equations:
  Robot:       M(q)*qdd + C(q,qd) + G(q) = u
  Controller:  u = Kp*e + Kd*edot + G(q),   where e = q_des - q
  Cost:        J = integral of (e'Qe + u'Ru) dt

How to run:
  pip install numpy scipy matplotlib numba
  python rl_pd_two_link.py

numba is only there to make it fast. Without it, the code still works,
just much slower.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# numba makes the simulation ~100x faster. If you don't have it, we use a
# "do nothing" version instead, so the code still runs.
try:
    from numba import njit
except ImportError:
    def njit(f):
        return f

np.random.seed(1)  # same random numbers every run, so the plots are the same


# ---------------------------------------------------------------------------
# 1. The arm (mass sits at the end of each link)
# ---------------------------------------------------------------------------
m1, m2 = 1.0, 1.0      # link masses [kg]
l1, l2 = 1.0, 1.0      # link lengths [m]
g = 9.81               # gravity [m/s^2]

# ---------------------------------------------------------------------------
# 2. The task: one "episode" = one move from start to target
# ---------------------------------------------------------------------------
q0 = np.array([0.0, 0.0])                 # start: arm flat [rad]
q_des = np.array([np.pi / 4, np.pi / 4])  # target: both joints at 45 deg
T = 3.0                                   # how long one move lasts [s]
dt = 0.002                                # time step [s]
u_max = np.inf                            # torque limit (inf = no limit)

# ---------------------------------------------------------------------------
# 3. Cost weights: how much we care about error vs. torque
# ---------------------------------------------------------------------------
Q = 100.0    # weight on position error (same for both joints)
R = 0.01     # weight on torque

# ---------------------------------------------------------------------------
# 4. Learning settings (the RL "knobs")
# ---------------------------------------------------------------------------
K_start = np.array([10.0, 10.0, 5.0, 5.0])  # first guess [Kp1, Kp2, Kd1, Kd2]
n_iter = 600         # how many learning rounds
n_pairs = 4          # how many +/- nudge pairs per round
alpha = 1.0          # learning rate (step size)
sigma_start = 0.30   # nudge size at the start (about +/-30%)
sigma_decay = 0.995  # nudges get 0.5% smaller each round
sigma_min = 0.05     # nudges never get smaller than about +/-5%
K_min, K_max = 0.5, 1000.0  # allowed range for every gain
run_check = True     # at the end, double-check with a normal optimizer


# ===========================================================================
# Helper functions
# ===========================================================================

@njit
def arm_model(q1, q2, qd1, qd2):
    """Build M (inertia), C (motion effects) and G (gravity) for the arm.
    q1 is measured from the horizontal, q2 is measured from link 1."""
    c2 = np.cos(q2)
    s2 = np.sin(q2)

    # M: how hard each joint is to speed up
    M11 = (m1 + m2) * l1**2 + m2 * l2**2 + 2 * m2 * l1 * l2 * c2
    M12 = m2 * l2**2 + m2 * l1 * l2 * c2
    M22 = m2 * l2**2

    # C: Coriolis / centrifugal torques (from the links moving)
    h = m2 * l1 * l2 * s2
    C1 = -h * (2 * qd1 * qd2 + qd2**2)
    C2 = h * qd1**2

    # G: gravity torque at each joint
    G1 = (m1 + m2) * g * l1 * np.cos(q1) + m2 * g * l2 * np.cos(q1 + q2)
    G2 = m2 * g * l2 * np.cos(q1 + q2)
    return M11, M12, M22, C1, C2, G1, G2


@njit
def closed_loop(x, K):
    """Controller + arm together.
    Input: state x = [q1, q2, qd1, qd2] and gains K.
    Output: how fast the state changes (xdot), the torque u, and the error e."""
    q1, q2, qd1, qd2 = x[0], x[1], x[2], x[3]
    M11, M12, M22, C1, C2, G1, G2 = arm_model(q1, q2, qd1, qd2)

    # PD controller + gravity compensation
    e1 = q_des[0] - q1
    e2 = q_des[1] - q2
    u1 = K[0] * e1 - K[2] * qd1 + G1
    u2 = K[1] * e2 - K[3] * qd2 + G2
    u1 = min(max(u1, -u_max), u_max)   # torque limit
    u2 = min(max(u2, -u_max), u_max)

    # Solve M * qdd = (u - C - G) for qdd (2x2, so we do it by hand)
    b1 = u1 - C1 - G1
    b2 = u2 - C2 - G2
    det = M11 * M22 - M12 * M12
    qdd1 = (M22 * b1 - M12 * b2) / det
    qdd2 = (-M12 * b1 + M11 * b2) / det

    xdot = np.array([qd1, qd2, qdd1, qdd2])
    return xdot, u1, u2, e1, e2


@njit
def run_episode(K):
    """Simulate one 3 s move with gains K and add up the cost J."""
    n = int(round(T / dt))
    x = np.array([q0[0], q0[1], 0.0, 0.0])   # start at rest
    J = 0.0
    for _ in range(n):
        k1, u1, u2, e1, e2 = closed_loop(x, K)

        # add this time step's piece of J
        J += (Q * (e1**2 + e2**2) + R * (u1**2 + u2**2)) * dt

        # one RK4 step forward in time
        k2 = closed_loop(x + 0.5 * dt * k1, K)[0]
        k3 = closed_loop(x + 0.5 * dt * k2, K)[0]
        k4 = closed_loop(x + dt * k3, K)[0]
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        # if the simulation blows up, call it a really bad run
        if not np.all(np.isfinite(x)):
            return 1e6
    return J


def run_episode_with_log(K, T_plot=T):
    """Same as run_episode, but also saves angles and torques for plotting.
    T_plot lets you run longer than 3 s just for the plot."""
    n = int(round(T_plot / dt))
    x = np.array([q0[0], q0[1], 0.0, 0.0])
    t = np.arange(n) * dt
    q_log = np.zeros((2, n))
    u_log = np.zeros((2, n))
    for k in range(n):
        k1, u1, u2, _, _ = closed_loop(x, K)
        q_log[:, k] = x[:2]
        u_log[:, k] = [u1, u2]
        k2 = closed_loop(x + 0.5 * dt * k1, K)[0]
        k3 = closed_loop(x + 0.5 * dt * k2, K)[0]
        k4 = closed_loop(x + dt * k3, K)[0]
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, q_log, u_log


def clamp_gains(theta):
    """Keep every gain between K_min and K_max. theta = log(gains)."""
    return np.clip(theta, np.log(K_min), np.log(K_max))


# ===========================================================================
# 5. The learning loop (Augmented Random Search)
# ===========================================================================
# We learn theta = log(gains), not the gains themselves:
#   - gains = exp(theta) can never be negative
#   - a nudge changes each gain by a percentage, not a fixed amount
theta = np.log(K_start)
sigma = sigma_start
n_par = len(theta)

K_hist = np.zeros((n_par, n_iter + 1))   # gains after each round
J_hist = np.zeros(n_iter + 1)            # cost after each round
K_hist[:, 0] = np.exp(theta)
J_hist[0] = run_episode(np.exp(theta))

print("iter    Kp1     Kp2     Kd1     Kd2       J")
print(f"{0:4d} {K_hist[0,0]:7.2f} {K_hist[1,0]:7.2f} {K_hist[2,0]:7.2f} "
      f"{K_hist[3,0]:7.2f} {J_hist[0]:8.3f}")

for k in range(1, n_iter + 1):
    grad = np.zeros(n_par)

    for _ in range(n_pairs):
        # (a) Explore: pick a random nudge
        noise = sigma * np.random.randn(n_par)

        # (b) Act: one run with "gains + nudge", one with "gains - nudge"
        J_plus = run_episode(np.exp(clamp_gains(theta + noise)))
        J_minus = run_episode(np.exp(clamp_gains(theta - noise)))

        # (c) Reward: which one was better? Positive if "+" was better.
        advantage = (J_minus - J_plus) / (J_minus + J_plus)

        # (d) Credit: a good nudge pulls the gains its way
        grad += advantage * noise / sigma**2
    grad /= n_pairs

    # (e) Learn: take a small step in the better direction
    theta = clamp_gains(theta + alpha * grad)

    # (f) Explore a bit less next time
    sigma = max(sigma_min, sigma * sigma_decay)

    K_hist[:, k] = np.exp(theta)
    J_hist[k] = run_episode(np.exp(theta))
    if k % 25 == 0:
        print(f"{k:4d} {K_hist[0,k]:7.2f} {K_hist[1,k]:7.2f} {K_hist[2,k]:7.2f} "
              f"{K_hist[3,k]:7.2f} {J_hist[k]:8.3f}")

K_learned = np.exp(theta)
J_start = run_episode(K_start)
J_learned = run_episode(K_learned)
t_s, q_s, u_s = run_episode_with_log(K_start)
t_l, q_l, u_l = run_episode_with_log(K_learned)

print(f"\nStart gains:    Kp = [{K_start[0]:.2f} {K_start[1]:.2f}], "
      f"Kd = [{K_start[2]:.2f} {K_start[3]:.2f}], J = {J_start:.3f}")
print(f"Learned gains:  Kp = [{K_learned[0]:.2f} {K_learned[1]:.2f}], "
      f"Kd = [{K_learned[2]:.2f} {K_learned[3]:.2f}], J = {J_learned:.3f}")
print(f"Peak torque (learned): joint 1 = {np.max(np.abs(u_l[0])):.1f} N m, "
      f"joint 2 = {np.max(np.abs(u_l[1])):.1f} N m")

# ===========================================================================
# 6. Double-check with a normal optimizer (like MATLAB's fminsearch)
# ===========================================================================
# If it finds the same gains, the RL found the real best answer.
# Note: we use "Powell" here. SciPy's Nelder-Mead (the fminsearch method)
# gets stuck at the Kd2 = 0.5 limit from this start point, so it gives a
# worse answer (J = 50.4). Powell finds the real best one (J = 48.58).
if run_check:
    res = minimize(lambda th: run_episode(np.exp(clamp_gains(th))),
                   np.log(K_start), method="Powell",
                   options={"maxfev": 4000})
    K_check = np.exp(clamp_gains(res.x))
    print(f"Optimizer check: Kp = [{K_check[0]:.2f} {K_check[1]:.2f}], "
          f"Kd = [{K_check[2]:.2f} {K_check[3]:.2f}], J = {run_episode(K_check):.3f}")

# ===========================================================================
# 7. Plots
# ===========================================================================
it = np.arange(n_iter + 1)

# Plot 1: gains vs. learning round
fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
ax[0].plot(it, K_hist[0], label="Kp1")
ax[0].plot(it, K_hist[1], label="Kp2")
ax[0].set_ylabel("Kp [N m/rad]")
ax[0].set_title("Learned gains vs. iteration")
ax[0].legend(); ax[0].grid(True)
ax[1].plot(it, K_hist[2], label="Kd1")
ax[1].plot(it, K_hist[3], label="Kd2")
ax[1].set_ylabel("Kd [N m s/rad]"); ax[1].set_xlabel("Iteration")
ax[1].legend(); ax[1].grid(True)
fig.tight_layout(); fig.savefig("2link_gains.png", dpi=120)

# Plot 2: cost vs. learning round
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(it, J_hist)
ax.set_xlabel("Iteration"); ax.set_ylabel("Cost J")
ax.set_title("Cost J vs. iteration"); ax.grid(True)
fig.tight_layout(); fig.savefig("2link_cost.png", dpi=120)

# Plot 3: angles and torques, before vs. after learning
# The start gains are plotted for 15 s so you can see that they DO settle
# (just slowly, around 10 s). This answers Dr. Mousavi's theta2 question.
t_s15, q_s15, _ = run_episode_with_log(K_start, T_plot=15.0)
fig, ax = plt.subplots(3, 1, figsize=(8, 8))
for j in range(2):
    ax[j].plot(t_s15, q_s15[j], "--", label="before learning (start gains)")
    ax[j].plot(t_l, q_l[j], label="after learning")
    ax[j].axhline(q_des[j], color="k", linestyle=":", label="target")
    ax[j].set_ylabel(f"theta{j+1} [rad]"); ax[j].grid(True)
ax[0].set_title("Joint angles (before learning shown for 15 s)")
ax[0].legend()
ax[2].plot(t_s, u_s[0], "--", label="u1 before")
ax[2].plot(t_s, u_s[1], "--", label="u2 before")
ax[2].plot(t_l, u_l[0], label="u1 after")
ax[2].plot(t_l, u_l[1], label="u2 after")
ax[2].set_ylabel("Torque u [N m]"); ax[2].set_xlabel("Time [s]")
ax[2].legend(); ax[2].grid(True)
fig.tight_layout(); fig.savefig("2link_angles_torques.png", dpi=120)

plt.show()
