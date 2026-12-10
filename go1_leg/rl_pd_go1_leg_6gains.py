"""
RL tuning of the 6 PD gains of one Go1 leg (Python version)
===========================================================

Same idea as the 2-link code, but now for the Go1's front-right (FR) leg,
with the leg in the air. The leg has 3 joints:
  hip   (rolls the leg sideways, turns about x)
  thigh (swings the leg forward/back, turns about y)
  calf  (bends the knee, turns about y)

We learn 6 gains:
  K = [Kp_hip, Kp_thigh, Kp_calf, Kd_hip, Kd_thigh, Kd_calf]

The 3 main equations (same as before):
  Robot:       M(q)*qdd + C(q,qd)*qd + G(q) = u
  Controller:  u = Kp*e + Kd*edot + G(q),   where e = q_des - q
  Cost:        J = integral of (e'Qe + u'Ru) dt

Main fixes compared to the old 3-DOF code:
  - dt is 0.2 ms (was 2 ms). The calf is very light, so 2 ms made the
    simulation blow up and the RL was learning from a broken sim.
  - Correct COM values, hip COM sign, and motor rotor masses (from go1.urdf).
  - Calf start angle is -1.0 rad (the old -0.30 is outside the real range).
  - Kd starts at 1 (the old 10 was already in the unstable zone).

HECTOR: all the leg physics is in ONE function, leg_model(), near the
bottom (look for "EQUATIONS GO HERE"). To use your own derived equations,
replace what's inside it. Nothing else needs to change.

How to run:
  pip install numpy matplotlib numba
  python rl_pd_go1_leg_6gains.py

Takes a few minutes on a normal laptop with numba (it uses all CPU cores). Without numba it would take hours,
so please install numba for this one.
"""

import numpy as np
import matplotlib.pyplot as plt

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:
    print("WARNING: numba not found. This will be VERY slow. Run: pip install numba")
    HAVE_NUMBA = False
    def njit(f=None, **kwargs):
        return f if f is not None else (lambda g: g)
    prange = range

np.random.seed(1)  # same random numbers every run


# ---------------------------------------------------------------------------
# 1. Go1 FR leg numbers (from go1.urdf and const.xacro)
# ---------------------------------------------------------------------------
g = 9.81

# Lengths [m]
hip_offset_y = -0.080   # sideways distance from hip joint to thigh joint
l_thigh = 0.213         # thigh length
l_calf = 0.213          # calf length

# Masses [kg]
m_rotor = 0.089                   # each motor rotor
m1 = 0.591 + m_rotor              # hip link + thigh motor rotor
m2 = 0.920 + m_rotor              # thigh link + calf motor rotor
m_calf, m_foot = 0.135862, 0.06
m3 = m_calf + m_foot              # calf + foot

# Where each link's center of mass (COM) is, in that link's own frame [m]
com1 = np.array([-0.005657, 0.008752, -0.000102])   # hip
com2 = np.array([-0.003342, 0.018054, -0.033451])   # thigh
com_calf = np.array([0.006197, 0.001408, -0.116695])
com_foot = np.array([0.0, 0.0, -l_calf])
com3 = (m_calf * com_calf + m_foot * com_foot) / m3  # calf + foot together (z = -0.146)

# How hard each link is to spin, about its own COM [kg m^2]
I1 = np.diag(np.array([0.000334008, 0.000619101, 0.000400576]))
I2 = np.diag(np.array([0.004431760, 0.004485672, 0.000740309]))
I3 = np.diag(np.array([0.001088793, 0.001100429, 0.000024787]))

# Joint limits
u_max = np.array([23.7, 23.7, 35.55])      # max torque [N m] (hip, thigh, calf)
q_min = np.array([-0.863, -0.686, -2.818])  # min angle [rad]
q_max = np.array([0.863, 4.501, -0.888])    # max angle [rad]

# ---------------------------------------------------------------------------
# 2. The task: move the leg from q0 to the standing pose
# ---------------------------------------------------------------------------
q0 = np.array([0.35, 0.10, -1.00])     # start angles [rad]
q_des = np.array([0.00, 0.80, -1.50])  # target = Go1 standing pose [rad]
T = 1.5                                # one move lasts 1.5 s
dt = 0.0002                            # time step = 0.2 ms (see notes at top)

# ---------------------------------------------------------------------------
# 3. Cost weights
# ---------------------------------------------------------------------------
Qw = np.array([150.0, 150.0, 150.0])   # weight on error (each joint)
Rw = np.array([0.02, 0.02, 0.02])      # weight on torque (each joint)

# ---------------------------------------------------------------------------
# 4. Learning settings
# ---------------------------------------------------------------------------
K_start = np.array([5.0, 5.0, 5.0, 1.0, 1.0, 1.0])  # first guess
n_iter = 400
n_pairs = 6
alpha = 0.8
sigma_start = 0.30
sigma_decay = 0.995
sigma_min = 0.05
K_min, K_max = 0.005, 300.0


# ===========================================================================
# Leg geometry: where every joint and COM is, for given angles q
# ===========================================================================

@njit
def Rx(a):
    """Rotation about x by angle a."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


@njit
def Ry(a):
    """Rotation about y by angle a."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@njit
def mm(A, B):
    """Multiply two 3x3 matrices (A*B). Written by hand because it is much
    faster than A @ B for tiny matrices inside numba."""
    C = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                C[i, j] += A[i, k] * B[k, j]
    return C


@njit
def mv(A, v):
    """Multiply a 3x3 matrix by a 3D vector (A*v)."""
    out = np.zeros(3)
    for i in range(3):
        for k in range(3):
            out[i] += A[i, k] * v[k]
    return out


@njit
def cross(a, b):
    """Cross product of two 3D vectors."""
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


@njit
def leg_kinematics(q):
    """For angles q = [hip, thigh, calf], find:
    R1..R3   = orientation of each link
    pc1..pc3 = position of each link's COM
    z1..z3   = direction each joint turns about
    pj1..pj3 = position of each joint"""
    R1 = Rx(q[0])
    R2 = mm(R1, Ry(q[1]))
    R3 = mm(R2, Ry(q[2]))
    z1 = np.array([1.0, 0.0, 0.0])
    z2 = R1[:, 1].copy()          # = R1 * [0, 1, 0]
    z3 = R2[:, 1].copy()          # = R2 * [0, 1, 0]
    pj1 = np.zeros(3)
    pj2 = pj1 + R1[:, 1] * hip_offset_y      # = R1 * [0, hip_offset_y, 0]
    pj3 = pj2 - R2[:, 2] * l_thigh           # = R2 * [0, 0, -l_thigh]
    pc1 = pj1 + mv(R1, com1)
    pc2 = pj2 + mv(R2, com2)
    pc3 = pj3 + mv(R3, com3)
    return R1, R2, R3, pc1, pc2, pc3, z1, z2, z3, pj1, pj2, pj3


@njit
def jacobians(q):
    """Jacobians: how fast each COM moves (Jv) and spins (Jw) when the
    joints move. Each is 3x3: one column per joint."""
    R1, R2, R3, pc1, pc2, pc3, z1, z2, z3, pj1, pj2, pj3 = leg_kinematics(q)
    Jv1 = np.zeros((3, 3)); Jv2 = np.zeros((3, 3)); Jv3 = np.zeros((3, 3))
    Jw1 = np.zeros((3, 3)); Jw2 = np.zeros((3, 3)); Jw3 = np.zeros((3, 3))
    # Link 1 (hip) moves only with joint 1
    Jv1[:, 0] = cross(z1, pc1 - pj1)
    Jw1[:, 0] = z1
    # Link 2 (thigh) moves with joints 1 and 2
    Jv2[:, 0] = cross(z1, pc2 - pj1); Jv2[:, 1] = cross(z2, pc2 - pj2)
    Jw2[:, 0] = z1; Jw2[:, 1] = z2
    # Link 3 (calf) moves with all 3 joints
    Jv3[:, 0] = cross(z1, pc3 - pj1); Jv3[:, 1] = cross(z2, pc3 - pj2)
    Jv3[:, 2] = cross(z3, pc3 - pj3)
    Jw3[:, 0] = z1; Jw3[:, 1] = z2; Jw3[:, 2] = z3
    return R1, R2, R3, Jv1, Jv2, Jv3, Jw1, Jw2, Jw3


@njit
def inertia_matrix(q):
    """M(q): how hard each joint is to speed up.
    M = sum over links of  m*Jv'*Jv + Jw'*(R*I*R')*Jw"""
    R1, R2, R3, Jv1, Jv2, Jv3, Jw1, Jw2, Jw3 = jacobians(q)
    M = (m1 * mm(Jv1.T, Jv1) + mm(Jw1.T, mm(mm(R1, mm(I1, R1.T)), Jw1)) +
         m2 * mm(Jv2.T, Jv2) + mm(Jw2.T, mm(mm(R2, mm(I2, R2.T)), Jw2)) +
         m3 * mm(Jv3.T, Jv3) + mm(Jw3.T, mm(mm(R3, mm(I3, R3.T)), Jw3)))
    return M


@njit
def gravity_vector(q):
    """G(q): torque each joint needs just to hold the leg up against gravity."""
    _, _, _, Jv1, Jv2, Jv3, _, _, _ = jacobians(q)
    gv = np.array([0.0, 0.0, -g])
    return -(mv(Jv1.T, m1 * gv) + mv(Jv2.T, m2 * gv) + mv(Jv3.T, m3 * gv))


# ===================== EQUATIONS GO HERE (Hector) =========================
@njit
def leg_model(q, qd):
    """INPUT : q, qd = [hip, thigh, calf] angles and speeds
    OUTPUT: M (3x3), C_qd (3 values) = C(q,qd)*qd, G (3 values)

    To use your own derived equations, replace the inside of this function.
    Right now it builds M and G from the Jacobians above, and gets C from
    how M changes when q changes a tiny bit (Christoffel symbols)."""
    M = inertia_matrix(q)
    G = gravity_vector(q)

    # dM[:, :, k] = how M changes when joint k moves a tiny bit.
    # M never depends on the hip angle (the first joint of a chain never
    # changes M), so dM[:, :, 0] = 0 and we skip it. This saves time.
    eps = 1e-6
    dM = np.zeros((3, 3, 3))
    for k in range(1, 3):
        dq = np.zeros(3)
        dq[k] = eps
        dM[:, :, k] = (inertia_matrix(q + dq) - inertia_matrix(q - dq)) / (2 * eps)

    # C*qd from the Christoffel formula
    C_qd = np.zeros(3)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                C_qd[i] += 0.5 * (dM[i, j, k] + dM[i, k, j] - dM[j, k, i]) * qd[j] * qd[k]
    return M, C_qd, G
# ==========================================================================


# ===========================================================================
# Simulation
# ===========================================================================

@njit
def closed_loop(x, K):
    """Controller + leg together.
    Input: state x = [3 angles, 3 speeds] and gains K.
    Output: how fast the state changes, the torque u, and the error e."""
    q = x[:3]
    qd = x[3:]
    M, C_qd, G = leg_model(q, qd)

    e = q_des - q                          # position error
    u = K[:3] * e - K[3:] * qd + G         # PD + gravity compensation
    u = np.minimum(np.maximum(u, -u_max), u_max)  # motor torque limits

    qdd = np.linalg.solve(M, u - C_qd - G)  # solve M*qdd = u - C*qd - G
    xdot = np.empty(6)
    xdot[:3] = qd
    xdot[3:] = qdd
    return xdot, u, e


@njit
def run_episode(K):
    """Simulate one 1.5 s move with gains K and add up the cost J."""
    n = int(round(T / dt))
    x = np.zeros(6)
    x[:3] = q0                    # start at q0, at rest
    J = 0.0
    for _ in range(n):
        k1, u, e = closed_loop(x, K)
        J += (np.sum(Qw * e * e) + np.sum(Rw * u * u)) * dt   # this step's piece of J
        # one RK4 step forward in time
        k2 = closed_loop(x + 0.5 * dt * k1, K)[0]
        k3 = closed_loop(x + 0.5 * dt * k2, K)[0]
        k4 = closed_loop(x + dt * k3, K)[0]
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(x)):   # blew up -> really bad run
            return 1e6
    return J


@njit(parallel=True)
def run_many(K_list):
    """Run many episodes at the same time, one per row of K_list.
    prange spreads them over all your CPU cores, so it is faster.
    The answer is exactly the same as calling run_episode one by one."""
    n = K_list.shape[0]
    J = np.zeros(n)
    for i in prange(n):
        J[i] = run_episode(K_list[i])
    return J


def run_episode_with_log(K):
    """Same as run_episode, but saves angles, torques and leg COM for plots."""
    n = int(round(T / dt))
    x = np.zeros(6); x[:3] = q0
    t = np.arange(n) * dt
    q_log = np.zeros((3, n)); u_log = np.zeros((3, n)); com_log = np.zeros((3, n))
    for k in range(n):
        k1, u, _ = closed_loop(x, K)
        q_log[:, k] = x[:3]
        u_log[:, k] = u
        _, _, _, pc1, pc2, pc3, _, _, _, _, _, _ = leg_kinematics(x[:3])
        com_log[:, k] = (m1 * pc1 + m2 * pc2 + m3 * pc3) / (m1 + m2 + m3)
        k2 = closed_loop(x + 0.5 * dt * k1, K)[0]
        k3 = closed_loop(x + 0.5 * dt * k2, K)[0]
        k4 = closed_loop(x + dt * k3, K)[0]
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, q_log, u_log, com_log


def clamp_gains(theta):
    """Keep every gain between K_min and K_max. theta = log(gains)."""
    return np.clip(theta, np.log(K_min), np.log(K_max))


# ===========================================================================
# Stability check for the time step
# ===========================================================================
# RK4 blows up if Kd is too big for dt. Rough rule: Kd < 2 * M_ii / dt.
M_des = inertia_matrix(q_des)
Kd_safe = 2.0 * np.diag(M_des) / dt
print(f"Largest Kd the time step can handle (about): hip {Kd_safe[0]:.0f}, "
      f"thigh {Kd_safe[1]:.0f}, calf {Kd_safe[2]:.0f}")


# ===========================================================================
# 5. The learning loop (Augmented Random Search, same as the 2-link code)
# ===========================================================================
theta = np.log(K_start)     # we learn log(gains) so they stay positive
sigma = sigma_start
n_par = len(theta)
K_hist = np.zeros((n_par, n_iter + 1))
J_hist = np.zeros(n_iter + 1)
K_hist[:, 0] = np.exp(theta)
J_hist[0] = run_episode(np.exp(theta))

print("iter   Kp_hip Kp_thi Kp_cal  Kd_hip Kd_thi Kd_cal       J")
def print_row(k):
    Kk = K_hist[:, k]
    print(f"{k:4d} {Kk[0]:7.2f} {Kk[1]:6.2f} {Kk[2]:6.2f} "
          f"{Kk[3]:7.2f} {Kk[4]:6.2f} {Kk[5]:6.2f} {J_hist[k]:8.3f}", flush=True)
print_row(0)

for k in range(1, n_iter + 1):
    # (a) pick n_pairs random nudges (one per row)
    noise = sigma * np.random.randn(n_pairs, n_par)

    # (b) try every "+ nudge" and every "- nudge".
    #     All 12 runs go at once on all CPU cores.
    K_try = np.vstack([np.exp(clamp_gains(theta + noise)),
                       np.exp(clamp_gains(theta - noise))])
    J_all = run_many(K_try)
    J_plus = J_all[:n_pairs]
    J_minus = J_all[n_pairs:2 * n_pairs]

    # (c) which one was better in each pair (positive = "+" was better)
    advantage = (J_minus - J_plus) / (J_minus + J_plus)

    # (d) credit: good nudges pull the gains their way
    grad = (advantage[:, None] * noise).sum(axis=0) / sigma**2

    theta = clamp_gains(theta + alpha * grad / n_pairs)   # (e) learn
    sigma = max(sigma_min, sigma * sigma_decay)           # (f) explore less
    K_hist[:, k] = np.exp(theta)
    J_hist[k] = run_episode(np.exp(theta))
    if k % 25 == 0:
        print_row(k)

K_learned = np.exp(theta)
J_start = run_episode(K_start)
J_learned = run_episode(K_learned)
t_s, q_s, u_s, _ = run_episode_with_log(K_start)
t_l, q_l, u_l, com_l = run_episode_with_log(K_learned)

print(f"\nStart gains:   Kp = {np.round(K_start[:3], 2)}, Kd = {np.round(K_start[3:], 2)}, J = {J_start:.3f}")
print(f"Learned gains: Kp = {np.round(K_learned[:3], 2)}, Kd = {np.round(K_learned[3:], 2)}, J = {J_learned:.3f}")
peak = np.max(np.abs(u_l), axis=1)
print(f"Peak torques (learned): hip {peak[0]:.2f}, thigh {peak[1]:.2f}, calf {peak[2]:.2f} N m")

# Safety checks
if np.any(K_learned[3:] > Kd_safe):
    print("WARNING: a learned Kd is above the time-step limit. Make dt smaller and run again.")
crossed = np.any((q_l < q_min[:, None]) | (q_l > q_max[:, None]), axis=1)
if np.any(crossed):
    print(f"WARNING: joint limit crossed (hip, thigh, calf): {crossed}")
else:
    print("All joints stayed inside their limits.")


# ===========================================================================
# 6. Plots
# ===========================================================================
it = np.arange(n_iter + 1)
names = ["hip", "thigh", "calf"]

# Plot 1: gains vs. learning round
fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
for j in range(3):
    ax[0].plot(it, K_hist[j], label=f"Kp {names[j]}")
    ax[1].plot(it, K_hist[3 + j], label=f"Kd {names[j]}")
ax[0].set_ylabel("Kp [N m/rad]"); ax[0].set_title("Learned Go1 FR leg gains vs. iteration")
ax[1].set_ylabel("Kd [N m s/rad]"); ax[1].set_xlabel("Iteration")
for a in ax:
    a.legend(); a.grid(True)
fig.tight_layout(); fig.savefig("go1_gains.png", dpi=120)

# Plot 2: cost vs. learning round
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(it, J_hist)
ax.set_xlabel("Iteration"); ax.set_ylabel("Cost J"); ax.set_title("Cost J vs. iteration")
ax.grid(True)
fig.tight_layout(); fig.savefig("go1_cost.png", dpi=120)

# Plot 3: angles and torques, before vs. after learning
fig, ax = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
for j in range(3):
    ax[j].plot(t_s, q_s[j], "--", label="before learning")
    ax[j].plot(t_l, q_l[j], label="after learning")
    ax[j].axhline(q_des[j], color="k", linestyle=":", label="target")
    ax[j].set_ylabel(f"{names[j]} [rad]"); ax[j].grid(True)
ax[0].legend(); ax[0].set_title("Go1 FR joint angles and torques")
for j in range(3):
    ax[3].plot(t_l, u_l[j], label=f"u {names[j]}")
ax[3].set_ylabel("Torque [N m]"); ax[3].set_xlabel("Time [s]")
ax[3].legend(); ax[3].grid(True)
fig.tight_layout(); fig.savefig("go1_angles_torques.png", dpi=120)

# Plot 4: path of the leg's center of mass in 3D
fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(projection="3d")
ax.plot(com_l[0], com_l[1], com_l[2])
ax.scatter(*com_l[:, 0], color="green", label="start")
ax.scatter(*com_l[:, -1], color="red", label="end")
ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
ax.set_title("Leg center of mass path (learned gains)"); ax.legend()
fig.tight_layout(); fig.savefig("go1_com_path.png", dpi=120)

plt.show()
