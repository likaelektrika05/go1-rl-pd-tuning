# RL-Tuned PD Gains: 2-Link Arm → Go1 Leg

Research code from the SDSU Dynamics Lab (supervised by Dr. Peiman Naseradinmousavi).

**Goal:** let the computer find the best PD gains (Kp, Kd) for a robot by trial and error,
using a simple reinforcement learning method (Augmented Random Search).
The plan is to start on a 2-link arm, then move the same learning loop to one leg
of the Unitree Go1 robot dog.

This repo is being added in steps. Right now it has **Step 1: the 2-link arm**.

---

## Step 1: 2-link arm (`two_link/`)

### The idea

| Part | Equation |
|---|---|
| Robot | M(q)·q̈ + C(q, q̇) + G(q) = u |
| Controller (PD + gravity compensation) | u = Kp·e + Kd·ė + G(q), with e = q_des − q |
| Cost (lower is better) | J = ∫ (eᵀQe + uᵀRu) dt |

Each learning round:
1. Nudge the 4 gains (Kp1, Kp2, Kd1, Kd2) a little up and a little down at random.
2. Run the arm with each nudged set.
3. Score each run with the cost J.
4. Step the gains toward the better nudge.

The gains are stored as log(K), so they stay positive and every nudge is a percentage.

### Setup

- Two links, 1 kg and 1 m each (mass at the end of each link)
- Move from flat (0, 0) to 45° on both joints, over 3 s
- Q = 100, R = 0.01, time step 2 ms, RK4 integration
- 600 learning rounds, 4 ± nudge pairs per round

### Results

| | Kp1 | Kp2 | Kd1 | Kd2 | Cost J |
|---|---|---|---|---|---|
| Start gains | 10 | 10 | 5 | 5 | 100.6 |
| Learned (RL) | 66.2 | 146.7 | 26.6 | 19.5 | **48.58** |
| Check (Powell optimizer) | 66.3 | 145.6 | 26.6 | 19.3 | 48.58 |

- The cost dropped by about half.
- A normal optimizer (SciPy Powell) found the same gains, so the RL found the real best answer.
- With the start gains, θ2 is slow but does settle (around 10 s). With the learned gains the arm settles much faster.
- Peak torque with learned gains: about 112 N·m (joint 1) and 125 N·m (joint 2). There is no torque limit in this test.

| Cost J vs. iteration | Gains vs. iteration |
|---|---|
| ![cost](two_link/figures/2link_cost.png) | ![gains](two_link/figures/2link_gains.png) |

![angles and torques](two_link/figures/2link_angles_torques.png)

### How to run

```bash
pip install numpy scipy matplotlib numba
cd two_link
python rl_pd_two_link.py
```

Takes about 10 seconds with numba (it still works without numba, just slower).
It prints the gains every 25 rounds and saves the 3 plots as PNG files.

---

## Coming next

- MATLAB version of the 2-link code
- Go1 front-right leg (hip, thigh, calf) with 6 gains
- A note on time-step stability (why 2 ms broke the calf joint and 0.2 ms fixed it)

## Author

Lia Surguladze, Computer Engineering, San Diego State University
