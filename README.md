# RL-Tuned PD Gains: 2-Link Arm → Go1 Leg

Research code from the SDSU Dynamics Lab (supervised by Dr. Peiman Naseradinmousavi).

**Goal:** let the computer find the best PD gains (Kp, Kd) for a robot by trial and error,
using a simple reinforcement learning method (Augmented Random Search).
The plan is to start on a 2-link arm, then move the same learning loop to one leg
of the Unitree Go1 robot dog.

This repo is being added in steps. Right now it has **the 2-link arm** and **one Go1 leg (Python)**.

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

## Step 2: Go1 front-right leg (`go1_leg/`)

Same learning loop, now on one leg of the Unitree Go1 (hip, thigh, calf), with the leg in the air.
It learns **6 gains**: Kp and Kd for each joint.

### Setup

- Leg model built from Unitree's `go1.urdf` / `const.xacro` (masses, centers of mass, inertias, motor rotor masses)
- M(q) and G(q) from the link Jacobians, C(q, q̇)·q̇ from the Christoffel symbols
- Move from (0.35, 0.10, −1.00) rad to the Go1 standing pose (0.0, 0.8, −1.5) rad, over 1.5 s
- Real motor torque limits: 23.7 / 23.7 / 35.55 N·m (hip / thigh / calf)
- Q = 150, R = 0.02, time step 0.2 ms, RK4, 400 learning rounds with 6 ± pairs

### Results

| | Kp hip | Kp thigh | Kp calf | Kd hip | Kd thigh | Kd calf | Cost J |
|---|---|---|---|---|---|---|---|
| Start gains | 5 | 5 | 5 | 1 | 1 | 1 | 13.86 |
| Learned (RL) | 76.7 | 155.6 | 89.6 | 1.89 | 3.08 | 0.62 | **2.06** |

- The cost dropped by about 85%.
- Settling time (within 2%) went from about 0.7–0.8 s to about 0.05–0.11 s.
- All joints stayed inside their angle limits.
- The torques touch the motor limits only for the first few milliseconds (about 1–8 ms per joint), then drop.

| Cost J vs. iteration | Gains vs. iteration |
|---|---|
| ![cost](go1_leg/figures/go1_cost.png) | ![gains](go1_leg/figures/go1_gains.png) |

![angles and torques](go1_leg/figures/go1_angles_torques.png)

![COM path](go1_leg/figures/go1_com_path.png)

### The time-step bug

An earlier version of this leg code used a 2 ms time step. The calf is very light, so with
Kd_calf above about 3 the simulation itself became unstable: the calf moved the wrong way and its
torque got stuck at the −35.55 N·m limit, and the learning was training on a broken simulation.
A 0.2 ms time step fixes this. The code prints the largest safe Kd for the time step
(rough rule: Kd < 2·M_ii / dt) and warns if a learned Kd goes above it.

### Checks I ran on the model

- M(q) is symmetric and positive definite.
- G(q) matches the derivative of the potential energy.
- With no motor torque, total energy stays constant over the simulation, so M, C and G fit together.

### Limits of this model

- Only the diagonal of each link's inertia is used; the cross terms are left out.
- Motor rotor inertia (and the gearbox) is not modeled, only the rotor mass.
- The leg is in the air, with no ground contact, and gravity compensation uses the exact model.

So the learned gains are a starting point for the real robot, not final values.

### How to run

```bash
pip install numpy matplotlib numba
cd go1_leg
python rl_pd_go1_leg_6gains.py
```

Needs numba (it runs the tries in parallel on all CPU cores). Takes a few minutes on a laptop.
All the leg physics is in one function, `leg_model()`, so other derived equations can be dropped in there.

---

## Credits

- Supervised by Dr. Peiman Naseradinmousavi, SDSU Dynamic Systems and Control Lab.
- The Go1 leg code started from Hector's 3-DOF leg version (SDSU Dynamic Systems and Control Lab).
- Go1 model values come from Unitree's [unitree_ros](https://github.com/unitreerobotics/unitree_ros) (not included here).

## Coming next

- MATLAB versions of the 2-link and Go1 leg code

## Author

Lia Surguladze, Computer Engineering, San Diego State University
