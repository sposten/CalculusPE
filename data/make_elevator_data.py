#!/usr/bin/env python3
"""Generate a realistic sample elevator ride for the "Ride the Elevator" scenario.

Writes two phyphox-style CSV files next to this script:
  elevator_accel.csv     ~100 Hz accelerometer, phone lying flat on the floor (with gravity)
  elevator_pressure.csv  ~10 Hz barometer

The "true" ride (which the reader is supposed to rediscover) is a jerk-limited
elevator trip straight up 36.0 m. The sensor model adds the things real phones
add: a constant calibration bias, a slow bias drift, white noise, a little
floor vibration while moving, slightly uneven timestamps, and a small tilt.

Run:  uv run --no-project --with numpy python data/make_elevator_data.py
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(2026)

# ---- the true motion ---------------------------------------------------------
H = 36.0        # metres climbed (10 floors x 3.6 m)
A_MAX = 1.0     # m/s^2, peak acceleration
JERK = 1.25     # m/s^3, how fast acceleration ramps
V_MAX = 2.5     # m/s, cruise speed
T_START = 4.0   # s of standing still before the doors close... er, before it moves
T_END_PAD = 5.0 # s of standing still after it stops
G_LOCAL = 9.80  # m/s^2, local gravity at our imaginary building


def true_accel(t):
    """Piecewise-linear (jerk-limited) acceleration profile, vectorised."""
    tj = A_MAX / JERK                 # ramp time
    ta = V_MAX / A_MAX - tj           # time held at A_MAX
    d_acc = V_MAX * (2 * tj + ta) / 2  # distance covered while speeding up
    tc = (H - 2 * d_acc) / V_MAX      # cruise time
    t1 = 2 * tj + ta                  # length of the speed-up phase
    a = np.zeros_like(t)
    s = t - T_START

    def bump(x, sign):
        out = np.zeros_like(x)
        r1 = (x >= 0) & (x < tj)
        r2 = (x >= tj) & (x < tj + ta)
        r3 = (x >= tj + ta) & (x < t1)
        out[r1] = JERK * x[r1]
        out[r2] = A_MAX
        out[r3] = A_MAX - JERK * (x[r3] - tj - ta)
        return sign * out

    a += bump(s, +1)
    a += bump(s - t1 - tc, -1)
    ride = 2 * t1 + tc
    return a, ride


# ---- timestamps: about 100 Hz, slightly uneven like a real phone -------------
dt_nominal = 0.0100
n_guess = 4000
dts = dt_nominal + rng.normal(0, 0.0004, n_guess).clip(-0.0015, 0.0015)
t = np.concatenate([[0.0], np.cumsum(dts)])
_, ride = true_accel(np.array([0.0]))
t = t[t <= T_START + ride + T_END_PAD]
a_true, _ = true_accel(t)

# ---- the sensor model ---------------------------------------------------------
moving = (t > T_START) & (t < T_START + ride)
bias = 0.06 + 0.012 * t / t[-1]               # constant offset + slow drift
vib = 0.025 * np.sin(2 * np.pi * 11.3 * t) * moving
noise_z = rng.normal(0, 0.035, t.size)
az = G_LOCAL + a_true + bias + vib + noise_z

tilt = np.deg2rad(1.5)                         # phone not perfectly level
ax = (G_LOCAL + a_true) * np.sin(tilt) + 0.01 + rng.normal(0, 0.03, t.size)
ay = -0.02 + rng.normal(0, 0.03, t.size)
az = az * np.cos(tilt)
absolute = np.sqrt(ax**2 + ay**2 + az**2)

header = ('"Time (s)","Acceleration x (m/s^2)","Acceleration y (m/s^2)",'
          '"Acceleration z (m/s^2)","Absolute acceleration (m/s^2)"')
np.savetxt(HERE / "elevator_accel.csv", np.column_stack([t, ax, ay, az, absolute]),
           delimiter=",", header=header, comments="", fmt="%.6f")

# ---- barometer: integrate the true motion for height, then convert -----------
v_true = np.concatenate([[0], np.cumsum((a_true[1:] + a_true[:-1]) / 2 * np.diff(t))])
z_true = np.concatenate([[0], np.cumsum((v_true[1:] + v_true[:-1]) / 2 * np.diff(t))])
tp = np.arange(0, t[-1], 0.1)
zp = np.interp(tp, t, z_true)
RHO_AIR = 1.20                                  # kg/m^3, indoor air
p_hpa = 1009.80 - RHO_AIR * G_LOCAL * zp / 100 + rng.normal(0, 0.012, tp.size)
np.savetxt(HERE / "elevator_pressure.csv", np.column_stack([tp, p_hpa]),
           delimiter=",", header='"Time (s)","Pressure (hPa)"', comments="", fmt="%.4f")

print(f"{t.size} accel samples over {t[-1]:.2f} s; ride lasts {ride:.2f} s; "
      f"true climb {z_true[-1]:.2f} m")
