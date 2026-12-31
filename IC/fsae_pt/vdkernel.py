"""Bridge to the team's EV launch simulation (the ``vdkernel`` repository), used as an independent check.

``vdkernel`` is a C++ launch simulation of the EV car: a rear axle (motor, gear, driveline twist, wheels), tire
slip with a relaxation length, lagged load transfer, aero, and the inverter / launch controller around them. Its
vehicle model can also be driven by a torque trace, and that is what this module uses: the same crank torque is
given to ``vdkernel``'s vehicle model, set up with this car's numbers, and to ``DrivelineModel.torque_response``.
The two are written separately (C++, single precision, one lumped rear axle, a closed-form acceleration / load
solve; Python, two wheels, a fixed-point solve), so agreement checks the launch simulator's mechanics.

What ``vdkernel`` does not have is a full tire model: its slip curve is a normalized Magic Formula set by three
numbers (slip of the peak, force far past the peak over the peak, a curvature) with one peak friction and a
linear load sensitivity. ``tire_parameters`` fits those to this car's MF 6.1 curve so the two models carry the
same tire as far as that form allows; the launch simulator itself reads the MF 6.1 curve.

Nothing is written into the ``vdkernel`` repository: it is compiled into a cache folder (``build``) and its
config template is only read.

    exe = build()                                   # None if the repository or a C++ compiler is missing
    df = replay_torque(DrivelineModel(veh), t, T_crank, gear=1)
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = ("app/main.cpp", "src/config.cpp", "src/processing.cpp", "src/inverter.cpp", "src/tires.cpp",
           "src/dynamics.cpp", "src/sensors.cpp", "src/plant.cpp", "src/pid.cpp", "src/sim.cpp")
TEMPLATE = "config/vehicle_logs.toml"


def find_repo():
    """The ``vdkernel`` checkout: ``$VDKERNEL_DIR``, else a ``vdkernel`` folder beside this repository."""
    cands = [os.environ.get("VDKERNEL_DIR")] + [str(p / "vdkernel") for p in Path(__file__).resolve().parents[2:5]]
    for c in cands:
        if c and (Path(c) / "src" / "sim.cpp").is_file():
            return Path(c)
    return None


def cache_dir():
    base = os.environ.get("PLS_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "pls-sim")
    return Path(base) / "vdkernel"


def build(repo=None, force=False):
    """Compile ``vdkernel``'s command-line program outside its repository; returns the executable's path, or
    None when the repository or a C++23 compiler is not there. Rebuilt when its sources change."""
    repo = Path(repo) if repo else find_repo()
    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if repo is None or cxx is None:
        return None
    h = hashlib.sha1()
    for f in sorted(list((repo / "src").glob("*.cpp")) + list((repo / "include").glob("*.hpp")) + [repo / "app" / "main.cpp"]):
        h.update(f.read_bytes())
    out = cache_dir() / h.hexdigest()[:12] / "vdexe"
    if out.is_file() and not force:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [cxx, "-std=c++23", "-O2", f"-I{repo / 'include'}", "-o", str(out)] + [str(repo / s) for s in SOURCES]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not out.is_file():
        raise RuntimeError(f"vdkernel did not compile:\n{r.stderr[-2000:]}")
    return out


# --------------------------------------------------------------------------- this car in vdkernel's terms
def _shape(kappa, k_peak, tail, curv):
    """vdkernel's normalized slip curve (src/tires.cpp: compute_pacejka and TireModel::mu_at)."""
    C = 2.0 - (2.0 / np.pi) * np.arcsin(np.clip(tail, 0.001, 0.999))
    E = min(curv, 0.999)
    B = np.tan(np.pi / (2 * C)) / k_peak
    for _ in range(50):
        x = B * k_peak
        f = x * (E - 1) - E * np.arctan(x) + np.tan(np.pi / (2 * C))
        df = (E - 1) * k_peak - E * k_peak / (x * x + 1)
        B_new = B - f / df
        if abs(B_new - B) <= 1e-7 * abs(B):
            B = B_new
            break
        B = B_new
    x = B * np.asarray(kappa, float)
    return np.sin(C * np.arctan(x - E * (x - np.arctan(x))))


def tire_parameters(dm):
    """vdkernel's five tire numbers fitted to the launch simulator's tire curve (``dm``: DrivelineModel):
    peak friction and its linear load sensitivity about the static rear tire load, and the curve's shape."""
    from scipy.optimize import least_squares
    fz0 = dm.W_r / 2
    k = np.r_[np.linspace(0.005, 0.3, 60), np.geomspace(0.3, min(dm.la.slip_max, 5.0), 20)]
    peak = lambda fz: max(dm.mu_tire(q, fz) for q in np.linspace(0.02, 0.3, 57))
    mu0 = peak(fz0)
    sens = -(peak(1.5 * fz0) - peak(0.75 * fz0)) / (0.75 * mu0)          # drop in mu per unit of load / fz0
    y = np.array([dm.mu_tire(q, fz0) for q in k]) / mu0
    res = least_squares(lambda p: _shape(k, *p) - y, [dm.peak_slip(), min(y[-1], 0.99), 0.0],
                        bounds=([0.02, 0.3, -20.0], [0.4, 0.999, 0.99]))
    kp, tail, curv = (float(v) for v in res.x)
    return {"tire_mu_peak": float(mu0), "tire_kappa_peak": kp, "tire_falloff_tail": tail, "tire_load_sens": float(sens),
            "tire_relaxation_length": float(dm.sigma), "tire_nominal_Fz": float(fz0), "tire_curvature_coefficient": curv,
            "fit_rms": float(np.sqrt(np.mean(res.fun ** 2)))}


def vehicle_config(dm, gear=1, repo=None):
    """vdkernel's vehicle config (nested dict) for this car in ``gear``, the motor standing for the crank.
    Its template is read for the keys this car has no counterpart for (inverter, sensors, controller)."""
    import tomllib
    repo = Path(repo) if repo else find_repo()
    with open(repo / TEMPLATE, "rb") as fh:
        cfg = tomllib.load(fh)
    veh = dm.veh
    N = dm.ip * dm.dt.gears[gear - 1] * dm.dt.fd
    v = 20.0
    ff, fr, drag = (float(q) for q in veh.aero(v))
    rho = float(getattr(veh, "rho", 1.2))
    q = 0.5 * rho * v * v
    J_rotor = dm.J_e + dm.J_a / N ** 2                              # everything upstream of the halfshafts, at the crank
    w_n = np.sqrt(2 * dm.k / (J_rotor * N ** 2))                    # vdkernel: k = J_rotor N^2 w^2 (wheel locked)
    cfg["suspension"].update(
        total_mass=veh.m, cg_height=veh.h, frame_wheelbase=veh.L, weight_distribution_front=veh.ff,
        rolling_resistance=float(veh.crr + getattr(veh, "toe_drag_coef", 0.0)), gravity_acceleration=9.80665,
        weight_transfer_tau=dm.la.weight_transfer_tau, weight_transfer_instant_fraction=dm.f_instant)
    cfg["powertrain"].update(
        gear_ratio=N, rotor_inertia=J_rotor, wheel_inertia=dm.J_w, wheel_radius=dm.r, motor_kt=1.0,
        shaft_torque_scale=1.0, driveline_drag=0.0, gearbox_efficiency=dm.eta,
        driveline_freq_locked=float(w_n / (2 * np.pi)), driveline_zeta_locked=float(2 * dm.c / (2 * w_n * J_rotor * N ** 2)))
    tp = tire_parameters(dm)
    cfg["tires"].update({k: tp[k] for k in cfg["tires"]})
    cfg["aero"].update(downforce_distribution_front=ff / max(ff + fr, 1e-9), drag_coefficient=drag / q,
                       downforce_coefficient=(ff + fr) / q, air_density=rho, frontal_area=1.0)
    return cfg


def _toml(cfg):
    return "\n".join(f"[{sec}]\n" + "\n".join(f"{k} = {float(v)!r}" if not isinstance(v, int) else f"{k} = {v}"
                                               for k, v in tab.items()) + "\n" for sec, tab in cfg.items())


def replay_torque(dm, t, T_crank, gear=1, step=5e-4, exe=None, repo=None, keep=None):
    """vdkernel's vehicle model driven by the crank torque ``T_crank`` [N m] over time ``t`` [s], in ``gear`` with
    the clutch closed. Returns its output as a DataFrame (t, a_body, v_body, x_body, Fx_axle, Fz_Axle, kappa,
    RPM_true, ...), or None when vdkernel is not available. ``keep``: a folder to leave the files in."""
    exe = exe or build(repo)
    if exe is None:
        return None
    work = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="vdkernel_"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        (work / "vehicle.toml").write_text(_toml(vehicle_config(dm, gear, repo)))
        tl = np.arange(0.0, float(t[-1]) + 0.005, 0.01)                # its replay reads the log at 100 Hz
        pd.DataFrame({"Time (s)": tl, "Throttle_Pos (%)": 100.0,
                      "Iq_Feedback (A)": np.interp(tl, t, T_crank)}).to_csv(work / "log.csv", index=False)
        r = subprocess.run([str(exe), str(work / "vehicle.toml"), str(work / "log.csv"), str(work / "out.csv"),
                            "--drive-from-torque", "--step-time", repr(step), "--stop-time", repr(float(tl[-1]))],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"vdkernel failed: {r.stderr[-1500:] or r.stdout[-1500:]}")
        return pd.read_csv(work / "out.csv")
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


def compare(dm, T_peak, t_end=2.5, ramp=0.1, gear=1):
    """The same crank torque (a ramp to ``T_peak`` N m in ``ramp`` s, then held) through both models.
    Returns (launch simulator result, vdkernel DataFrame or None, {speed and distance differences})."""
    t = np.arange(0.0, t_end + 1e-9, 0.01)
    T = T_peak * np.clip(t / ramp, 0.0, 1.0)
    ours = dm.torque_response(lambda x: float(np.interp(x, t, T)), t_end, gear)
    vk = replay_torque(dm, t, T, gear)
    if vk is None:
        return ours, None, {}
    tv = vk["t"].to_numpy()
    v = np.interp(tv, ours.t, ours.ch["v"])
    s = np.interp(tv, ours.t, ours.ch["s"])
    m = tv > 0.2
    return ours, vk, {"speed_rms": float(np.sqrt(np.mean((vk["v_body"].to_numpy() - v)[m] ** 2))),
                      "speed_end": (float(v[-1]), float(vk["v_body"].iloc[-1])),
                      "distance_end": (float(s[-1]), float(vk["x_body"].iloc[-1])),
                      "wheel_speed_end": (float(ours.ch["v_wheel"][-1]),
                                          float(vk["RPM_true"].iloc[-1] * np.pi / 30 / (dm.ip * dm.dt.gears[gear - 1] * dm.dt.fd) * dm.r))}
