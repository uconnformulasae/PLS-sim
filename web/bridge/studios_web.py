"""The subsystem studios' model data: tires, brakes, chassis, gearbox, cooling and fuel (IC), electric drive and
accumulator (EV). Each ``*_studio(car, overrides)`` returns the curves a studio draws, computed by the same models the
lap simulation and the multibody car use (fsae_vd, fsae_pt, fsae_ev), with the studio's settings already applied as
overrides. Laps and endurance runs come from ``lapsim_web.run``; ``studio_sweep`` steps one input through its options.

Imported at the end of lapsim_web (its helpers are defined by then), so the browser reaches these through the same
``call(name, args)`` as everything else."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import lapsim_web as W

G = 9.80665
PSI, INCH = 6894.757, 0.0254


def _num(x, sig=5):
    return W._num(x, sig)


def _j(x, sig=5):
    return W._j(x, sig)


def _vehicle(car, objs):
    if car == "ic":
        import fsae_pt as pt
        return pt.PTVehicle(objs["vehicle"], objs["pt"])
    import fsae_ev as ev
    return ev.EVVehicle(objs["vehicle"], objs["ev"], objs["pack"])


def _setup(car, overrides):
    car = car.lower()
    objs = W._load(car, overrides)
    return car, objs, objs["vehicle"], _vehicle(car, objs)


def _safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


# --------------------------------------------------------------------------- the setup sweep, any input
def studio_sweep(car, overrides=None, key="", values=None, events=("acceleration", "skidpad", "autocross")):
    """Event times and points with one override ``key`` stepped through ``values`` (SI), the rest as given. With the
    endurance in ``events`` each row also carries the endurance summary the energy studios compare (coolant, fuel,
    state of charge, derating), and its points include the efficiency event the endurance scores."""
    car = car.lower()
    events = tuple(events)
    endu = "endurance" in events
    rows = []
    for k, val in enumerate(values or []):
        W._progress(f"Setup sweep: {key.split(':')[-1]} = {val} ({k + 1} of {len(values)})…")
        ov = dict(overrides or {})
        ov[key] = val
        r = W.run(car, ov, events=events, detail=endu, traces=False)
        ev_ = r.get("events", {})
        row = {"value": val if isinstance(val, str) else _num(val, 7), **{e: (ev_.get(e) or {}).get("time_s") for e in events},
               "points": _num(sum(float((ev_.get(e) or {}).get("points") or 0.0) for e in events + (("efficiency",) if endu else ())), 6)}
        if endu and r.get("endurance"):
            t = r["endurance"]
            col = {c: [x[i] for x in t["rows"]] for i, c in enumerate(t["columns"])}
            num = lambda c, f: _num(f([float(x) for x in col[c] if x is not None])) if col.get(c) else None  # noqa: E731
            row["endu"] = {"laps": len(t["rows"]), "coolant_max_C": num("coolant_end_C", max), "oil_max_C": num("oil_end_C", max),
                         "fan_on_%": num("fan_on_%", np.mean), "derate_%": num("derate_%", np.mean), "fuel_L": num("fuel_L", sum),
                         "fuel_left_L": num("fuel_left_L", min), "energy_kWh": num("energy_kWh", sum), "soc_end": num("soc_end", min),
                         "cell_temp_max_C": num("cell_temp_end_C", max), "motor_temp_max_C": num("motor_temp_end_C", max)}
        rows.append(row)
    return {"key": key, "events": list(events), "rows": rows}


# --------------------------------------------------------------------------- tires
TIR_LAMBDA = {"ct17_43075_LC0_rim8_mf61.tir": (8, 0.593), "ct17_43075_LC0_mf61.tir": (7, 0.525)}   # rim [in], lambda_mu (config notes)


def tire_studio(car="ic", overrides=None):
    """The MF 6.1 tire as the car uses it: lateral force against slip angle at several loads, grip against load and
    camber, the combined-slip envelope at each axle's static load, vertical stiffness against pressure and load, and
    the rim / .tir choices."""
    car, objs, cfg, veh = _setup(car, overrides)
    T, tp = veh.tire, cfg.tires
    pf, pr = veh.p_f, veh.p_r
    m = veh.m
    fz_f, fz_r = m * G * veh.ff / 2, m * G * (1 - veh.ff) / 2
    al = np.linspace(-16, 16, 129)
    loads = [250.0, 500.0, 750.0, 1000.0, 1250.0, 1500.0]
    curves = [{"Fz": fz, "Fy": _j(T.fy(np.radians(al), fz, 0.0, pf))} for fz in loads]
    gam = np.linspace(-5, 3, 33)
    fz_g = np.linspace(100, 2500, 49)
    cam0 = (float(veh.Af.static_camber()), float(veh.Ar.static_camber()))

    def ellipse(fz, p):
        fxd = float(np.asarray(T.peak_fx(fz, 0.0, p, True)))
        fxb = float(np.asarray(T.peak_fx(fz, 0.0, p, False)))
        fx = np.concatenate([np.linspace(-fxb, 0, 30, endpoint=False), np.linspace(0, fxd, 31)])
        fy, _ = T.lateral_capacity(np.full(fx.size, fz), 0.0, fx, p)
        return {"Fz": _num(fz), "Fx": _j(fx), "Fy": _j(fy), "peak_fx_drive": _num(fxd), "peak_fx_brake": _num(fxb),
                "peak_fy": _num(float(np.asarray(T.peak_fy(fz, 0.0, p))))}

    kp, kl, kr = np.asarray(tp.kt_pressures or [], float), np.asarray(tp.kt_loads or [], float), np.asarray(tp.kt_rates or [], float)
    vert = None
    if kp.size and kl.size and kr.size:
        def kt_at(p, fz):
            row = np.array([np.interp(fz, kl, kr[i]) for i in range(kp.size)])
            return float(np.interp(p, kp, row))
        vert = {"pressures": _j(kp), "loads": _j(kl), "rates": [_j(r) for r in kr],
                "front": _num(kt_at(pf, fz_f)), "rear": _num(kt_at(pf if False else pr, fz_r))}
    tir = Path(str(tp.tir_file)).name if tp.tir_file else None
    p_grip = False
    if tp.model == "mf61" and tp.tir_file:
        from fsae_vd.mf61 import load_tir
        co = load_tir(tp.tir_file)
        p_grip = any(abs(co.get(k, 0.0)) > 0 for k in ("PPY1", "PPY2", "PPY3", "PPY4", "PPX1", "PPX3"))
    rims = []
    ttc = Path(str(tp.tir_file)).parent if tp.tir_file else (W.IC / "data" / "ttc")
    for f in sorted(ttc.glob("*.tir")) if ttc.exists() else []:
        if f.name in TIR_LAMBDA:
            rim, lam = TIR_LAMBDA[f.name]
            car_rim = tp.rim_width and abs(tp.rim_width / 0.0254 - rim) < 0.05
            label = f"{rim} in rim" + (f" ({tp.rim_name} {tp.rim_diameter / 0.0254:.0f}x{tp.rim_width / 0.0254:.1f} ET{tp.rim_offset * 1e3:.0f}, the car's)" if car_rim and tp.rim_name else " (TTC rig only)" if tp.rim_width else "")
            rims.append({"file": str(f), "name": f.name, "rim_in": rim, "lambda_mu": lam, "label": label})
    wheel = None
    if tp.rim_diameter:
        from fsae_vd import wheel as wl, hardpoints as hp
        wheel = {**{k: (_num(v) if isinstance(v, (int, float)) else v) for k, v in wl.rim(tp).items()}, "spin_inertia": _num(wl.rim_spin_inertia(tp)),
                 "inertia": {"front": _j(wl.breakdown(cfg, True)), "rear": _j(wl.breakdown(cfg, False, veh))}, "fit": {}}
        for which in ("front", "rear"):
            f = getattr(cfg, which).hardpoint_file
            if f and Path(f).exists():
                fit = wl.rim_fit(hp.Corner(hp.load_optimumk_csv(f), front=which == "front"), tp)
                wheel["fit"][which] = _j(fit) if fit else None
    return {"car": car, "model": tp.model, "tir_file": tir, "lambda_mu": _num(tp.lambda_mu), "mux_over_muy": _num(tp.mux_over_muy),
            "radius": _num(tp.tire_radius), "width": _num(tp.width), "pressure_front": _num(pf), "pressure_rear": _num(pr),
            "pressure_moves_grip": bool(p_grip), "static": {"Fz_front": _num(fz_f), "Fz_rear": _num(fz_r), "camber_front": _num(cam0[0]), "camber_rear": _num(cam0[1])},
            "alpha_deg": _j(al), "curves": curves,
            "camber": {"gamma_deg": _j(gam), "mu_front": _j(T.mu(np.full(gam.size, fz_f), gam, pf)), "mu_rear": _j(T.mu(np.full(gam.size, fz_r), gam, pr))},
            "load": {"Fz": _j(fz_g), "mu": _j(T.mu(fz_g, 0.0, pf)), "Fy_peak": _j(T.peak_fy(fz_g, 0.0, pf)),
                     "C_alpha_N_per_deg": _j(np.radians(1.0) * np.asarray(T.cornering_stiffness(fz_g, 0.0, pf)))},
            "combined": {"front": ellipse(fz_f, pf), "rear": ellipse(fz_r, pr)}, "vertical": vert,
            "wheel": wheel, "options": {"rims": rims, "pressures": _j(np.arange(8.0, 14.01, 0.5) * PSI)}}


# --------------------------------------------------------------------------- brakes
def _max_decel(veh, bias, v):
    """Tire-limited deceleration [m/s^2] at speed v with the brake force split ``bias`` front, and which axle limits."""
    ff_, fr_, D = (float(np.asarray(x)) for x in veh.aero(float(v)))
    tire = veh.tire

    def ok(a):
        wf = veh.m * G * veh.ff + veh.m * a * veh.h / veh.L + ff_
        wr = veh.m * G * (1 - veh.ff) - veh.m * a * veh.h / veh.L + fr_
        if wr <= 0:
            return False, "rear"
        need = max(veh.m * a - D, 0.0)
        capf = 2 * float(np.asarray(tire.peak_fx(wf / 2, 0.0, veh.p_f, False)))
        capr = 2 * float(np.asarray(tire.peak_fx(wr / 2, 0.0, veh.p_r, False)))
        if bias * need > capf:
            return False, "front"
        if (1 - bias) * need > capr:
            return False, "rear"
        return True, ""
    lo, hi, lim = 0.0, 4.0 * G, "front"
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        good, which = ok(mid)
        if good:
            lo = mid
        else:
            hi, lim = mid, which
    return lo, lim


def brake_studio(car="ic", overrides=None):
    """The brakes as the car uses them: the hydraulic torque per bar and the rear/front pressure relation, the force
    share against the ideal split, the tire-limited deceleration and which axle locks first against the bias, a stop
    from 100 km/h with line pressures and rotor heat, and repeated stops (fade)."""
    from fsae_vd import brakes as B
    car, objs, cfg, veh = _setup(car, overrides)
    b = cfg.brakes
    bias = float(b.front_bias if b.front_bias is not None else 0.6)
    out = {"car": car, "bias": _num(bias), "mass_kg": _num(veh.m), "cg_height": _num(veh.h), "wheelbase": _num(veh.L),
           "front_weight": _num(veh.ff), "tire_radius": _num(cfg.tires.tire_radius),
           "hardware": _safe(B.hardware_summary, cfg),
           "settings": {"front_bias": _num(bias), "rear_pressure_ratio": _num(b.rear_pressure_ratio), "rear_pressure_offset_bar": _num((b.rear_pressure_offset or 0) / 1e5),
                        "rotor_mass_front": _num(b.rotor_mass_front), "rotor_mass_rear": _num(b.rotor_mass_rear), "rotor_radius_front": _num(b.rotor_radius_front),
                        "rotor_outer_radius_front": _num(b.rotor_outer_radius_front), "rotor_thickness_front": _num(b.rotor_thickness_front),
                        "pad_area_front": _num(b.pad_area_front)},
           "options": {"bias": _j(np.round(np.arange(0.50, 0.7001, 0.025), 3))}}
    g = np.linspace(0.0, 2.0, 41)
    bal = {"decel_g": _j(g), "ideal_static": _j(B.ideal_front_fraction(veh, g)), "ideal_15": _j(B.ideal_front_fraction(veh, g, 15.0)),
           "ideal_25": _j(B.ideal_front_fraction(veh, g, 25.0))}
    try:
        pf = np.array([B.line_pressure_for(veh, float(x), 15.0)[0] for x in g])
        bal["p_front_bar"] = _j(pf / 1e5)
        bal["p_rear_bar"] = _j(B.rear_pressure(cfg, pf) / 1e5)
        bal["hydraulic_share"] = _j(np.where(pf > 0, B.force_fraction_front(cfg, np.maximum(pf, 1.0)), np.nan))
        kf, kr = B._gains(cfg)
        out["gains_Nm_per_bar"] = {"front": _num(kf * 1e5), "rear": _num(kr * 1e5)}
    except Exception as e:  # noqa: BLE001
        bal["error"] = f"{type(e).__name__}: {e}"
    out["balance"] = bal
    bs = np.linspace(0.40, 0.80, 33)
    md = {}
    for v in (10.0, 20.0, 30.0):
        r = [_max_decel(veh, float(x), v) for x in bs]
        md[str(int(v))] = {"decel_g": _j([a / G for a, _ in r], 4), "limit": [w for _, w in r]}
    out["max_decel"] = {"bias": _j(bs, 4), "by_speed": md}
    best = {v: float(bs[int(np.argmax(md[v]["decel_g"]))]) for v in md}
    out["best_bias"] = {k: _num(x, 4) for k, x in best.items()}
    # a stop from 100 km/h at the tire limit with this bias: line pressure, rotor power and temperature
    try:
        dt, v, t = 0.01, 100 / 3.6, 0.0
        rows = []
        while v > 0.3 and t < 10:
            a, lim = _max_decel(veh, bias, v)
            p_f, p_r = B.line_pressure_for(veh, a / G, v)
            rows.append((t, v, a / G, p_f / 1e5, p_r / 1e5, lim))
            v -= a * dt
            t += dt
        ts, vs, ag, pfb, prb, lims = (np.array([r[i] for r in rows]) for i in range(6))
        Pf, Pr = B.wheel_brake_power(cfg, vs, pfb * 1e5, prb * 1e5)
        rf, rr = B.rotors(cfg)
        Tf = B.rotor_temperature(ts, Pf, vs, rf, 25.0, 25.0)
        Tr = B.rotor_temperature(ts, Pr, vs, rr, 25.0, 25.0)
        i = W._pick(len(ts), 300)
        out["stop"] = {"t": _j(ts[i], 4), "v": _j(vs[i], 4), "decel_g": _j(ag[i], 4), "p_front_bar": _j(pfb[i], 4), "p_rear_bar": _j(prb[i], 4),
                       "P_front_kW": _j(Pf[i] / 1e3, 4), "P_rear_kW": _j(Pr[i] / 1e3, 4), "T_front_C": _j(Tf[i], 4), "T_rear_C": _j(Tr[i], 4),
                       "limit": [str(x) for x in lims[i]], "time_s": _num(ts[-1], 4), "distance_m": _num(float(np.sum(vs) * dt), 4),
                       "rear_rotor_assumed": bool(getattr(rr, "rear_assumed", False))}
    except Exception as e:  # noqa: BLE001
        out["stop"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        df, peaks = B.repeated_stops(veh, 100 / 3.6, 30 / 3.6, n=12, decel_g=1.4, accel_g=0.6)
        i = W._pick(len(df), 500)
        out["repeated"] = {"t": _j(df["t"].to_numpy()[i], 4), "v": _j(df["v"].to_numpy()[i], 4), "T_front_C": _j(df["T_front_C"].to_numpy()[i], 4),
                           "T_rear_C": _j(df["T_rear_C"].to_numpy()[i], 4), "peak_front_C": _j(peaks["T_front_C"].to_numpy(), 4),
                           "peak_rear_C": _j(peaks["T_rear_C"].to_numpy(), 4)}
    except Exception as e:  # noqa: BLE001
        out["repeated"] = {"error": f"{type(e).__name__}: {e}"}
    return out


# --------------------------------------------------------------------------- chassis
def chassis_studio(car="ic", overrides=None):
    """Mass, center of gravity and corner weights, the wheel loads through lateral and longitudinal acceleration (the
    lap model's own load transfer: roll, pitch, anti geometry, aero), the frame's torsional stiffness against the
    suspension's roll stiffness, and the grip limit the mass and CG give."""
    car, objs, cfg, veh = _setup(car, overrides)
    ms = cfg.mass
    m = veh.m
    lf = float(ms.left_weight_fraction or 0.5)
    W_ = m * G
    corners = {"fl": W_ * veh.ff * lf, "fr": W_ * veh.ff * (1 - lf), "rl": W_ * (1 - veh.ff) * lf, "rr": W_ * (1 - veh.ff) * (1 - lf)}
    v = 15.0
    ay = np.linspace(0.0, 1.8, 37) * G
    st = veh.state(np.full(ay.size, v), np.zeros(ay.size), ay, _need_tire=False)
    lat = {"ay_g": _j(ay / G, 4), **{k: _j(st["Fz"][k]) for k in ("fo", "fi", "ro", "ri")}, "roll_deg": _j(np.asarray(st["roll_deg"], float), 4) if "roll_deg" in st else None}
    ax = np.linspace(-1.6, 1.0, 37) * G
    st2 = veh.state(np.full(ax.size, v), ax, np.zeros(ax.size), _need_tire=False)
    lon = {"ax_g": _j(ax / G, 4), "front": _j(st2["Fz"]["fo"] + st2["Fz"]["fi"]), "rear": _j(st2["Fz"]["ro"] + st2["Fz"]["ri"])}
    t_avg = 0.5 * (veh.tf + veh.tr)
    out = {"car": car, "mass_kg": _num(m), "mass_no_driver": _num(ms.mass_no_driver), "driver_mass": _num(ms.driver_mass),
           "front_weight": _num(veh.ff), "left_weight": _num(lf), "cg_height": _num(veh.h), "cg_height_static": _num(ms.cg_height),
           "wheelbase": _num(veh.L), "track_front": _num(veh.tf), "track_rear": _num(veh.tr), "cg_to_front_axle": _num(veh.a),
           "unsprung_front": _num(veh.mu_f), "unsprung_rear": _num(veh.mu_r), "sprung_mass": _num(veh.ms), "speed": _num(v),
           "corners_N": {k: _num(x) for k, x in corners.items()},
           "transfer_per_g": {"lateral_N": _num(m * G * veh.h / t_avg), "longitudinal_N": _num(m * G * veh.h / veh.L)},
           "lateral": lat, "longitudinal": lon}
    try:
        sus = W._suspension(veh)
        rows = {r[0]: r for r in sus["axles"]["rows"]}
        tot = rows.get("roll stiffness total incl. tire [N*m/deg]")
        kf, kr = (float(tot[1]), float(tot[2])) if tot else (None, None)
        out["suspension"] = {"car": sus.get("car"), "roll_front": _num(kf), "roll_rear": _num(kr)}
    except Exception as e:  # noqa: BLE001
        out["suspension"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        fr = W.frame_eval((overrides or {}).get("geom:frame"), cfg, car)
        out["frame"] = {k: fr.get(k) for k in ("mass", "k_per_deg", "cg", "count", "length", "use_stiffness", "stiffness_error", "sizes")}
    except Exception as e:  # noqa: BLE001
        out["frame"] = {"error": f"{type(e).__name__}: {e}"}
    out["ggv"] = W._ggv(veh.traction_ggv())
    out["options"] = {"front_weight": _j(np.round(np.arange(0.46, 0.6001, 0.01), 3)), "cg_height": _j(np.round(np.arange(9.0, 13.01, 0.5) * INCH, 5)),
                      "mass_no_driver": _j(np.round(float(ms.mass_no_driver) + np.arange(-15, 15.1, 5.0), 2))}
    return out


# --------------------------------------------------------------------------- gearbox and final drive (IC)
def gear_studio(car="ic", overrides=None):
    """The IC driveline: primary, six gears, chain and sprockets to the diff. Overall ratio and road speed at the rev
    limit in each gear, tractive force per gear against the road load with the shift points, the loss in each stage
    and the chain tension in each gear at the engine's peak torque."""
    car, objs, cfg, veh = _setup("ic", overrides)
    ptc = objs["pt"]
    dt = veh.dt
    p = W.preview("ic", overrides, blocks=("powertrain",))["blocks"].get("powertrain", {})
    fd, gb = ptc.final_drive, ptc.gearbox
    eng = p.get("engine", {})
    es = p.get("engine_summary", {})
    t_pk, rpm_pk = float(es.get("peak_torque_Nm") or 50.0), float(es.get("at_rpm") or 9000.0)
    stages, chain = [], []
    pitch = float(fd.chain_pitch or 0.015875)
    r_cs = pitch / (2 * math.sin(math.pi / max(int(fd.front_sprocket), 3)))
    for k in range(1, len(gb.gear_ratios) + 1):
        try:
            _, L = dt.transmit(np.array([t_pk]), np.array([rpm_pk]), np.array([k]))
            loss = {a: _num(float(np.asarray(b).ravel()[0])) for a, b in L.losses.items()}
            pin, pout = float(np.asarray(L.power_in).ravel()[0]), float(np.asarray(L.power_out).ravel()[0])
            stages.append({"gear": k, "losses_W": loss, "power_in_W": _num(pin), "power_out_W": _num(pout), "efficiency": _num(pout / max(pin, 1e-9), 4)})
        except Exception as e:  # noqa: BLE001
            stages.append({"gear": k, "error": f"{type(e).__name__}: {e}"})
        T_cs = t_pk * gb.primary_ratio * gb.gear_ratios[k - 1]
        ten = T_cs / r_cs
        chain.append({"gear": k, "T_countershaft_Nm": _num(T_cs), "tension_N": _num(ten),
                      "safety_factor": _num(float(fd.chain_tensile_strength) / ten if fd.chain_tensile_strength else None, 3)})
    # the upshifts: the rpm each one is made at (gearbox.shift_rpm: one for all, one each, or the optimum), the optimum
    # beside it, the road speed, the rpm the next gear picks up at and the pull at the tires just before and after
    shifts = []
    try:
        resist = getattr(veh, "resist_drive", veh.resist)
        used = dt.shift_rpms(veh.m, lambda v: resist(v))
        best = dt.optimal_shift_rpm(veh.m, lambda v: resist(v))
        for k, (ru, rb) in enumerate(zip(used, best), start=1):
            v = float(dt.v_at(ru, k))
            f0, f1 = (float(np.asarray(dt.wheel_force_wot(np.array([v]), g, None, launch=False)).ravel()[0]) for g in (k, k + 1))
            shifts.append({"from": k, "to": k + 1, "rpm": _num(ru), "best_rpm": _num(rb), "v": _num(v), "v_best": _num(float(dt.v_at(rb, k))),
                           "rpm_after": _num(float(ru) * gb.gear_ratios[k] / gb.gear_ratios[k - 1]), "pull_before_N": _num(f0), "pull_after_N": _num(f1)})
    except Exception as e:  # noqa: BLE001
        shifts = [{"error": f"{type(e).__name__}: {e}"}]
    rl = float(ptc.engine.rev_limit)
    shift_opts = sorted({float(x) for x in range(8000, int(rl) + 1, 500)} | {rl})
    return {"car": "ic", "primary": _num(gb.primary_ratio), "gears": _j(gb.gear_ratios), "front_sprocket": int(fd.front_sprocket), "rear_sprocket": int(fd.rear_sprocket),
            "shifts": shifts,
            "final": _num(fd.rear_sprocket / fd.front_sprocket, 5), "rev_limit": _num(ptc.engine.rev_limit), "tire_radius": _num(dt.r),
            "upshift_time": _num(gb.upshift_time), "downshift_time": _num(gb.downshift_time), "shift_rpm": _shift_setting(gb.shift_rpm), "lowest_running_gear": int(gb.lowest_running_gear),
            "chain_pitch": _num(pitch), "chain_tensile_N": _num(fd.chain_tensile_strength), "r_countershaft": _num(r_cs),
            "engine": {k: eng.get(k) for k in ("rpm", "torque", "power")}, "engine_summary": es, "gears_table": p.get("gears"), "traction": p.get("traction"),
            "stages": stages, "chain": chain,
            "options": {"front_sprocket": list(fd.front_sprocket_options or [fd.front_sprocket]), "rear_sprocket": sorted(set(list(fd.rear_sprocket_options or []) + list(range(28, 37)))),
                        "upshift_time": [0.05, 0.07, 0.09, 0.12, 0.15], "lowest_running_gear": [1, 2], "shift_rpm": shift_opts}}


def _shift_setting(s):
    """gearbox.shift_rpm as JSON: None, a number, or a list with one entry per upshift (None = that shift's optimum)."""
    if isinstance(s, (list, tuple, np.ndarray)):
        return [None if x is None else _num(x) for x in s]
    return _num(s)


# --------------------------------------------------------------------------- cooling and fuel (IC)
def cool_studio(car="ic", overrides=None):
    """The IC engine's cooling: radiator heat rejection against speed with the fan off and on (crossflow e-NTU, the
    model the endurance run integrates), the thermostat, the share of fuel energy that goes to the coolant and oil,
    and the fuel system (tank, fill, injector, fuel energy)."""
    from fsae_pt.thermal import Thermal
    car, objs, cfg, veh = _setup("ic", overrides)
    ptc = objs["pt"]
    c = ptc.cooling
    th = Thermal(ptc)
    v = np.linspace(0.0, 32.0, 65)
    Tc = float(c.fan_on_temp)
    q_off = np.array([th.radiator(Tc, x, 9000.0, False)[0] for x in v])
    q_on = np.array([th.radiator(Tc, x, 9000.0, True)[0] for x in v])
    air = np.array([th.radiator(Tc, x, 9000.0, False)[1] for x in v])
    tc = np.linspace(60.0, 115.0, 56)
    p = W.preview("ic", overrides, blocks=("powertrain",))["blocks"].get("powertrain", {})
    eng = p.get("engine", {})
    rpm, pw, bsfc = (np.asarray(eng.get(k) or [], float) for k in ("rpm", "power", "bsfc_g_kwh"))
    fuel_kw = pw * bsfc / 3600.0 * 43.0 / 1000.0 if pw.size and bsfc.size else np.array([])     # g/kWh x kW -> g/s x 43 kJ/g
    fu = ptc.fuel
    return {"car": "ic", "ambient_C": _num(th.T_amb), "core_m2": _num(th.A), "v": _j(v, 4), "Q_rad_fan_off_kW": _j(q_off / 1e3, 4), "Q_rad_fan_on_kW": _j(q_on / 1e3, 4),
            "air_m3_s": _j(air, 4), "at_coolant_C": _num(Tc),
            "thermostat": {"T_C": _j(tc, 4), "open": _j(th.thermostat(tc), 4)},
            "engine": {"rpm": _j(rpm), "power_kW": _j(pw), "fuel_power_kW": _j(fuel_kw), "to_coolant_kW": _j(fuel_kw * c.heat_to_coolant), "to_oil_kW": _j(fuel_kw * c.heat_to_oil)},
            "settings": {k: (getattr(c, k) if isinstance(getattr(c, k), str) else _num(getattr(c, k))) for k in
                         ("core_width", "core_height", "ua_ref", "air_flow_ref", "duct_ratio", "fan_flow", "fan_power", "fan_on_temp", "fan_off_temp",
                          "thermostat_open", "thermostat_full", "pump_type", "pump_flow", "heat_to_coolant", "heat_to_oil", "thermal_mass_coolant",
                          "thermal_mass_oil", "oil_to_coolant_ua", "start_temp", "radiator")},
            "fuel": {"type": fu.type, "tank_L": _num(fu.tank_volume * 1e3), "start_fill_L": _num(fu.start_fill * 1e3),
                     "binder_endurance_L": _num((fu.endurance_fuel_normal or 0) * 1e3), "binder_endurance_tune_L": _num((fu.endurance_fuel_endurance_tune or 0) * 1e3),
                     "injectors": str(fu.injectors)},
            "options": {"duct_ratio": [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5], "core_width": _j(np.round(np.arange(0.22, 0.381, 0.04), 3)),
                        "fan_on_temp": [88, 92, 95, 98, 102, 105], "start_fill": _j(np.round(np.arange(4.0, fu.tank_volume * 1e3 + 1e-6, 0.2) / 1e3, 6))}}


# --------------------------------------------------------------------------- electric drive (EV)
def edrive_studio(car="ev", overrides=None):
    """The EV motor(s) and inverter(s): torque and power against motor speed at full, half and low charge (the corner
    speed moves with the pack voltage), the inverter current limit and the strategy's torque and power limits, the
    efficiency map, and the tractive force each reduction ratio gives against the road load. The drivetrain layout
    (one motor through the chain and differential, two rear hub motors, four hub motors) is a setting: motor, inverter,
    ratio and efficiency are those of the layout in use (one motor of it), and ``layouts`` compares the three on this
    car (mass, the force all motors give together, top speed, the weight on the driven wheels)."""
    import fsae_ev as ev
    car, objs, cfg, veh = _setup("ev", overrides)
    evc = objs["ev"]
    ep = veh.ep
    mo, pack = ep.motor, ep.pack
    mc, ic, hub = ep.mc, ep.ic, ep.hub
    rpm = np.linspace(0.0, float(mc.max_rpm), 131)
    env = {}
    for s in (1.0, 0.5, 0.15):
        vdc = float(pack.voc(s, 25.0))
        tq = np.asarray(mo.torque_limit(rpm, vdc)[0], float)          # (torque, limiting code)
        env[f"{s:.2f}"] = {"soc": s, "vdc": _num(vdc), "torque": _j(tq), "power_kW": _j(tq * rpm * math.pi / 30 / 1e3)}
    p = W.preview("ev", overrides, blocks=("powertrain",))["blocks"].get("powertrain", {})
    st = evc.strategy
    plim = float(ep.power_limit())
    # tractive force at the wheels for each ratio option, all motors together (full charge, power limit at the
    # accumulator ~ motor + inverter losses ignored)
    v = np.linspace(0.5, 40.0, 80)
    ratios = sorted(set([float(x) for x in ((evc.hub.ratio_options if hub else evc.drivetrain.ratio_options) or [])] + [float(ep.G)]))
    vdc = float(pack.voc(0.9, 25.0))
    trac = []
    for G_ in ratios:
        r_ = v / ep.r * G_ * 30 / math.pi
        tq = np.where(r_ <= mc.max_rpm, np.asarray(mo.torque_limit(np.minimum(r_, mc.max_rpm), vdc)[0], float), 0.0)
        if st.torque_limit:
            tq = np.minimum(tq, float(st.torque_limit))
        F = ep.n * tq * G_ * ep.eta / ep.r
        F = np.minimum(F, plim * 0.9 * ep.eta / v)
        trac.append({"ratio": _num(G_), "force": _j(F), "v_top_kph": _num(mc.max_rpm * math.pi / 30 / G_ * ep.r * 3.6)})
    res = np.array([float(veh.resist(x)) for x in v]) if hasattr(veh, "resist") else None
    # the three layouts on this car: the lap simulation's own force table and mass changes for each
    lays = []
    for lay in ev.LAYOUTS:
        if lay == ep.layout:
            vh = veh
        else:
            e2 = evc.copy()
            e2.drivetrain.layout = lay
            vh = ev.EVVehicle(objs["vehicle"], e2, objs["pack"])
        T = vh.tables0
        nf, nr = vh.ep.nf, vh.ep.nr
        lays.append({"layout": lay, "name": ev.LAYOUT_NAMES[lay], "front_motors": nf, "rear_motors": nr, "mass_kg": _num(vh.m),
                     "front_weight_%": _num(100 * vh.ff), "cg_height_mm": _num(1e3 * vh.h),
                     "unsprung_front_kg": _num(vh.mu_f), "unsprung_rear_kg": _num(vh.mu_r),
                     "driven_weight_%": _num(100.0 if nf else 100 * (1 - vh.ff)), "ratio": _num(vh.ep.G),
                     "motor": str(vh.ep.mc.name), "motor_peak_torque": _num(vh.ep.mc.peak_torque),
                     "force": _j(np.interp(v, T.v, T.F)), "peak_force_N": _num(float(T.F.max())),
                     "peak_power_kW": _num(float(np.max(T.P_acc)) / 1e3), "v_top_kph": _num(3.6 * T.v_top),
                     "regen_force_N": _num(float(vh.tables(ev.PackState(0.6, 25.0)).F_regen.max()))})
    h = evc.hub
    return {"car": "ev", "layout": ep.layout, "motors": ep.n, "front_motors": ep.nf, "rear_motors": ep.nr, "hub": bool(hub),
            "layouts": lays, "layout_notes": [str(x) for x in veh.layout_notes], "mass_kg": _num(veh.m),
            "torque_vectoring": _num(h.torque_vectoring), "front_torque_share": _num(h.front_torque_share),
            "motor": {k: (getattr(mc, k) if isinstance(getattr(mc, k), str) else _num(getattr(mc, k))) for k in
                      ("name", "peak_torque", "continuous_torque", "peak_power", "max_rpm", "corner_rpm", "rated_voltage", "kt", "phase_resistance",
                       "rotor_inertia", "derate_start_temp", "derate_end_temp", "coolant_temp")},
            "inverter": {k: (getattr(ic, k) if isinstance(getattr(ic, k), str) else _num(getattr(ic, k)))
                         for k in ("name", "max_phase_current", "max_dc_current", "min_dc_voltage", "loss_const", "loss_per_amp")},
            "ratio": _num(ep.G), "efficiency": _num(ep.eta), "tire_radius": _num(ep.r), "power_limit_kW": _num(plim / 1e3),
            "torque_limit": _num(st.torque_limit),
            "regen": {"enabled": bool(evc.regen.enabled), "max_torque": _num(ep.regen_torque), "max_power_kW": _num(evc.regen.max_power / 1e3)},
            "rpm": _j(rpm), "envelope": env, "inverter_torque": _num(mc.kt * ic.max_phase_current),
            "efficiency_map": p.get("efficiency_map"), "v": _j(v, 4), "traction": trac, "resistance": _j(res) if res is not None else None,
            "options": {"ratio": _j(ratios), "layout": list(ev.LAYOUTS),
                        "torque_limit": [None, 10, 12, 15, 18, 21] if hub else [None, 120, 150, 180, 200, 230],
                        "regen_torque": [0, 5, 10, 15, 21] if hub else [0, 40, 60, 80, 100, 120],
                        "torque_vectoring": [0, 0.25, 0.5, 0.75, 1.0], "front_torque_share": [None, 0.2, 0.3, 0.4, 0.5]}}


# --------------------------------------------------------------------------- accumulator (EV)
def pack_studio(car="ev", overrides=None):
    """The EV accumulator as the lap simulation uses it: cells, series and parallel count, capacity and energy, the
    pack's open-circuit voltage against charge, the sag resistance, terminal voltage against current, and the most
    power it can give at each charge (current limit, minimum cell voltage, the rules' power limit)."""
    car, objs, cfg, veh = _setup("ev", overrides)
    evc, bcfg = objs["ev"], objs["pack"]
    ep = veh.ep
    pk = ep.pack
    soc = np.linspace(0.0, 1.0, 51)
    voc = np.array([float(pk.voc(s, 25.0)) for s in soc])
    R = float(pk.r_sag(25.0))
    i_lim = float(pk.discharge_current_limit(25.0))
    v_min = pk.ns * float(np.asarray(pk.v_min).ravel()[0]) if np.ndim(pk.v_min) else pk.ns * float(pk.v_min)
    pmax = []
    for e in voc:
        i_v = max((e - v_min) / max(R, 1e-6), 0.0)
        i_p = e / (2 * max(R, 1e-6))
        i = min(i_lim, i_v, i_p)
        pmax.append(e * i - i * i * R)
    cur = np.linspace(0.0, max(i_lim, 50.0), 41)
    vi = {f"{s:.1f}": _j(np.maximum(float(pk.voc(s, 25.0)) - cur * R, 0.0)) for s in (0.9, 0.5, 0.2)}
    temps = np.linspace(0.0, 60.0, 13)
    try:
        r_t = [_num(float(pk.r_sag(float(t)))) for t in temps]
    except Exception:  # noqa: BLE001
        r_t = None
    try:
        cell = getattr(bcfg, "cell", None)
        cell_name = getattr(cell, "name", None) or getattr(bcfg, "name", None)
    except Exception:  # noqa: BLE001
        cell_name = None
    lim = pk.lim
    return {"car": "ev", "cell": str(cell_name) if cell_name else None, "series": pk.ns, "parallel": pk.npar, "cells": pk.ns * pk.npar,
            "capacity_Ah": _num(pk.q / 3600.0), "energy_kWh": _num(pk.nominal_energy / 3.6e6), "R_sag_ohm": _num(R, 4), "R_ic_ohm": _num(pk.r_ic, 4),
            "i_discharge_A": _num(i_lim), "v_min_pack": _num(v_min), "v_max_pack": _num(float(pk.voc(1.0, 25.0))), "rules_power_kW": _num(lim.max_power / 1e3),
            "power_limit_kW": _num(ep.power_limit() / 1e3), "endurance_power_limit_kW": _num(ep.power_limit(True) / 1e3),
            "cell_limits": {k: _num(getattr(lim, k)) for k in ("i_dis_peak", "i_chg_peak", "cell_t_max", "cell_t_derate", "cell_t_min_charge") if hasattr(lim, k)},
            "start_soc": _num(evc.accumulator.start_soc), "soc_min": _num(evc.accumulator.soc_min), "aux_W": _num(evc.lv.aux_power),
            "regen": {"enabled": bool(evc.regen.enabled), "max_power_kW": _num(evc.regen.max_power / 1e3), "max_soc": _num(evc.regen.max_soc)},
            "soc": _j(soc, 4), "voc": _j(voc), "p_max_kW": _j(np.array(pmax) / 1e3), "current": _j(cur), "v_at_current": vi,
            "temps_C": _j(temps), "R_vs_temp": r_t,
            "options": {"endurance_power_limit": _j(np.arange(20, 81, 5) * 1e3), "start_soc": [0.8, 0.85, 0.9, 0.95, 0.98, 1.0],
                        "regen_power": _j(np.array([0, 10, 20, 30, 40]) * 1e3)}}


def studio_values(car="ic", overrides=None, keys=()):
    """The current value of each override key (``vehicle:...``, ``pt:...``, ``ev:...``) with the overrides applied."""
    objs = W._load(car.lower(), overrides)
    out = {}
    for k in keys or ():
        try:
            v = W._get(objs, k)
        except (AttributeError, KeyError, TypeError):
            v = None
        if isinstance(v, (bool, str)) or v is None:
            out[k] = v
        elif isinstance(v, (int, float, np.floating, np.integer)):
            out[k] = _num(float(v), 7)
        elif isinstance(v, (list, tuple)) and all(x is None or isinstance(x, (int, float, np.floating, np.integer)) for x in v):
            out[k] = [None if x is None else _num(float(x), 7) for x in v]     # a setting with one value per item (the shift rpm of each upshift)
        else:
            out[k] = None
    return out


# --------------------------------------------------------------------------- aero
CFD_STATES = {"base": (0.0, 0.0, 0.0), "heave": (15.0, 15.0, 0.0), "pitch": (10.0, -10.0, 0.0), "yaw": (0.0, 0.0, 5.0)}  # drop f / r [mm], sideslip [deg]
WING_ELEMENTS = {"front_wing": ("F1", "F2", "F3"), "rear_wing": ("R1", "R2", "R3", "R4")}


def _wing_sections(angles, speed, rho):
    """Each wing's span zones solved with the 2-D panel method (as they sit on the car, in ground effect) at the CAD
    angles and with ``angles`` = {wing: {"main": deg, "flap": deg}} added (main: the first element, flap: the rest,
    trailing edge up = more wing). The downforce ratio of the whole span sets k_lift; the drag that follows CL^2
    sets k_drag."""
    out = {}
    for wing in WING_ELEMENTS:
        a = (angles or {}).get(wing) or {}
        zones, base_t, new_t = [], 0.0, 0.0
        for z in W.wing_zones():
            if z["wing"] != wing:
                continue
            d = {n: float(a.get("main", 0.0) if k == 0 else a.get("flap", 0.0)) for k, n in enumerate(z["elements"])}
            b0 = W.wing_stack(z["elements"], speed, rho)
            b1 = W.wing_stack(z["elements"], speed, rho, d_angle=d) if any(d.values()) else b0
            base_t += float(b0["downforce_N_per_m"]) * z["width"]
            new_t += float(b1["downforce_N_per_m"]) * z["width"]
            zones.append({"y": z["y"], "width": z["width"], "elements": z["elements"], "d_angle": d, "base": b0, "design": b1})
        out[wing] = {"zones": zones, "downforce_2d_N": _num(new_t), "downforce_2d_base_N": _num(base_t),
                     "ratio": _num(new_t / base_t if base_t else 1.0, 5), "angles": {"main": float(a.get("main", 0.0)), "flap": float(a.get("flap", 0.0))}}
    return out


def aero_studio(car="ic", overrides=None, angles=None):
    """The aero map and every load behind it. The lap's component model (fsae_vd.aero, calibrated to the coast-down
    and then changed by the studio's settings) on a grid of front and rear drop from the ride height the aero data
    was taken at, against sideslip and roll, and the ride height the car settles at with speed; the model at the
    four CFD states (for the CFD comparison on the page); each part of the model (downforce, drag, side force, center
    of pressure, ground clearance) and the wing sections from the panel method at ``angles``."""
    car, objs, cfg, veh = _setup(car, overrides)
    am = veh.aero_model
    A = cfg.aero
    v = 20.1                                                  # the CFD runs' speed
    q = 0.5 * am.rho * v ** 2
    dz0f, dz0r = float(am.dz0_front), float(am.dz0_rear)
    ev = lambda zf, zr, phi=0.0, beta=0.0, detail=False: am.evaluate(v, np.asarray(zf) - dz0f, np.asarray(zr) - dz0r,  # noqa: E731
                                                                    np.radians(phi), np.radians(beta), detail=detail)
    # map: drop from the aero reference ride height [mm], + = lower
    hf = np.arange(-25.0, 25.01, 2.5)
    hr = np.arange(-25.0, 25.01, 2.5)
    ZF, ZR = np.meshgrid(hf / 1e3, hr / 1e3)                  # [rear][front]
    E = ev(ZF, ZR)
    F = np.asarray(E["F"])
    grid = {"front_mm": _j(hf), "rear_mm": _j(hr), "ClA": _j(F / q, 4), "CdA": _j(np.asarray(E["D"]) / q, 4),
            "front_share": _j(np.asarray(E["F_front"]) / np.where(np.abs(F) > 1e-9, F, np.nan), 4),
            "LD": _j(F / np.asarray(E["D"]), 4)}
    # sideslip and roll at the car's static ride height
    bet = np.linspace(-10, 10, 41)
    Eb = ev(dz0f, dz0r, 0.0, bet)
    yaw = {"beta_deg": _j(bet), "ClA": _j(np.asarray(Eb["F"]) / q, 4), "CdA": _j(np.asarray(Eb["D"]) / q, 4), "CyA": _j(np.asarray(Eb["Fy"]) / q, 4),
           "yaw_moment_Nm": _j(np.asarray(Eb["Mz"]), 3)}
    phis = np.linspace(0, 3, 13)
    Er = ev(dz0f, dz0r, phis)
    roll = {"roll_deg": _j(phis), "ClA": _j(np.asarray(Er["F"]) / q, 4), "roll_moment_Nm": _j(np.asarray(Er["Mx"]), 3)}
    # the ride the car settles at in a straight line, against speed (springs + tires against the aero load)
    vs = np.linspace(5, 35, 13)
    try:
        st = veh._aero_state(vs, np.zeros_like(vs), np.zeros_like(vs))
        ride = {"v": _j(vs), "front_mm": _j(1e3 * (np.asarray(st["heave_front"]) + dz0f), 3), "rear_mm": _j(1e3 * (np.asarray(st["heave_rear"]) + dz0r), 3),
                "downforce_N": _j(np.asarray(st["aero"]["F"])), "drag_N": _j(np.asarray(st["aero"]["D"]))}
    except Exception as e:                                    # noqa: BLE001
        ride = {"error": str(e)}
    # the model at the CFD states (the page compares it with the saved runs)
    cfd = {}
    for k, (f_, r_, b_) in CFD_STATES.items():
        e = ev(f_ / 1e3, r_ / 1e3, 0.0, b_, detail=True)
        cfd[k] = {"ClA": _num(float(e["F"]) / q, 4), "CdA": _num(float(e["D"]) / q, 4), "front_share": _num(float(e["F_front"]) / float(e["F"]), 4),
                  "downforce_N": _num(float(e["F"])), "drag_N": _num(float(e["D"])), "side_N": _num(float(e["Fy"])),
                  "parts": {n: {"down": _num(float(c["F"])), "drag": _num(float(c["D"])), "side": _num(float(c["Fy"]))} for n, c in e["comps"].items()}}
    # each part of the model at the car's static ride height
    e0 = ev(dz0f, dz0r, detail=True)
    parts = []
    for c in am.comps:
        d = e0["comps"].get(c.name, {})
        parts.append({"name": c.name, "ClA": _num(c.ClA, 4), "CdA": _num(c.CdA, 4), "x_from_front_axle": _num(c.x, 4), "z": _num(c.z, 4),
                      "span": _num(c.span, 4), "chord": _num(c.chord, 4), "k_lift": _num(c.k_lift, 4), "k_drag": _num(c.k_drag, 4),
                      "down_N": _num(float(d.get("F", np.nan))), "drag_N": _num(float(d.get("D", np.nan))),
                      "clearance_mm": _num(1e3 * float(d.get("clearance", np.nan))), "dClA_dpitch": _num(c.dClA_dalpha, 4),
                      "yaw_loss_10deg": _num(c.yaw_loss_10deg, 3), "mass": _num(c.mass, 3), "drs_cl_ratio": _num(c.drs_cl_ratio, 3)})
    wings = _safe(_wing_sections, angles, v, am.rho)
    ind = {c.name: c.induced_drag for c in am.comps}
    if isinstance(wings, dict) and "error" not in wings:
        for w, d in wings.items():
            r = float(d["ratio"] or 1.0)
            d["k_lift"] = _num(r, 5)
            d["k_drag"] = _num(1 - ind.get(w, 0.5) + ind.get(w, 0.5) * r * r, 5)
    return {"car": car, "speed": v, "rho": _num(am.rho, 5), "q": _num(q), "wheelbase": _num(veh.L, 4), "a": _num(veh.a, 4),
            "reference_ride_height": {"front": _num(getattr(A, "reference_ride_height_front", None), 5), "rear": _num(getattr(A, "reference_ride_height_rear", None), 5)},
            "ride_height": {"front": _num(cfg.front.ride_height, 5), "rear": _num(cfg.rear.ride_height, 5)},
            "static_drop_mm": {"front": _num(1e3 * dz0f, 3), "rear": _num(1e3 * dz0r, 3)},
            "static": {"ClA": _num(float(e0["F"]) / q, 4), "CdA": _num(float(e0["D"]) / q, 4), "front_share": _num(float(e0["F_front"]) / float(e0["F"]), 4),
                       "balance_cop": _num(float(e0["balance"]), 4), "downforce_N": _num(float(e0["F"])), "drag_N": _num(float(e0["D"]))},
            "calib": {"ClA": _num(A.calib_ClA, 4), "CdA": _num(A.calib_CdA, 4), "front_axle_share": _num(A.calib_front_axle_share, 4), "speed": _num(A.calib_speed, 3)},
            "drs": {"enabled": bool((A.drs or {}).get("enabled")), "max_ay_g": _num(float((A.drs or {}).get("max_ay", 0.4 * 9.81)) / 9.81, 3)},
            "grid": grid, "yaw": yaw, "roll": roll, "ride": ride, "cfd_states": cfd, "parts": parts, "wings": wings,
            "notes": list(am.notes),
            "options": {"ride_front_mm": _j(np.round(1e3 * (cfg.front.ride_height or 0.07) + np.arange(-15, 15.1, 5), 2)),
                        "ride_rear_mm": _j(np.round(1e3 * (cfg.rear.ride_height or 0.105) + np.arange(-15, 15.1, 5), 2)),
                        "fw_clearance_mm": [80, 90, 100, 115, 130, 145], "front_axle_share": [0.48, 0.50, 0.52, 0.534, 0.55, 0.57, 0.60],
                        "ClA": _j(np.round(np.array([0.8, 0.9, 1.0, 1.1, 1.2]) * (A.calib_ClA or 2.0), 3))}}
