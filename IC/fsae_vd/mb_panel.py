"""The multibody panel: the minimum-lap-time multibody simulation with boxes, sliders and buttons
(ipywidgets), on top of ``mb_study`` (the same commands work from code).

    from fsae_vd.mb_panel import MBPanel
    panel = MBPanel(car, TS)                  # car: fsae_susp.stored_car(ROOT, TS) (or anything with .cfg, .ptc)
    panel.show()

    MBPanel(car, TS, design=SU.SuspensionDesign.load("my_design"))   # a saved suspension design
    MBPanel(car, TS, design=susp_panel.design)                        # the suspension panel's design as it stands

Top row (all that a run needs)
    event             one of the four events, the brake test, or a track file
    level             quick (axle model), standard (corner model) or predictive (full multibody car, split rear axle,
                      courses on their center line: ``mb_events.predictive_settings``); it sets the model boxes below
    Run / Stop        one event;  All events + points: every event of the track set at this level, scored

"All settings" (closed until wanted) holds the tabs
    event and model   full multibody / corner / axle model, driveline, mesh, track corridor or center line,
                      steering limits, start speed, tire temperature, iteration limit; a run-time estimate
    car setup         springs, bars, dampers, camber, grip, mass, CG, inertia, brake bias, aero, engine:
                      every box shows the present value, a changed box is highlighted
    checks            time-domain replay, finer-mesh check, independent numpy model, logged runs, warm start
    sweep             one setup value over a range -> lap time and grade of every value
    compare           any of this session's runs side by side

Run solves in the background (the panel stays usable): a progress bar shows the IPOPT iteration, the lap
time so far and the constraint violation; Stop ends the solve cleanly. The answer comes with a grade
(A-F) and the list of checks behind it, a summary table, eight interactive figures (hover, zoom, hide
traces) and a distance slider that marks one place on every figure and shows the car there.
"""
from __future__ import annotations

import dataclasses as dc
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import mb_events as ME
from . import mb_study as MB
from . import plots_mb as PM

GRADE_COLOR = {"A": "#008300", "B": "#b58500", "C": "#d06a0a", "F": "#b3261e", "?": "#666"}
LEVEL_MARK = {"ok": ("&#10003;", "#008300"), "info": ("&#8505;", "#2a78d6"), "warn": ("&#9888;", "#b58500"),
              "fail": ("&#10007;", "#b3261e")}
LEVELS = [("quick", "quick"), ("standard", "standard"), ("predictive", "predictive"), ("custom", "custom")]
LEVEL_HELP = {**ME.LEVELS, "custom": "whatever the boxes under 'All settings' say"}


def level_settings(st: MB.MBSettings, level: str, event: str) -> MB.MBSettings:
    """``st`` with the model, driveline, mesh and center line of a level ("custom": unchanged)."""
    return st if level == "custom" else ME.level_settings(level, event, base=st)


PLOTS = [("map", "track map"), ("speed", "speed"), ("inputs", "inputs"), ("gg", "g-g"), ("tires", "tires"),
         ("chassis", "chassis"), ("powertrain", "powertrain"), ("robustness", "robustness")]


def _html_table(df, fmt="{:.4g}"):
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else fmt.format(v)
        return str(v)
    return df.to_html(formatters={c: f for c in df.columns} if isinstance(df, pd.DataFrame) else None,
                      border=0, classes="mbp", escape=False)


STYLE = """<style>
.mbp {border-collapse: collapse; font-size: 12px}
.mbp th, .mbp td {padding: 2px 8px; text-align: right; border-bottom: 1px solid #e3e2de}
.mbp th:first-child, .mbp td:first-child {text-align: left}
</style>"""


def _figure_output(fig):
    """A plotly figure as one notebook output. Written out here because a figure shown from the run thread
    displays itself as a side effect and the plot area would stay empty."""
    import json
    return {"output_type": "display_data", "metadata": {},
            "data": {"application/vnd.plotly.v1+json": json.loads(fig.to_json()),
                     "text/html": fig.to_html(include_plotlyjs="cdn", full_html=False)}}


class MBPanel:
    def __init__(self, car, track_set=None, design=None, root=None, settings: MB.MBSettings | None = None,
                 level: str | None = None):
        import ipywidgets as W
        self.W = W
        self.car, self.ts, self.root = car, track_set, root
        self.design = design
        self.study = self._make_study(design)
        self.settings = settings or MB.MBSettings()
        self.level = level or ("custom" if settings is not None else "standard")
        self.result = None
        self.events_result = None
        self.sweep_df = None
        self._thread = None
        self._stop = False
        self._last_ui = 0.0
        self._t_start = 0.0
        self._build()
        self._load_setup()
        self._apply_level()
        self._update_estimate()

    # ------------------------------------------------------------------ study / design
    def _make_study(self, design):
        cfg = self.car.cfg
        if design is not None:
            cfg = design.to_config(cfg)
        return MB.Study(cfg, getattr(self.car, "ptc", None), self.ts, self.root)

    def _designs(self):
        try:
            import fsae_susp as SU
            return SU.list_designs()
        except Exception:
            return []

    # ------------------------------------------------------------------ widgets
    def _build(self):
        W, st = self.W, self.settings
        lay = lambda w: W.Layout(width=w)
        sty = {"description_width": "170px"}
        events = [e for e in MB.EVENTS if self._has_event(e)] + ["custom track file"]
        self.w_event = W.Dropdown(options=events, value="skidpad", description="event", style={"description_width": "50px"},
                                  layout=lay("300px"))
        self.w_level = W.ToggleButtons(options=LEVELS, value=self.level, description="level",
                                       style={"description_width": "50px", "button_width": "100px"},
                                       tooltips=[LEVEL_HELP[k] for _, k in LEVELS])
        self.w_level_note = W.HTML()
        self.w_file = W.Text(placeholder="data/tracks/<folder>/<file>.csv or a logged .xrk", description="track file",
                             style=sty, layout=lay("600px"))
        self.w_file.layout.display = "none"
        self.w_model = W.ToggleButtons(options=[("full multibody (6-DOF body, Kane)", "mbd"), ("corner model (31 states)", "corner"),
                                                ("axle model (15 states, ~5x faster)", "axle")],
                                       value=st.model, description="model", style=sty,
                                       tooltips=["6-DOF sprung body, unsprung masses on hard-point paths, wheel gyroscopics; "
                                                 "load transfer, jacking and anti from the dynamics",
                                                 "unsprung masses, wheel spin, hardpoint kinematics, combined-slip tires, powertrain torque",
                                                 "lumped axles, fixed-relaxation lateral slip, powertrain force limit"])
        self.w_driveline = W.Dropdown(options=[("one rear axle speed (rigid)", "rigid"),
                                               ("split rear axle: halfshafts and the differential between them", "halfshafts")],
                                      value=st.driveline, description="driveline", style=sty, layout=lay("520px"))
        self.w_ds = W.FloatSlider(value=st.ds, min=0.5, max=4.0, step=0.25, description="mesh [m]", style=sty,
                                  layout=lay("520px"), readout_format=".2f")
        self.w_hw = W.FloatSlider(value=st.half_width, min=0.4, max=3.5, step=0.05, description="track half width [m]",
                                  style=sty, layout=lay("520px"))
        self.w_cl = W.Checkbox(value=st.center_line, description="hold the center line (no racing line)", indent=False)
        self.w_margin = W.FloatSlider(value=st.margin, min=0.0, max=0.5, step=0.05, description="margin to the edge [m]",
                                      style=sty, layout=lay("520px"))
        self.w_srate = W.FloatSlider(value=st.steer_rate, min=0.5, max=6.0, step=0.25, description="steer rate [rad/s]",
                                     style=sty, layout=lay("520px"))
        self.w_smax = W.FloatSlider(value=st.steer_max_deg, min=10, max=40, step=1, description="max steer [deg]",
                                    style=sty, layout=lay("520px"))
        self.w_v0 = W.FloatSlider(value=st.v0, min=0.5, max=15.0, step=0.5, description="start speed [m/s]", style=sty,
                                  layout=lay("520px"))
        td = self.study.cfg0.tire_dynamics
        self.w_ttemp = W.Dropdown(options=[(f"warm: optimum {td.optimum_temp_C:g} C", "warm"),
                                           (f"cold: start {td.start_temp_C:g} C", "cold"), ("custom", "custom")],
                                  value="warm", description="tire temperature", style=sty, layout=lay("420px"))
        self.w_ttemp_c = W.FloatText(value=td.optimum_temp_C, description="C", layout=lay("160px"))
        self.w_iter = W.IntSlider(value=st.max_iter, min=100, max=6000, step=100, description="max iterations",
                                  style=sty, layout=lay("520px"))
        self.w_est = W.HTML()
        tab_event = W.VBox([self.w_model, self.w_driveline, self.w_ds,
                            W.HBox([self.w_hw, self.w_cl]), self.w_margin, self.w_srate, self.w_smax, self.w_v0,
                            W.HBox([self.w_ttemp, self.w_ttemp_c]), self.w_iter])
        # car setup
        designs = self._designs()
        self.w_design = W.Dropdown(options=["car as built"] + designs, value="car as built",
                                   description="suspension design", style=sty, layout=lay("520px"))
        if self.design is not None:
            nm = getattr(self.design, "name", "design")
            self.w_design.options = [f"(given) {nm}"] + list(self.w_design.options)
            self.w_design.value = f"(given) {nm}"
        self.setup_box, self.setup_note, self._loaded = {}, {}, {}
        rows = []
        for lab, path, unit, step in MB.SETUP:
            if path.startswith("pt:") and self.study.ptc0 is None:
                continue
            b = W.FloatText(step=step, layout=lay("130px"))
            self.setup_box[path] = b
            b.observe(lambda ch, p=path: self._mark_setup(p), names="value")
            note = W.Label("", layout=lay("80px"))
            self.setup_note[path] = note
            rows.append(W.HBox([W.Label(lab, layout=lay("300px")), b, note]))
        half = (len(rows) + 1) // 2
        self.b_apply = W.Button(description="Apply setup", tooltip="put the changed boxes into the car (the next run uses them)")
        self.b_reset_setup = W.Button(description="Reset setup", tooltip="back to the car as built / the design")
        self.w_setup_note = W.HTML()
        tab_setup = W.VBox([self.w_design, W.HBox([W.VBox(rows[:half]), W.VBox(rows[half:])]),
                            W.HBox([self.b_apply, self.b_reset_setup]), self.w_setup_note])
        # checks
        self.w_replay = W.Checkbox(value=st.replay, description="time-domain replay of the optimal lap (the drivability check)", indent=False)
        self.w_rdrv = W.Dropdown(options=[("predictive driver: re-plans a 20 m look-ahead (standard; ~40 min on a multibody autocross)", "predictive"),
                                          ("simple feedback driver (seconds; cannot hold a lap at the tire limit)", "simple")],
                                 value=st.replay_driver, description="replay driver", style=sty, layout=lay("520px"))
        self.w_rgrade = W.Checkbox(value=st.replay_grades_mbd, indent=False,
                                   description="full multibody laps: a replay shortfall lowers the grade (off: reported only)")
        self.w_mesh = W.Checkbox(value=st.mesh_check, description="re-solve on a mesh twice as fine (about doubles the run)", indent=False)
        self.w_indep = W.Checkbox(value=st.independent_check, description="independent numpy transient model (skidpad / center-line runs)",
                                  indent=False)
        self.w_logs = W.Checkbox(value=st.compare_logs, description="compare with the logged runs in data/logs", indent=False)
        self.w_warm = W.Dropdown(options=[("trims on the model's own speed plan (no quasi-steady)", "plan"),
                                          ("steady-state trims on the quasi-steady lap (verification)", "trim"),
                                          ("lap driven by the model (no quasi-steady)", "driver"),
                                          ("last solution of this event", "last")],
                                 value=st.warm_start, description="warm start", style=sty, layout=lay("520px"))
        tab_checks = W.VBox([W.HTML("<b>What to check after the solve.</b> Each check feeds the grade (A best, F unusable)."),
                             self.w_replay, self.w_rdrv, self.w_rgrade, self.w_mesh, self.w_indep, self.w_logs, self.w_warm])
        # sweep
        opts = [(lab, p) for lab, p, _, _ in MB.SETUP if p in self.setup_box]
        self.w_sw_par = W.Dropdown(options=opts, value="rear.spring_rate", description="setting", style=sty, layout=lay("520px"))
        self.w_sw_lo = W.FloatText(description="from", layout=lay("180px"))
        self.w_sw_hi = W.FloatText(description="to", layout=lay("180px"))
        self.w_sw_n = W.IntSlider(value=5, min=2, max=15, description="values", layout=lay("320px"))
        self.b_sweep = W.Button(description="Run sweep", button_style="info", icon="sliders")
        self.sweep_out = W.Output()
        self.w_sw_par.observe(lambda _c: self._sweep_defaults(), names="value")
        tab_sweep = W.VBox([W.HTML("One setting over a range, every other box as it is now (event, model, mesh and checks from the "
                                   "other tabs; replay on, mesh check off). Each value is graded."),
                            self.w_sw_par, W.HBox([self.w_sw_lo, self.w_sw_hi, self.w_sw_n]), self.b_sweep, self.sweep_out])
        # compare
        self.w_cmp = W.SelectMultiple(options=[], description="runs", rows=8, style=sty, layout=lay("620px"))
        self.b_cmp = W.Button(description="Compare selected", icon="columns")
        self.b_keep_name = W.Text(placeholder="name for the last run", layout=lay("220px"))
        self.b_keep = W.Button(description="Rename last run")
        self.cmp_out = W.Output()
        tab_cmp = W.VBox([self.w_cmp, W.HBox([self.b_cmp, self.b_keep_name, self.b_keep]), self.cmp_out])
        self.tabs = W.Tab(children=[tab_event, tab_setup, tab_checks, tab_sweep, tab_cmp])
        for i, t in enumerate(["event and model", "car setup", "checks", "sweep", "compare"]):
            self.tabs.set_title(i, t)
        # actions and progress
        self.b_run = W.Button(description="Run", button_style="primary", icon="play")
        self.b_stop = W.Button(description="Stop", button_style="danger", icon="stop", disabled=True)
        self.b_all = W.Button(description="All events + points", icon="flag-checkered", layout=lay("190px"),
                              tooltip="every event of the track set at this level, with FSAE points")
        self.events_html = W.HTML()
        self.save_name = W.Text(placeholder="results folder tag (optional)", layout=lay("220px"))
        self.b_save = W.Button(description="Save results", icon="save")
        self.prog = W.IntProgress(value=0, min=0, max=st.max_iter, layout=lay("420px"))
        self.status = W.HTML()
        # results
        self.badge = W.HTML()
        self.checks_html = W.HTML()
        self.summary_html = W.HTML()
        self.w_s = W.FloatSlider(value=0.0, min=0.0, max=1.0, step=0.5, description="distance [m]",
                                 continuous_update=False, layout=lay("900px"), style={"description_width": "90px"})
        self.state_html = W.HTML()
        self.plot_out = {k: W.Output() for k, _ in PLOTS}
        self.plot_tabs = W.Tab(children=[self.plot_out[k] for k, _ in PLOTS])
        for i, (_, t) in enumerate(PLOTS):
            self.plot_tabs.set_title(i, t)
        self.results_box = W.VBox([W.HBox([self.badge, self.checks_html]), self.summary_html, self.w_s,
                                   W.HBox([self.plot_tabs, self.state_html])])
        self.results_box.layout.display = "none"
        # events
        self.b_run.on_click(lambda _b: self.run())
        self.b_all.on_click(lambda _b: self.run_events())
        self.w_level.observe(lambda _c: self._apply_level(), names="value")
        for w in (self.w_model, self.w_driveline, self.w_ds, self.w_cl):
            w.observe(lambda _c: self._on_model_box(), names="value")
        self.b_stop.on_click(lambda _b: self.stop())
        self.b_save.on_click(lambda _b: self._guard(self.save))
        self.b_apply.on_click(lambda _b: self._guard(self.apply_setup))
        self.b_reset_setup.on_click(lambda _b: self._guard(self.reset_setup))
        self.b_sweep.on_click(lambda _b: self.run_sweep())
        self.b_cmp.on_click(lambda _b: self._guard(self.compare_selected))
        self.b_keep.on_click(lambda _b: self._guard(self._rename_last))
        self.w_design.observe(lambda _c: self._guard(self._on_design), names="value")
        self.w_event.observe(lambda _c: self._on_event(), names="value")
        self.w_s.observe(lambda _c: self._render_position(), names="value")
        self.plot_tabs.observe(lambda _c: self._render_plot(), names="selected_index")
        for w in (self.w_model, self.w_ds, self.w_mesh, self.w_hw, self.w_cl):
            w.observe(lambda _c: self._update_estimate(), names="value")
        self.w_ttemp.observe(lambda _c: self._on_ttemp(), names="value")
        self._on_ttemp()
        self._sweep_defaults()
        self.more = W.Accordion(children=[self.tabs], selected_index=None)
        self.more.set_title(0, "All settings: model, car setup, checks, sweep, compare")
        self.widget = W.VBox([W.HTML(STYLE + "<h3 style='margin:4px 0'>Multibody lap simulation</h3>"),
                              W.HBox([self.w_event, self.w_file]), self.w_level, self.w_level_note, self.w_est,
                              W.HBox([self.b_run, self.b_stop, self.b_all, self.prog]), self.status,
                              self.more, self.events_html, self.results_box,
                              W.HBox([self.save_name, self.b_save])])

    def show(self):
        from IPython.display import display
        display(self.widget)

    # ------------------------------------------------------------------ helpers
    def _has_event(self, e):
        if e in ("acceleration", "skidpad"):
            return True
        try:
            self.study.track(e)
            return True
        except Exception:
            return False

    def _say(self, text, bad=False):
        el = f" <span style='color:#888'>({time.time() - self._t_start:.0f} s)</span>" if self._thread is not None else ""
        self.status.value = f"<span style='color:{'#b3261e' if bad else 'inherit'}'>{text}</span>{el}"

    def _guard(self, fn):
        try:
            fn()
        except Exception as e:
            self._say(f"{type(e).__name__}: {e}", bad=True)

    def _event(self):
        return self.w_event.value if self.w_event.value != "custom track file" else self.w_file.value.strip()

    def _on_event(self):
        self.w_file.layout.display = "" if self.w_event.value == "custom track file" else "none"
        ev = self.w_event.value
        if ev == "skidpad":
            self.w_hw.value = min(self.w_hw.value, 1.5)
        self._apply_level()
        self._update_estimate()

    def _apply_level(self):
        """Put the level's model, driveline, mesh and center line into the boxes (custom: leave them)."""
        lvl = self.w_level.value
        self.w_level_note.value = f"<span style='color:#666'>{LEVEL_HELP[lvl]}</span>"
        if lvl == "custom":
            return
        st = level_settings(self.current_settings(), lvl, self.w_event.value)
        self._setting_level = True
        try:
            self.w_model.value, self.w_driveline.value = st.model, st.driveline
            self.w_ds.value, self.w_cl.value = st.ds, st.center_line
        finally:
            self._setting_level = False
        self._update_estimate()

    def _on_model_box(self):
        if not getattr(self, "_setting_level", False) and self.w_level.value != "custom":
            self.w_level.value = "custom"            # a box was changed by hand: the level no longer describes the run

    def _on_ttemp(self):
        td = self.study.cfg0.tire_dynamics
        v = self.w_ttemp.value
        self.w_ttemp_c.layout.display = "" if v == "custom" else "none"
        if v == "warm":
            self.w_ttemp_c.value = td.optimum_temp_C
        elif v == "cold":
            self.w_ttemp_c.value = td.start_temp_C

    def current_settings(self) -> MB.MBSettings:
        tt = None if self.w_ttemp.value == "warm" else float(self.w_ttemp_c.value)
        return MB.MBSettings(model=self.w_model.value, ds=float(self.w_ds.value), half_width=float(self.w_hw.value),
                             center_line=bool(self.w_cl.value), margin=float(self.w_margin.value),
                             steer_rate=float(self.w_srate.value), steer_max_deg=float(self.w_smax.value),
                             v0=float(self.w_v0.value), tire_temp_C=tt, driveline=self.w_driveline.value,
                             max_iter=int(self.w_iter.value),
                             replay=bool(self.w_replay.value), replay_driver=self.w_rdrv.value,
                             replay_grades_mbd=bool(self.w_rgrade.value), mesh_check=bool(self.w_mesh.value),
                             independent_check=bool(self.w_indep.value), compare_logs=bool(self.w_logs.value),
                             warm_start=self.w_warm.value)

    def _update_estimate(self):
        try:
            ev = self._event()
            if not ev:
                return
            st = self.current_settings()
            L = self.study.track(ev).length
            t = self.study.estimate_seconds(ev, st)
            n = int(round(L / st.ds))
            color = "#b3261e" if t > 1200 else ("#b58500" if t > 240 else "#008300")
            hint = " - try the quick level or a coarser mesh first" if t > 1200 else ""
            self.w_est.value = (f"<span style='color:{color}'>{ev}: {L:.0f} m, {n} intervals, about "
                                f"{t / 60:.1f} min on this machine{hint}</span>")
        except Exception as e:
            self.w_est.value = f"<span style='color:#b3261e'>{e}</span>"

    # ------------------------------------------------------------------ setup tab
    def _load_setup(self):
        self._loading = True
        try:
            for path, b in self.setup_box.items():
                _, unit, _ = MB.SETUP_BY_PATH[path]
                v = self.study.value(path)
                ok = v is not None and np.isfinite(float(v))
                b.value = round(float(v) / unit, 5) if ok else 0.0
                self._loaded[path] = b.value
                self.setup_note[path].value = "" if ok else "(not set)"
                b.layout.border = ""
        finally:
            self._loading = False
        n = len(self.study.overrides)
        self.w_setup_note.value = f"{n} setting(s) changed from the starting car." if n else "the starting car, no changes."

    def _mark_setup(self, path):
        if getattr(self, "_loading", False):
            return
        changed = abs(self.setup_box[path].value - self._loaded.get(path, np.nan)) > 1e-9
        self.setup_box[path].layout.border = "2px solid #eda100" if changed else ""

    def apply_setup(self):
        n = 0
        for path, b in self.setup_box.items():
            _, unit, _ = MB.SETUP_BY_PATH[path]
            if abs(b.value - self._loaded.get(path, np.nan)) > 1e-9:          # only boxes the user changed
                if b.value <= 0 and path not in ("front.static_camber_deg", "rear.static_camber_deg"):
                    raise ValueError(f"{MB.SETUP_BY_PATH[path][0]}: must be positive")
                self.study.set(path, float(b.value) * unit)
                n += 1
        self._load_setup()
        self._say(f"{n} setting(s) applied; {len(self.study.overrides)} changed in all. Press Run.")
        return n

    def reset_setup(self):
        self.study.reset()
        self._load_setup()
        self._say("setup back to the starting car")

    def _on_design(self):
        v = self.w_design.value
        if v.startswith("(given)"):
            design = self.design
        elif v == "car as built":
            design = None
        else:
            import fsae_susp as SU
            design = SU.SuspensionDesign.load(v)
        hist = self.study.history
        self.study = self._make_study(design)
        self.study.history = hist
        self._load_setup()
        self._say(f"car: {v} (rebuilt; setup changes cleared)")

    # ------------------------------------------------------------------ run
    def _busy(self, on):
        for b in (self.b_run, self.b_all, self.b_sweep, self.b_apply, self.b_reset_setup, self.b_save):
            b.disabled = on
        self.b_stop.disabled = not on

    def _progress(self, k, f, viol):
        self.prog.value = min(k, self.prog.max)
        now = time.time()
        if now - self._last_ui > 0.25:
            self._last_ui = now
            self._say(f"solving: iteration {k}, lap time estimate {f:.3f} s, constraint violation {viol:.1e}")
        return self._stop

    def stop(self):
        self._stop = True
        self._say("stopping after this iteration...")

    def run(self, block=False):
        """Apply any changed setup boxes, then run the event (in a background thread unless ``block``)."""
        if self._thread is not None and self._thread.is_alive():
            self._say("already running - press Stop first", bad=True)
            return
        try:
            self.apply_setup()
        except Exception as e:
            self._say(f"setup: {e}", bad=True)
            return
        st, ev = self.current_settings(), self._event()
        self.settings = st
        self._stop = False
        self.prog.max = st.max_iter
        self.prog.value = 0
        self._t_start = time.time()

        def job():
            try:
                self._busy(True)
                r = self.study.run(ev, st, progress=self._progress, stage=lambda t: self._say(t))
                self.result = r
                self._show_result(r)
                self._say(f"done in {r.elapsed:.0f} s: {r.event} {r.time:.3f} s, grade {r.grade}", bad=r.grade == "F")
            except MB.StopRequested as e:
                self._say(f"stopped ({e})", bad=True)
            except Exception as e:
                self._say(f"{type(e).__name__}: {e}", bad=True)
            finally:
                self._busy(False)
                self._thread = None

        if block:
            self._thread = threading.current_thread()
            job()
        else:
            self._thread = threading.Thread(target=job, daemon=True)
            self._thread.start()
        return self.result

    def run_events(self, block=False, events=None):
        """Every event of the track set at the present level, scored (``mb_events.score``); the endurance is the whole
        distance (``mb_endurance``) unless the level is quick. One event that fails does not lose the others."""
        if self._thread is not None and self._thread.is_alive():
            self._say("already running - press Stop first", bad=True)
            return
        try:
            self.apply_setup()
        except Exception as e:
            self._say(f"setup: {e}", bad=True)
            return
        base, lvl = self.current_settings(), self.w_level.value
        events = [e for e in (events or ME.EVENTS) if self._has_event(e)]
        self._stop = False
        self.prog.max, self.prog.value = base.max_iter, 0
        self._t_start = time.time()

        def job():
            laps, failed = {}, []
            try:
                self._busy(True)
                for e in events:
                    st = level_settings(base, lvl, e)
                    say = lambda t, e=e: self._say(f"{e}: {t}")
                    try:
                        if e == "endurance" and st.model != "axle":
                            from . import mb_endurance
                            full = mb_endurance.run(self.study, st, stage=say)
                            laps[e] = full.flying
                            laps[e].endurance = full
                        else:
                            laps[e] = self.study.run(e, st, progress=self._progress, stage=say)
                    except MB.StopRequested:
                        failed.append(f"{e}: stopped")
                        break
                    except Exception as err:  # noqa: BLE001
                        failed.append(f"{e}: failed ({type(err).__name__}: {err})")
                res = ME.score(self.study.configs()[0].events, laps)
                res.notes = failed + res.notes
                self.events_result = res
                notes = "".join(f"<li>{n}</li>" for n in res.notes)
                self.events_html.value = ("<b>All events</b> (" + lvl + ")" + _html_table(res.table().reset_index(), "{:.3f}") +
                                          (f"<ul style='margin:4px 0;color:#666'>{notes}</ul>" if notes else ""))
                if laps:
                    self.result = list(laps.values())[-1]
                    self._show_result(self.result)
                self._say(f"{len(laps)} of {len(events)} events done in {time.time() - self._t_start:.0f} s", bad=bool(failed))
            except Exception as e:
                self._say(f"{type(e).__name__}: {e}", bad=True)
            finally:
                self._busy(False)
                self._thread = None

        if block:
            self._thread = threading.current_thread()
            job()
        else:
            self._thread = threading.Thread(target=job, daemon=True)
            self._thread.start()
        return self.events_result

    # ------------------------------------------------------------------ results
    def _show_result(self, r):
        col = GRADE_COLOR.get(r.grade, "#666")
        self.badge.value = (f"<div style='font-size:40px;font-weight:700;color:white;background:{col};border-radius:8px;"
                            f"padding:4px 18px;margin-right:12px'>{r.grade}</div>")
        items = "".join(f"<li style='list-style:none'><span style='color:{LEVEL_MARK[lv][1]}'>{LEVEL_MARK[lv][0]}</span> {t}</li>"
                        for lv, t in r.checks)
        self.checks_html.value = f"<b>{r.event}: {r.time:.3f} s</b> ({r.settings.model} model)<ul style='margin:4px 0;padding-left:4px'>{items}</ul>"
        s = r.summary()
        self.summary_html.value = _html_table(s.dropna().to_frame("this run").T)   # only what this run has
        L = float(r.df["s"].iloc[-1])
        self._loading_s = True
        self.w_s.max = L
        self.w_s.step = max(L / 400, 0.25)
        self.w_s.value = 0.0
        self._loading_s = False
        self.results_box.layout.display = ""
        self.w_cmp.options = [(f"{i}: {h.name} - {h.event} {h.time:.3f} s ({h.settings.model}, grade {h.grade})", i)
                              for i, h in enumerate(self.study.history)]
        self._render_position()

    def _render_plot(self):
        r = self.result
        if r is None:
            return
        key = PLOTS[self.plot_tabs.selected_index or 0][0]
        sm = float(self.w_s.value)
        fn = {"map": lambda: PM.track_map(r, sm), "speed": lambda: PM.speed(r, s_mark=sm),
              "inputs": lambda: PM.inputs(r, sm), "gg": lambda: PM.gg(r, sm), "tires": lambda: PM.loads(r, sm),
              "chassis": lambda: PM.attitude(r, sm), "powertrain": lambda: PM.powertrain(r, sm),
              "robustness": lambda: PM.robustness(r, sm)}[key]
        out = self.plot_out[key]
        try:
            out.outputs = (_figure_output(fn()),)
        except Exception as e:
            out.outputs = ()
            out.append_stdout(f"{type(e).__name__}: {e}\n")

    def _render_position(self):
        if getattr(self, "_loading_s", False) or self.result is None:
            return
        car, corners = PM.state_at(self.result, float(self.w_s.value))
        self.state_html.value = ("<div style='margin-left:12px'><b>the car here</b>" + _html_table(car, "{:.3f}") +
                                 _html_table(corners, "{:.3g}") + "</div>")
        self._render_plot()

    # ------------------------------------------------------------------ sweep / compare / save
    def _sweep_defaults(self):
        path = self.w_sw_par.value
        _, unit, step = MB.SETUP_BY_PATH[path]
        v = self.study.value(path)
        v = float(v) / unit if v is not None else 1.0
        self.w_sw_lo.value = round(v - 2 * step, 5)
        self.w_sw_hi.value = round(v + 2 * step, 5)

    def run_sweep(self, block=False):
        if self._thread is not None and self._thread.is_alive():
            self._say("already running - press Stop first", bad=True)
            return
        try:
            self.apply_setup()
        except Exception as e:
            self._say(f"setup: {e}", bad=True)
            return
        path = self.w_sw_par.value
        lab, unit, _ = MB.SETUP_BY_PATH[path]
        vals = np.linspace(self.w_sw_lo.value, self.w_sw_hi.value, self.w_sw_n.value)
        st, ev = self.current_settings(), self._event()
        self._stop = False
        self._t_start = time.time()

        def job():
            try:
                self._busy(True)
                df = self.study.sweep(ev, path, list(vals * unit), st, progress=self._progress, stage=lambda t: self._say(t))
                df.index = [f"{v:.4g}" for v in vals]
                df.index.name = lab
                self.sweep_df = df
                self.sweep_out.outputs = ()
                self.sweep_out.outputs += (_figure_output(PM.sweep_plot(df, lab)),)
                cols = ["grade", "lap time [s]", "quasi-steady [s]", "replay [s]", "optimal", "IPOPT iterations", "wall time [s]"]
                from IPython.display import HTML
                self.sweep_out.append_display_data(HTML(STYLE + _html_table(df[cols])))
                self._say(f"sweep done in {time.time() - self._t_start:.0f} s ({len(vals)} runs)")
                if self.study.history:
                    self.result = self.study.history[-1]
                    self._show_result(self.result)
            except MB.StopRequested as e:
                self._say(f"sweep stopped ({e})", bad=True)
            except Exception as e:
                self._say(f"{type(e).__name__}: {e}", bad=True)
            finally:
                self._busy(False)
                self._thread = None

        if block:
            self._thread = threading.current_thread()
            job()
        else:
            self._thread = threading.Thread(target=job, daemon=True)
            self._thread.start()

    def compare_selected(self):
        from IPython.display import HTML
        idx = list(self.w_cmp.value) or list(range(len(self.study.history)))
        runs = [self.study.history[i] for i in idx]
        if not runs:
            raise ValueError("no runs yet")
        tab = self.study.compare(runs)
        self.cmp_out.outputs = ()
        self.cmp_out.append_display_data(HTML(STYLE + _html_table(tab.set_index("event", append=True))))
        base = runs[-1]
        others = {f"{i}: {r.name}": r for i, r in zip(idx[:-1], runs[:-1]) if r.event == base.event}
        self.cmp_out.outputs += (_figure_output(PM.speed(base, others)),)

    def _rename_last(self):
        if not self.study.history:
            raise ValueError("no runs yet")
        nm = self.b_keep_name.value.strip()
        if not nm:
            raise ValueError("type a name")
        self.study.history[-1].name = nm
        self._show_result(self.study.history[-1])

    def save(self):
        """Summary, lap channels, checks and every figure (interactive .html) of the last run to
        results/multibody_panel/<date_time>[_tag]/."""
        r = self.result
        if r is None:
            raise ValueError("no result yet")
        from . import notebook_utils as nu
        run = nu.start_run("multibody_panel")
        d = Path(run.dir)
        tag = self.save_name.value.strip()
        if tag:
            d = d.parent / f"{d.name}_{tag}"
            d.mkdir(parents=True, exist_ok=True)
        r.summary().to_frame("value").to_csv(d / "summary.csv")
        r.df.to_csv(d / "lap.csv", index=False)
        pd.DataFrame(r.checks, columns=["level", "check"]).to_csv(d / "checks.csv", index=False)
        pd.Series({k: str(v) for k, v in r.setup.items()}, dtype=object).to_csv(d / "setup_changes.csv")
        pd.Series({k: str(v) for k, v in dc.asdict(r.settings).items()}).to_csv(d / "settings.csv")
        if self.sweep_df is not None:
            self.sweep_df.to_csv(d / "sweep.csv")
        for key, fn in (("map", PM.track_map), ("speed", PM.speed), ("inputs", PM.inputs), ("gg", PM.gg),
                        ("tires", PM.loads), ("chassis", PM.attitude), ("powertrain", PM.powertrain),
                        ("robustness", PM.robustness)):
            try:
                fn(r).write_html(d / f"{key}.html", include_plotlyjs="cdn")
            except Exception:
                pass
        self._say(f"saved to {d}")
        return d
