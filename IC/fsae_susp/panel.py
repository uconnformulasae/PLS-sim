"""A click-and-type panel for the suspension design (ipywidgets), on top of the same commands the
notebooks use.

    panel = SU.Panel(car)          # or SU.Panel(car, design=SU.SuspensionDesign.load("my_design"))
    panel.show()

Type new values into the boxes, press **Run lap sim**: the boxes are applied to the design, the four
events run, and the tables and drawings under the panel compare it with the car as built.
``panel.design`` is the design as it stands, so everything else in fsae_susp works on it.

Every box shows the design's present value. Only a box you changed does anything.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fsae_vd.units import INCH, LBF, parse_quantity
from .design import MATERIALS, MEMBERS, POINTS, SuspensionDesign
from . import study as ST

AXLES = ("front", "rear")
_TOL = 1e-6
KEY_ROWS = ["acceleration [s]", "skidpad [s]", "autocross [s]", "endurance lap [s]", "dynamic events total [pts]",
            "skidpad lateral acceleration [g]", "cornering limit at 10 m/s [g]", "limit balance at 10 m/s", "cornering limit at 20 m/s [g]",
            "limit balance at 20 m/s", "roll gradient [deg/g]", "front share of lateral load transfer at 1 g [%]",
            "understeer gradient 0.3-0.8 g [deg/g]", "autocross max roll [deg]", "autocross max front damper travel [mm]",
            "autocross max rear damper travel [mm]", "car mass with driver [kg]", "front rod peak force [N]", "rear rod peak force [N]"]
KIN_ROWS = ["roll-center height [mm]", "camber gain [deg per 25 mm bump]", "bump steer [deg per 25 mm bump]", "kingpin inclination [deg]",
            "caster [deg]", "scrub radius [mm]", "mechanical trail [mm]", "motion ratio wheel/damper", "rod angle from vertical [deg]",
            "wheel rate [N/mm]", "ride frequency [Hz]", "roll stiffness incl. tires [N*m/deg]", "anti-dive [%]", "anti-lift [%]",
            "anti-squat [%]", "unsprung mass per corner [kg]"]

# per-axle boxes: key -> (label, step). Read by _read(), written by _apply_axle().
AXLE_FIELDS = {
    "geometry": [("kpi", "kingpin inclination [deg]", 0.5), ("caster", "caster [deg]", 0.5), ("camber", "static camber [deg]", 0.25),
                 ("toe", "static toe [deg, + in]", 0.05), ("half_track", "half track [mm]", 5.0)],
    "rod and rocker": [("rod_angle", "rod angle from vertical [deg]", 1.0), ("rod_arm", "rocker rod arm [mm]", 1.0),
                       ("damper_arm", "rocker damper arm [mm]", 1.0), ("arm_angle", "angle between rocker arms [deg]", 1.0)],
    "springs and bars": [("spring", "spring rate [lbf/in]", 25.0), ("blade", "anti-roll bar blade length [in]", 0.1)],
    "mass": [("upright", "wheel assembly mass change [kg / corner]", 0.05)],
}


class Panel:
    def __init__(self, car, design: SuspensionDesign | None = None):
        import ipywidgets as W
        self.W = W
        self.car = car
        self.as_built = SuspensionDesign.from_config(car.cfg)
        self.design = design.copy() if design is not None else self.as_built.copy()
        self._start = self.design.copy()
        self.base = None                       # Result of the car as built (run once)
        self.result = None                     # Result of the last run
        self._loading = False
        self._build()
        self._load()

    # ------------------------------------------------------------------ the design's present values
    def _cfg_value(self, path, unit):
        v = self.design.overrides.get(path)
        v = parse_quantity(v) if v is not None else self.car.cfg.get(path)
        return np.nan if v is None else float(v) / unit

    def _read(self, axle):
        """Present value of every per-axle box, from the design."""
        D, ax = self.design, self.design.axle(axle)
        ang, rk = D.angles(axle), D.rocker(axle)
        return {"kpi": ang["kingpin inclination [deg]"], "caster": ang["caster [deg]"], "camber": ax.wheel["camber_deg"],
                "toe": ax.wheel["toe_deg"], "half_track": ax.wheel["half_track"] * 1e3, "rod_angle": D.rod_angle(axle),
                "rod_arm": rk["rod arm [mm]"], "damper_arm": rk["damper arm [mm]"], "arm_angle": rk["angle between the arms [deg]"],
                "spring": self._cfg_value(f"{axle}.spring_rate", LBF / INCH), "blade": self._cfg_value(f"{axle}.arb_blade_length", INCH),
                "upright": ax.upright_mass_change}

    # ------------------------------------------------------------------ widgets
    def _build(self):
        W = self.W
        num = lambda step=1.0: W.FloatText(step=step, layout=W.Layout(width="130px"))
        lab = lambda s, w="270px": W.Label(s, layout=W.Layout(width=w))
        self.box = {a: {} for a in AXLES}
        tabs, titles = [], []
        for title, fields in AXLE_FIELDS.items():
            rows = [W.HBox([lab(""), lab("front", "130px"), lab("rear", "130px")])]
            for key, label, step in fields:
                for a in AXLES:
                    self.box[a][key] = num(step)
                rows.append(W.HBox([lab(label), self.box["front"][key], self.box["rear"][key]]))
            tabs.append(W.VBox(rows))
            titles.append(title)
        # hard points: one at a time
        self.pt_axle = W.Dropdown(options=AXLES, description="axle", layout=W.Layout(width="200px"))
        self.pt_name = W.Dropdown(options=self._point_options("front"), description="point", layout=W.Layout(width="520px"))
        self.pt_xyz = [W.FloatText(description=d, step=1.0, layout=W.Layout(width="200px")) for d in ("x [mm]", "y [mm]", "z [mm]")]
        self._pt_loaded = ("front", self.pt_name.value)
        self.pt_axle.observe(self._on_point_axle, names="value")
        self.pt_name.observe(self._on_point_pick, names="value")
        pts = W.VBox([W.HBox([self.pt_axle, self.pt_name]), W.HBox(self.pt_xyz),
                      W.Label("x forward from the front axle, y outboard (left), z up. Pick another point and this one is kept.")])
        # tubes: one member at a time
        self.tb_axle = W.Dropdown(options=AXLES, description="axle", layout=W.Layout(width="200px"))
        self.tb_member = W.Dropdown(options=MEMBERS, description="link", layout=W.Layout(width="230px"))
        self.tb_od = W.FloatText(description="OD [mm]", step=0.5, layout=W.Layout(width="200px"))
        self.tb_wall = W.FloatText(description="wall [mm]", step=0.1, layout=W.Layout(width="200px"))
        self.tb_mat = W.Dropdown(options=list(MATERIALS), description="material", layout=W.Layout(width="330px"))
        self._tb_loaded = ("front", MEMBERS[0])
        self.tb_axle.observe(self._on_tube_pick, names="value")
        self.tb_member.observe(self._on_tube_pick, names="value")
        tubes = W.VBox([W.HBox([self.tb_axle, self.tb_member]), W.HBox([self.tb_od, self.tb_wall, self.tb_mat]),
                        W.Label("A-arm and tie-rod sizes start as ASSUMED placeholders: enter the car's own first.")])
        tabs = [pts] + tabs[:3] + [W.VBox([tubes, tabs[3]])]
        titles = ["hard points"] + titles[:3] + ["tubes and mass"]
        self.tabs = W.Tab(children=tabs)
        for i, t in enumerate(titles):
            self.tabs.set_title(i, t)
        self.b_run = W.Button(description="Run lap sim", button_style="primary", icon="play")
        self.b_apply = W.Button(description="Apply only", tooltip="put the boxes into the design without running the lap")
        self.b_reset = W.Button(description="Start again", tooltip="back to the design the panel opened with")
        self.save_name = W.Text(placeholder="name to save as", layout=W.Layout(width="200px"))
        self.b_save = W.Button(description="Save design", icon="save")
        self.status = W.HTML()
        self.out = W.Output()
        self.b_run.on_click(lambda _b: self._guard(self.run))
        self.b_apply.on_click(lambda _b: self._guard(self._apply_and_report))
        self.b_reset.on_click(lambda _b: self._guard(self.reset))
        self.b_save.on_click(lambda _b: self._guard(self.save))
        self.widget = W.VBox([self.tabs, W.HBox([self.b_run, self.b_apply, self.b_reset, self.save_name, self.b_save]), self.status, self.out])

    def _point_options(self, axle):
        return [(f"{k}: {POINTS.get(k, ('', k))[1]}", k) for k in self.design.axle(axle).points]

    def show(self):
        from IPython.display import display
        display(self.widget)

    def _say(self, text, bad=False):
        self.status.value = f"<span style='color:{'#b3261e' if bad else 'inherit'}'>{text}</span>"

    def _guard(self, fn):
        try:
            fn()
        except Exception as e:                       # a geometry that cannot be built, a bad value
            self._say(f"{type(e).__name__}: {e}", bad=True)

    # ------------------------------------------------------------------ design -> boxes
    def _load(self):
        self._loading = True
        try:
            for a in AXLES:
                for k, v in self._read(a).items():
                    self.box[a][k].value = round(float(v), 4) if np.isfinite(v) else 0.0
            self._load_point()
            self._load_tube()
        finally:
            self._loading = False

    def _load_point(self):
        a, n = self.pt_axle.value, self.pt_name.value
        for w, v in zip(self.pt_xyz, self.design.point(a, n)):
            w.value = round(float(v), 3)
        self._pt_loaded = (a, n)

    def _load_tube(self):
        a, m = self.tb_axle.value, self.tb_member.value
        s = self.design.axle(a).members[m]
        self.tb_od.value, self.tb_wall.value, self.tb_mat.value = round(s["od"] * 1e3, 3), round(s["wall"] * 1e3, 3), s["material"]
        self._tb_loaded = (a, m)

    def _on_point_axle(self, change):
        if self._loading:
            return
        self._guard(self._apply_point)                # keep the point being edited
        self._loading = True
        self.pt_name.options = self._point_options(change["new"])
        self._loading = False
        self._load_point()

    def _on_point_pick(self, change):
        if self._loading or change["new"] is None:
            return
        self._guard(self._apply_point)
        self._load_point()

    def _on_tube_pick(self, change):
        if self._loading:
            return
        self._guard(self._apply_tube)
        self._load_tube()

    # ------------------------------------------------------------------ boxes -> design
    def _apply_point(self):
        a, n = self._pt_loaded
        new = np.array([w.value for w in self.pt_xyz], float)
        if np.abs(new - self.design.point(a, n)).max() > 1e-3:
            self.design.set_point(a, n, new)

    def _apply_tube(self):
        a, m = self._tb_loaded
        s = self.design.axle(a).members[m]
        if abs(self.tb_od.value - s["od"] * 1e3) > 1e-3 or abs(self.tb_wall.value - s["wall"] * 1e3) > 1e-3 or self.tb_mat.value != s["material"]:
            self.design.set_member(a, m, od=self.tb_od.value, wall=self.tb_wall.value, material=self.tb_mat.value)

    def _apply_axle(self, axle):
        D, now = self.design, self._read(axle)
        new = {k: float(w.value) for k, w in self.box[axle].items()}
        ch = lambda k: np.isfinite(now[k]) and abs(new[k] - now[k]) > 1e-3
        if ch("kpi") or ch("caster"):
            D.set_upright(axle, kpi_deg=new["kpi"] if ch("kpi") else None, caster_deg=new["caster"] if ch("caster") else None)
        if ch("camber") or ch("toe") or ch("half_track"):
            D.set_wheel(axle, half_track=new["half_track"] if ch("half_track") else None,
                        camber_deg=new["camber"] if ch("camber") else None, toe_deg=new["toe"] if ch("toe") else None)
        if ch("rod_arm") or ch("damper_arm") or ch("arm_angle"):
            D.set_rocker(axle, rod_arm=new["rod_arm"] if ch("rod_arm") else None, damper_arm=new["damper_arm"] if ch("damper_arm") else None,
                         angle_deg=new["arm_angle"] if ch("arm_angle") else None)
        if ch("rod_angle"):
            D.set_rod_angle(axle, new["rod_angle"])
        if ch("spring"):
            D.set(f"{axle}.spring_rate", f"{new['spring']:g} lbf/in")
        if ch("blade"):
            D.set(f"{axle}.arb_blade_length", f"{new['blade']:g} in")
        if abs(new["upright"] - now["upright"]) > 1e-6:
            D.set_upright_mass(axle, change=f"{new['upright']} kg")

    def apply(self):
        """Put every changed box into the design. Returns the table of changes from the car as built."""
        self._apply_point()
        self._apply_tube()
        for a in AXLES:
            self._apply_axle(a)
        self._load()                                  # show what the design now is (a moved ball joint changes other boxes too)
        ch = self.design.changes(self.as_built)
        if not ch.empty and self.design.name == self.as_built.name:
            self.design.name = "panel design"
        return ch

    def _apply_and_report(self):
        ch = self.apply()
        self._say(f"{len(ch)} change(s) from the car as built. Not run yet.")
        self._render(ch, None)

    # ------------------------------------------------------------------ actions
    def run(self):
        """Apply the boxes and run the four events. Returns the Result."""
        ch = self.apply()
        self._say("running the four events...")
        if self.base is None:
            self.base = ST.run(self.as_built, self.car, name="as built")
        self.result = ST.run(self.design, self.car, name="this design")
        cmp = ST.compare({"as built": self.base, "this design": self.result})
        d = cmp["this design - as built"]
        self._say(f"done: autocross {float(d['autocross [s]']):+.3f} s, skidpad {float(d['skidpad [s]']):+.3f} s, "
                  f"dynamic events {float(d['dynamic events total [pts]']):+.2f} pts against the car as built "
                  f"({len(ch)} change(s), {len(self.result.checks)} check(s) tripped)", bad=bool(self.result.checks))
        self._render(ch, cmp)
        return self.result

    def reset(self):
        self.design = self._start.copy()
        self.result = None
        self._load()
        self.out.clear_output()
        self._say("back to the design the panel opened with")

    def save(self):
        name = self.save_name.value.strip()
        if not name:
            raise ValueError("type a name to save as")
        self.apply()
        self._say(f"saved to {self.design.save(name)}")

    def tables(self, cmp=None):
        """(lap and handling numbers, geometry numbers) of the last run, as shown under the panel."""
        cmp = cmp if cmp is not None else ST.compare({"as built": self.base, "this design": self.result})
        kin = ST.compare_kinematics({"as built": self.base, "this design": self.result})
        return ST.tidy(cmp.loc[[r for r in KEY_ROWS if r in cmp.index]]), kin.loc[KIN_ROWS].round(3)

    def _render(self, ch, cmp):
        from IPython.display import display
        import matplotlib.pyplot as plt
        from . import plots as SP
        self.out.clear_output(wait=True)
        with self.out:
            if cmp is not None:
                for line in self.result.checks:
                    print("CHECK:", line)
                lap, kin = self.tables(cmp)
                display(lap)
                display(kin)
            if ch.empty:
                print("no changes: this is the car as built")
            else:
                display(ch[["axle", "item", "what", "dx_mm", "dy_mm", "dz_mm"]].round(2))
            fig = SP.views(self.design, reference=None if ch.empty else self.as_built)
            display(fig)
            plt.close(fig)
            if cmp is not None:
                fig = SP.kinematic_curves({"as built": self.base, "this design": self.result})
                display(fig)
                plt.close(fig)
