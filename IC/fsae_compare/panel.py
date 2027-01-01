"""The comparison panel (ipywidgets): one row per value of the car, one column per variant.

    panel = FC.ComparePanel(study, "suspension_geometry", n_variants=3)
    panel.show()

* Each variant is a column of boxes that start at the car-as-built value. Change any box: the cell turns orange and
  that value is changed in that variant only. Name the variants in the top row.
* **Add variant** copies the last column, so a family of changes is quick to type (e.g. three different A-arm moves).
* **Run comparison** runs the car as built and every variant through the events (cached: an unchanged variant is not
  re-run), ranks them by the chosen objective and fills the tabs below: ranking, changes from the car as built, laps,
  g-g, the subsystem's own tables and drawings, what each variant changed and any checks.
* **Add a value** puts any other value of the car (all of both config files) in as a new row.
* Values marked ⚠ did not change any event time when nudged on the car as built (fsae_compare/lap_effect.csv); their
  effect is in the detail tab only, or the value is overridden (e.g. by the hard-point files).
* ``panel.variants()`` gives the variants as code (FC.Variant), ``panel.comparison`` the last result,
  ``panel.set_variants([...])`` fills the columns from code, Save / Load keep a set in designs/compare/.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import catalog as CAT
from .study import EVENTS, OBJECTIVES, Variant, current_value, list_sets, load_set, save_set
from .details import detail

ORANGE = "2px solid #eb6834"
NONE_BORDER = ""
EVENT_CHOICES = ("acceleration", "skidpad", "autocross", "endurance")
LAP_CHANNELS = ("speed", "time gained", "lateral g", "longitudinal g", "roll", "rpm", "gear")


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (float, int)) and isinstance(b, (float, int)) and not isinstance(a, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    return str(a).strip() == str(b).strip()


class ComparePanel:
    def __init__(self, study, subsystem="suspension_geometry", n_variants=3, variants=None, params=None, run=None,
                 title=None, objective="dynamic events total [pts]"):
        import ipywidgets as W
        self.W = W
        self.study = study
        self.subsystem = subsystem if isinstance(subsystem, str) else "custom"
        if params is None:
            params = CAT.subsystem(subsystem) if subsystem in CAT.SUBSYSTEMS else []
        self.params = list(params)
        self.run_folder = run
        self.title = title or (CAT.SUBSYSTEMS[subsystem][0] if subsystem in CAT.SUBSYSTEMS else "Compare variants")
        self.objective = objective
        self.base = {p.key: self._base_display(p) for p in self.params}
        self.names = [f"variant {i + 1}" for i in range(n_variants)]
        self.vals = [dict(self.base) for _ in range(n_variants)]
        self.comparison = None
        self._all = None
        self._build()
        if variants:
            self.set_variants(variants)

    # ------------------------------------------------------------------ values
    def _base_display(self, p):
        v = current_value(self.study.car, p.key, self.study.design)
        try:
            d = p.to_display(v)
        except Exception:
            d = v
        if p.kind == "num" and d is not None:
            d = float(f"{d:.6g}")
        return d

    def _changes(self, i):
        out = {}
        for p in self.params:
            v, b = self.vals[i].get(p.key), self.base.get(p.key)
            if p.kind == "num" and (v is None or (isinstance(v, str) and not v.strip())):
                continue
            if p.kind == "num" and isinstance(v, str):
                v = float(v)
            if _same(v, b):
                continue
            out[p.key] = p.from_display(v)
        return out

    def variants(self):
        """The columns as FC.Variant objects (only the values that differ from the car as built)."""
        return [Variant(n.strip() or f"variant {i + 1}", self._changes(i)) for i, n in enumerate(self.names)]

    def set_variants(self, variants):
        """Fill the columns from code: a list of FC.Variant (their keys are added as rows if missing)."""
        variants = list(variants)
        allp = None
        for v in variants:
            for k in v.changes:
                if not any(p.key == k for p in self.params):
                    allp = allp or {p.key: p for p in CAT.all_params(self.study.car.cfg, self.study.car.ptc)}
                    p = allp.get(k) or self._adhoc_param(k)
                    self.params.append(p)
                    self.base[k] = self._base_display(p)
        self.names = [v.name for v in variants]
        self.vals = []
        for v in variants:
            d = dict(self.base)
            for k, x in v.changes.items():
                p = next(p for p in self.params if p.key == k)
                d[k] = self._to_display_any(p, x)
            self.vals.append(d)
        self._rebuild_grid()

    def _adhoc_param(self, key):
        unit = "mm" if key.startswith("susp.") and key.split(".")[-1] in ("dx", "dy", "dz") else ""
        return CAT.Param(key, key, unit, 1.0, 0.1, "num", (), "added", "")

    def _to_display_any(self, p, x):
        from fsae_vd.units import parse_quantity
        if isinstance(x, str) and p.kind in ("num", "list"):
            x = parse_quantity(x, angle_field=p.key.endswith("_deg"))
        try:
            d = p.to_display(x)
            return float(f"{d:.6g}") if p.kind == "num" and d is not None else d
        except Exception:
            return x

    # ------------------------------------------------------------------ widgets
    def _cell(self, p, i):
        W = self.W
        v = self.vals[i].get(p.key)
        lay = W.Layout(width="140px")
        if p.kind == "bool":
            w = W.Checkbox(value=bool(v), indent=False, layout=W.Layout(width="140px"))
        elif p.kind == "choice":
            opts = list(p.options)
            if v is not None and v not in opts:
                opts = [v] + opts
            w = W.Dropdown(options=opts, value=v if v in opts else (opts[0] if opts else None), layout=lay)
        elif p.kind == "int":
            w = W.IntText(value=int(v) if v is not None else 0, step=int(max(1, p.step)), layout=lay)
        elif p.kind == "num" and self.base.get(p.key) is not None:
            w = W.FloatText(value=float(v) if v not in (None, "") else float(self.base[p.key]), step=p.step, layout=lay)
        else:                                            # list, text, or a number the car does not have yet
            w = W.Text(value="" if v is None else str(v), placeholder="(not set)", layout=lay)

        def on(change, key=p.key, i=i, w=w, kind=p.kind):
            val = change["new"]
            if kind == "num" and isinstance(w, W.Text):
                val = val.strip()
                if val:
                    try:
                        float(val)
                    except ValueError:
                        w.layout.border = "2px solid #b3261e"
                        return
                else:
                    val = None
            self.vals[i][key] = val
            self._mark(w, key, i)
        w.observe(on, names="value")
        self._mark(w, p.key, i)
        return w

    def _mark(self, w, key, i):
        v, b = self.vals[i].get(key), self.base.get(key)
        empty = v is None or (isinstance(v, str) and not v.strip())
        changed = not (empty and b is None) and not _same(v, b)
        w.layout.border = ORANGE if changed else NONE_BORDER

    def _row_label(self, p):
        W = self.W
        warn = "NO LAP EFFECT" in p.note
        txt = ("⚠ " if warn else "") + p.title
        lab = W.HTML(f"<span title='{(p.key + ' - ' + p.note).replace(chr(39), '')}'>{txt}</span>",
                     layout=W.Layout(width="380px"))
        b = self.base.get(p.key)
        bs = "(not set)" if b is None else (f"{b:.5g}" if isinstance(b, float) else str(b))
        return lab, W.HTML(f"<span style='color:#666'>{bs}</span>", layout=W.Layout(width="120px"))

    def _rebuild_grid(self):
        W = self.W
        name_boxes = []
        for i, n in enumerate(self.names):
            t = W.Text(value=n, layout=W.Layout(width="140px"))

            def on(change, i=i):
                self.names[i] = change["new"]
            t.observe(on, names="value")
            name_boxes.append(t)
        head = W.HBox([W.HTML("<b>value</b> <span style='color:#666'>(hover for the config key; ⚠ = does not move the "
                              "quasi-steady lap)</span>", layout=W.Layout(width="380px")),
                       W.HTML("<b>as built</b>", layout=W.Layout(width="120px"))] + name_boxes)
        groups = {}
        for p in self.params:
            groups.setdefault(p.group or "values", []).append(p)
        acc_children, titles = [], []
        for g, ps in groups.items():
            rows = []
            for p in ps:
                lab, base = self._row_label(p)
                rows.append(W.HBox([lab, base] + [self._cell(p, i) for i in range(len(self.names))]))
            acc_children.append(W.VBox(rows))
            n_changed = sum(1 for p in ps for i in range(len(self.names)) if p.key in self._changes(i))
            titles.append(f"{g}  ({len(ps)} values" + (f", {n_changed} changed" if n_changed else "") + ")")
        acc = W.Accordion(children=acc_children)
        for i, t in enumerate(titles):
            acc.set_title(i, t)
        acc.selected_index = 0 if acc_children else None
        self.grid_box.children = [head, acc]

    def _build(self):
        W = self.W
        self.grid_box = W.VBox()
        self.b_add = W.Button(description="Add variant", icon="plus", tooltip="a new column, copied from the last one")
        self.b_del = W.Button(description="Remove last", icon="minus")
        self.b_reset = W.Button(description="Reset values", icon="undo", tooltip="every variant back to the car as built")
        self.b_add.on_click(lambda _b: self._guard(self.add_variant))
        self.b_del.on_click(lambda _b: self._guard(self.remove_variant))
        self.b_reset.on_click(lambda _b: self._guard(self.reset))
        # any value
        self.any_box = W.Combobox(placeholder="type to search every value of the car (e.g. camber, sprocket, ClA)",
                                  ensure_option=False, layout=W.Layout(width="520px"))
        self.b_any = W.Button(description="Add a value", icon="plus-square")
        self.b_any.on_click(lambda _b: self._guard(self.add_param_from_box))
        self.any_box.observe(lambda c: self._fill_any_options(), names="value")
        # run
        self.events = [W.Checkbox(value=True, description=e, indent=False, layout=W.Layout(width="115px")) for e in EVENT_CHOICES]
        objs = list(OBJECTIVES)
        self.obj = W.Dropdown(options=objs, value=self.objective if self.objective in objs else objs[0], description="best by",
                              layout=W.Layout(width="360px"))
        self.b_run = W.Button(description="Run comparison", button_style="primary", icon="play")
        self.b_run.on_click(lambda _b: self._guard(self.run))
        self.progress = W.IntProgress(value=0, min=0, max=1, layout=W.Layout(width="220px", visibility="hidden"))
        self.status = W.HTML()
        # save / load sets
        self.set_name = W.Text(placeholder="name for this set of variants", layout=W.Layout(width="240px"))
        self.b_save = W.Button(description="Save set", icon="save")
        self.sets = W.Dropdown(options=[""] + list_sets(), layout=W.Layout(width="240px"))
        self.b_load = W.Button(description="Load set", icon="folder-open")
        self.b_save.on_click(lambda _b: self._guard(self.save_set))
        self.b_load.on_click(lambda _b: self._guard(self.load_set))
        self.b_results = W.Button(description="Save results", icon="download",
                                  tooltip="tables and figures of the last comparison into this notebook's results folder")
        self.b_results.on_click(lambda _b: self._guard(self.save_results))
        # outputs
        self.out = {k: W.Output() for k in ("ranking", "changes", "laps", "gg", "detail", "what")}
        self.lap_event = W.Dropdown(options=EVENT_CHOICES, value="autocross", description="event", layout=W.Layout(width="230px"))
        self.lap_ch = W.SelectMultiple(options=LAP_CHANNELS, value=("speed", "time gained"), rows=4, description="channels")
        self.lap_event.observe(lambda c: self._guard(self._render_laps), names="value")
        self.lap_ch.observe(lambda c: self._guard(self._render_laps), names="value")
        self.gg_event = W.Dropdown(options=EVENT_CHOICES, value="autocross", description="event", layout=W.Layout(width="230px"))
        self.gg_event.observe(lambda c: self._guard(self._render_gg), names="value")
        self.obj.observe(lambda c: self._guard(self._render_ranking) if self.comparison else None, names="value")
        tabs = W.Tab(children=[self.out["ranking"], self.out["changes"], W.VBox([W.HBox([self.lap_event, self.lap_ch]), self.out["laps"]]),
                               W.VBox([self.gg_event, self.out["gg"]]), self.out["detail"], self.out["what"]])
        for i, t in enumerate(["ranking", "change from as built", "laps", "g-g", "subsystem detail", "what changed / checks"]):
            tabs.set_title(i, t)
        self.tabs = tabs
        self._rebuild_grid()
        self.widget = W.VBox([
            W.HTML(f"<h3 style='margin:4px 0'>{self.title}</h3><span style='color:#555'>One column per variant. Change a box "
                   "(it turns orange) to change that value in that variant; everything else stays as built. "
                   "<b>Run comparison</b> runs them all and ranks them.</span>"),
            self.grid_box,
            W.HBox([self.b_add, self.b_del, self.b_reset]),
            W.HBox([self.any_box, self.b_any]),
            W.HBox(self.events + [self.obj]),
            W.HBox([self.b_run, self.progress, self.b_results]),
            self.status,
            W.HBox([self.set_name, self.b_save, self.sets, self.b_load]),
            tabs])

    def show(self):
        from IPython.display import display
        display(self.widget)

    def _say(self, text, bad=False):
        self.status.value = f"<span style='color:{'#b3261e' if bad else 'inherit'}'>{text}</span>"

    def _guard(self, fn):
        try:
            return fn()
        except Exception as e:
            self._say(f"{type(e).__name__}: {e}", bad=True)

    # ------------------------------------------------------------------ actions
    def add_variant(self, name=None, copy_from=-1):
        src = self.vals[copy_from] if self.vals else self.base
        self.vals.append(dict(src))
        self.names.append(name or f"variant {len(self.names) + 1}")
        self._rebuild_grid()

    def remove_variant(self):
        if len(self.names) <= 1:
            raise ValueError("keep at least one variant")
        self.vals.pop()
        self.names.pop()
        self._rebuild_grid()

    def reset(self):
        self.vals = [dict(self.base) for _ in self.names]
        self._rebuild_grid()
        self._say("every variant is back to the car as built")

    def _all_params(self):
        if self._all is None:
            self._all = {p.key: p for p in CAT.all_params(self.study.car.cfg, self.study.car.ptc)}
            for p in CAT.point_moves():
                self._all.setdefault(p.key, p)
        return self._all

    def _fill_any_options(self):
        txt = (self.any_box.value or "").lower()
        if len(txt) < 2:
            return
        opts = [f"{p.key}  |  {p.label}" for p in self._all_params().values() if txt in p.key.lower() or txt in p.label.lower()]
        self.any_box.options = tuple(opts[:200])

    def add_param(self, key):
        """Add any value of the car as a row (key from FC.find / FC.all_params)."""
        if any(p.key == key for p in self.params):
            raise ValueError(f"{key} is already a row")
        p = self._all_params().get(key)
        if p is None:
            raise KeyError(f"unknown value '{key}' (FC.find('...') lists them)")
        p = CAT.mark_effect([CAT.Param(**{**p.__dict__, "group": "added values"})])[0]
        self.params.append(p)
        self.base[key] = self._base_display(p)
        for d in self.vals:
            d[key] = self.base[key]
        self._rebuild_grid()

    def add_param_from_box(self):
        key = (self.any_box.value or "").split("|")[0].strip()
        self.add_param(key)
        self.any_box.value = ""
        self._say(f"added {key}")

    def save_set(self):
        name = self.set_name.value.strip()
        if not name:
            raise ValueError("type a name for the set")
        p = save_set(self.variants(), name)
        self.sets.options = [""] + list_sets()
        self._say(f"saved {len(self.names)} variants to {p}")

    def load_set(self):
        name = self.sets.value
        if not name:
            raise ValueError("pick a saved set")
        self.set_variants(load_set(name))
        self._say(f"loaded '{name}'")

    def run(self):
        """Run the comparison (the car as built + every column). Returns the Comparison."""
        vs = self.variants()
        events = tuple(e.description for e in self.events if e.value)
        if not events:
            raise ValueError("tick at least one event")
        empty = [v.name for v in vs if not v.changes]
        self.progress.layout.visibility = "visible"
        self.progress.max = len(vs) + 1

        def prog(i, n, name):
            self.progress.value = i
            self._say(f"running {name} ({i + 1}/{n})..." if name != "done" else "done")
        self.b_run.disabled = True
        try:
            cmp = self.study.compare([v for v in vs if v.changes], events=events, progress=prog)
        finally:
            self.b_run.disabled = False
            self.progress.layout.visibility = "hidden"
        self.comparison = cmp
        best = cmp.best(self.obj.value)
        msg = f"<b>best by {self.obj.value}: {best}</b>" if best else "no variant ran"
        if best:
            d = cmp.delta()
            if self.obj.value in d.index and best in d:
                msg += f" ({d.loc[self.obj.value, best]:+.4g} against the car as built)"
        gaps = [n for n, r in cmp.results.items() if "none" in getattr(r.res, "source", {}).values()]
        if gaps:
            msg += (f". <span style='color:#b3261e'>No total for {', '.join(gaps)}: an event has to be solved first "
                    "(see checks; study.solve(panel.comparison, name))</span>")
        if empty:
            msg += f". Not run (no change from the car as built): {', '.join(empty)}"
        if cmp.failed:
            msg += f". <span style='color:#b3261e'>Failed: {'; '.join(f'{k}: {v}' for k, v in cmp.failed.items())}</span>"
        self._say(msg)
        self._render_all()
        return cmp

    def save_results(self):
        if self.comparison is None:
            raise ValueError("run a comparison first")
        if self.run_folder is None:
            raise ValueError("this panel has no results folder (ComparePanel(..., run=RUN))")
        n = len(list(self.run_folder.dir.glob("comparison_*")))
        sub = f"comparison_{n + 1}"
        d = self.comparison.save(self.run_folder, sub)
        self._say(f"saved to {d}")

    # ------------------------------------------------------------------ rendering
    def _show_fig(self, fig):
        import matplotlib.pyplot as plt
        from IPython.display import display
        if fig is not None:
            display(fig)
            plt.close(fig)

    def _render_all(self):
        for fn in (self._render_ranking, self._render_changes, self._render_laps, self._render_gg, self._render_detail,
                   self._render_what):
            self._guard(fn)

    def _render_ranking(self):
        from IPython.display import display
        cmp = self.comparison
        o = self.out["ranking"]
        o.clear_output(wait=True)
        with o:
            s = cmp.summary(self.obj.value)
            display(_style_summary(s, self.obj.value))
            display(cmp.best_per_event())
            self._show_fig(cmp.plot_metric(self.obj.value))

    def _render_changes(self):
        cmp = self.comparison
        o = self.out["changes"]
        o.clear_output(wait=True)
        with o:
            self._show_fig(cmp.plot_deltas(objective_row=self.obj.value if self.obj.value.endswith("[pts]") else "dynamic events total [pts]"))
            self._show_fig(cmp.plot_points())

    def _render_laps(self):
        if self.comparison is None:
            return
        o = self.out["laps"]
        o.clear_output(wait=True)
        with o:
            self._show_fig(self.comparison.plot_laps(self.lap_event.value, channels=tuple(self.lap_ch.value) or ("speed",)))

    def _render_gg(self):
        if self.comparison is None:
            return
        o = self.out["gg"]
        o.clear_output(wait=True)
        with o:
            self._show_fig(self.comparison.plot_gg(self.gg_event.value))

    def _render_detail(self):
        from IPython.display import display, HTML
        import matplotlib.figure as mf
        o = self.out["detail"]
        o.clear_output(wait=True)
        with o:
            for title, x in detail(self.comparison, self.subsystem):
                display(HTML(f"<h4 style='margin:10px 0 2px'>{title}</h4>"))
                if isinstance(x, mf.Figure):
                    self._show_fig(x)
                else:
                    display(x)

    def _render_what(self):
        from IPython.display import display, HTML
        cmp = self.comparison
        o = self.out["what"]
        o.clear_output(wait=True)
        with o:
            display(HTML("<h4>What each variant changed (as entered; SI or mm / deg for suspension)</h4>"))
            ch = cmp.changes()
            display(ch if len(ch) else pd.DataFrame({"": ["no changes"]}))
            display(HTML("<h4>Checks</h4>"))
            ck = cmp.checks()
            display(ck if len(ck) else pd.DataFrame({"checks": ["none tripped"]}))
            display(HTML("<h4>Every number of every run</h4>"))
            display(cmp.table())
            if cmp.run_times:
                display(HTML("<span style='color:#666'>run time [s]: " +
                             ", ".join(f"{k} {v:.1f}" for k, v in cmp.run_times.items()) + " (0 = from the cache)</span>"))


def _style_summary(s, objective):
    """Highlight the best run's row and color the time / points changes."""
    def color(v, good_negative=True):
        if not isinstance(v, (int, float, np.floating)) or not np.isfinite(v) or abs(v) < 1e-9:
            return ""
        good = (v < 0) if good_negative else (v > 0)
        return f"color: {'#1b7f3b' if good else '#b3261e'}"
    st = s.style
    for c in s.columns:
        if c.startswith("Δ"):
            neg = "[s]" in c
            st = st.map(lambda v, neg=neg: color(v, neg), subset=[c])
    if "rank" in s:
        st = st.apply(lambda r: ["background-color: #fdebd0; font-weight: bold" if str(r.get("rank")) == "1" else "" for _ in r], axis=1)
    return st.format(precision=4, na_rep="")
