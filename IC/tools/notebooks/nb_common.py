"""Cells shared by every notebook generator (tools/notebooks/make_*_notebook.py).

Every notebook has the same front: a title cell that says what it does, how long it runs and where the results
go (``header``), then ONE settings cell (the first code cell) that holds everything meant to be changed. The rest runs
top to bottom without edits.

Every notebook writes its figures and tables to  results/<notebook>/<date_time>/  (one folder per
run; results/<notebook>/latest points at the newest) through RUN.fig / RUN.table, and runs on the
tracks of one TRACK SET (configs/tracks/<name>.yaml), chosen at the top of the notebook.
"""

TRACK_SETTINGS = '''
# ============================ TRACKS: change these to simulate other tracks ============================
# A track set says which track file each event uses (configs/tracks/README.md explains how to add one).
TRACK_SET = "ic_2026"      # configs/tracks/ic_2026.yaml -> data/tracks/ic_tracks2026/  (IC car, Michigan 2026)
                           # or another set ("ic_2027"), a path to a track-set .yaml, or a folder of track .csv
                           # files, e.g. "data/tracks/testday_2026-04-12" (events found from the file names)
TRACK_OVERRIDE = {}        # swap single events, e.g. {"autocross": "data/tracks/ic_tracks2026/autocross_2024.csv"}
                           #                       or {"endurance": "data/tracks/ic_tracks2026/endurance_2026_full_site.csv"}
EXTRA_TRACKS = []          # more tracks to lap, e.g. ["data/logs/<test day run>.xrk"] (a logged run becomes its course)
# ========================================================================================================
'''


def run_setup(name: str) -> str:
    """Code appended to a notebook's setup cell: the track choice, the per-run results folder and save helpers."""
    return TRACK_SETTINGS + f'''
# --- results of this run: results/{name}/<date_time>/  (results/{name}/latest -> newest run)
from fsae_vd import notebook_utils as nu
TS = nu.load_track_set(TRACK_SET, override=TRACK_OVERRIDE, extra=EXTRA_TRACKS)
RUN = nu.start_run("{name}")
OUT = RUN.dir
def save(fig, name, sub=None):
    """figure -> OUT/[sub/]name.png (returns the figure so it still shows)"""
    return RUN.fig(fig, name, sub)
def save_table(df, name, sub=None, index=True):
    """table -> OUT/[sub/]name.csv (returns it)"""
    return RUN.table(df, name, sub, index)
print(TS)
'''


def tracks_section(md, code, ds_expr="0.5", images=False, title="Tracks of this run"):
    md(f"""
## {title}
The tracks come from the **track set** chosen at the top of the notebook (`TRACK_SET`, default `ic_2026` =
`configs/tracks/ic_2026.yaml` → `data/tracks/ic_tracks2026/`). The first table shows which file each event uses.
The events use those files. Every other track in the set's folder, plus `EXTRA_TRACKS`, is run as an extra lap further down.

**To run on other tracks** (another year, a test day, the EV car):
* swap one event: `TRACK_OVERRIDE = {{"autocross": "data/tracks/ic_tracks2026/autocross_2024.csv"}}`
* use a folder of track files: `TRACK_SET = "data/tracks/<folder>"` (each event's file is found from its name: `acceleration*`, `skidpad*`, `autocross*`, `endurance*`, `brake*`)
* add a reusable set: copy `configs/tracks/ic_2026.yaml` to `configs/tracks/<new name>.yaml`, edit the folder and file names, then set `TRACK_SET = "<new name>"`

Then re-run the notebook. Its results go to a new dated folder, and `track_set.csv` records which tracks it used.
""")
    src = f'''
display(save_table(TS.table(), "track_set"))
if TS.missing(): print("MISSING track files:", TS.missing())
TRACKS = nu.track_catalog({ds_expr}, TS)
display(save_table(nu.track_table(TRACKS, TS).round(2), "tracks_in_set"))
save(nu.plot_tracks(TRACKS), "tracks_in_set");
'''
    if images:
        src += '''_imgs = nu.track_images(TS)
if _imgs: save(nu.show_images(_imgs), "track_layouts");
'''
    code(src)


def finish(code):
    code('''
manifest = RUN.finish()
display(manifest.groupby("kind").size().rename("files"))
''')


# --------------------------------------------------------------------------- the common front of every notebook
def usage(minutes, results, settings="the first code cell (**SETTINGS**)", laps=None):
    """The table every notebook opens with: how to run it, what to change, where the results go, which lap solver.
    ``laps``: "qss" (laps from the archived quasi-steady solver, with a multibody section), "qss-only" (no multibody
    section in the notebook), "mb" (multibody laps) or None (no laps)."""
    rows = [("Run", f"*Run All* (Kernel > Restart & Run All). About {minutes} on a laptop."),
            ("Change", f"only {settings}; every other cell runs as it is."),
            ("Results", f"`{results}` (one folder per run; `latest` is the newest).")]
    if laps in ("qss", "qss-only"):
        where = ("the *Predictive check* section here, and `notebooks/multibody/`" if laps == "qss" else
                 "`notebooks/multibody/`")
        rows.append(("Lap times", "the studies here use the **archived quasi-steady solver** (`legacy/qss`): seconds per lap, "
                     "right for ranking many variants against each other. Times and points to quote come from the "
                     f"**multibody model**: {where}."))
    elif laps == "mb":
        rows.append(("Lap times", "the **multibody model**: an optimal lap of the transient car, driven back in the time "
                     "domain by the predictive driver and graded A to F. No quasi-steady solver."))
    return "| | |\n|---|---|\n" + "\n".join(f"| **{k}** | {v} |" for k, v in rows)


def header(title, what, minutes, results, settings="the first code cell (**SETTINGS**)", laps=None, more=""):
    """Markdown of a notebook's first cell: title, what it does, the ``usage`` table, then ``more``."""
    return f"# {title}\n{what.strip()}\n\n{usage(minutes, results, settings, laps)}\n{more.strip()}"


SETTINGS_BAR = "# ============================ SETTINGS: everything meant to be changed is in this cell ====================\n"

MB_SETTINGS = '''
# ---- predictive check on the multibody model (section "Predictive check") ----
MB_LEVEL = "quick"                          # "quick" (axle model, ~2 min), "standard" (corner model, ~10 min) or
                                            # "predictive" (full multibody, split rear axle: the numbers to quote; hours with a course)
MB_EVENTS = ("acceleration", "skidpad")     # add "autocross" (quick ~5 min, standard ~30 min, predictive ~2.5 h) and "endurance"
'''


def predictive_section(md, code, cfg="cfg", ptc="ptc", qss="res", number=""):
    """A section that runs the events on the multibody model next to the notebook's quasi-steady laps (``qss``: the
    notebook's event result with .times, or None)."""
    md(f"""
## {number}Predictive check: the events on the multibody model
The laps above come from the archived quasi-steady solver. This section solves the events of `MB_EVENTS` on the transient
multibody car (`fsae_vd.mb_events`): the optimizer drives the model as fast as it can, the predictive driver then drives
that lap back in the time domain, and the run is graded (**A** drivable and optimal ... **F** do not use). `MB_LEVEL` in
the settings cell picks the model: `quick` for a look, `predictive` for the numbers to quote. Points need the event's
best time (`events.tmin_*`). More (endurance with heat and fuel, setup slopes, the panel): `notebooks/multibody/`.
""")
    q = f"{qss}.times" if qss else "{}"
    code(f'''
from fsae_vd import mb_study as MB, mb_events as ME
MBS = MB.Study({cfg}, {ptc}, TS, ROOT)
with ME.quiet():                                   # solver search warnings are not shown
    mb = ME.run_events_mb(MBS, events=MB_EVENTS, level=MB_LEVEL, stage=print)
for n in mb.notes: print("note:", n)
mb_table = mb.table()
mb_table["quasi-steady_s"] = pd.Series({{e: float(t) for e, t in dict({q}).items() if e in mb_table.index}})
mb_table["logged_s"] = pd.Series({{e: (r.log or {{}}).get("time") for e, r in mb.laps.items()}})
display(save_table(mb_table.round(3), "multibody_events"))
for e, r in mb.laps.items():
    print(f"{{e}}: grade {{r.grade}}")
    for level, text in r.checks: print(f"   [{{level}}] {{text}}")
_E = getattr(mb.laps.get("endurance"), "endurance", None)      # the whole distance, when "endurance" is in MB_EVENTS (not at "quick")
if _E is not None:
    print(f"endurance {{_E.time:.1f}} s; standing start {{_E.standing:.2f}} s; largest torque change {{100 * _E.torque_change:.1f}} %")
    display(save_table(_E.laps.round(3), "multibody_endurance_laps"))
''')
