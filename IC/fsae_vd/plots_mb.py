"""Interactive figures of a multibody lap (plotly: hover for values, drag to zoom, double-click to reset,
click a legend entry to hide it). Every function takes an ``mb_study.MBResult`` and an optional
distance ``s_mark`` [m] that is marked on the figure (the panel's distance slider).

    track_map(r)        racing line on the track, colored by speed, with the center line and the edges
    speed(r, others)    speed vs distance: optimal lap, quasi-steady, logged run, replay, other runs
    inputs(r)           steer, drive and brake
    gg(r)               g-g diagram of the optimal lap against the quasi-steady one
    loads(r)            wheel loads and (corner model) tire use and slip
    attitude(r)         roll, pitch, heave, body slip, yaw rate
    robustness(r)       replay vs optimum: speed and lateral offset along the lap
    powertrain(r)       axle torque against its limits, power drawn (corner model)
    sweep_plot(df, ...) lap time against a swept setup value
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAVE_PLOTLY = True
except ImportError:                                  # pragma: no cover
    HAVE_PLOTLY = False

from .units import G0

CORNERS = ("fl", "fr", "rl", "rr")
C_OCP, C_QSS, C_LOG, C_RP = "#e34948", "#2a78d6", "#8a8984", "#008300"
C_CORNER = {"fl": "#2a78d6", "fr": "#e34948", "rl": "#eda100", "rr": "#6250d6"}
LAYOUT = dict(template="plotly_white", height=380, margin=dict(l=60, r=20, t=40, b=45),
              legend=dict(orientation="h", y=1.08, x=0), hovermode="x unified")


def _need():
    if not HAVE_PLOTLY:
        raise ImportError("plotly is needed for the interactive figures (pip install plotly)")


def _mark(fig, s_mark, rows=None):
    if s_mark is None:
        return fig
    if rows is None:
        fig.add_vline(x=s_mark, line=dict(color="#555", width=1, dash="dot"))
    else:
        for rr in rows:
            fig.add_vline(x=s_mark, line=dict(color="#555", width=1, dash="dot"), row=rr, col=1)
    return fig


def _deg(x):
    return np.degrees(np.asarray(x, float))


def track_map(r, s_mark=None, height=520):
    from .mb_study import racing_line
    _need()
    tr, df = r.track, r.df
    s = df["s"].to_numpy()
    fig = go.Figure()
    tx, ty = np.asarray(tr.x), np.asarray(tr.y)
    hd = np.unwrap(np.arctan2(np.gradient(ty), np.gradient(tx)))
    hw = 0.05 if r.settings.center_line else (min(r.settings.half_width, 1.5) if r.event == "skidpad" else r.settings.half_width)
    own = getattr(tr, "has_boundaries", False) and not r.settings.center_line     # the track's own edges
    for sign in (1, -1):
        hw_s = (tr.w_left if sign == 1 else tr.w_right) if own else hw
        fig.add_trace(go.Scatter(x=tx - sign * hw_s * np.sin(hd), y=ty + sign * hw_s * np.cos(hd), mode="lines",
                                 line=dict(color="#c9c8c3", width=1), hoverinfo="skip", showlegend=sign == 1,
                                 name="track edge"))
    fig.add_trace(go.Scatter(x=tx, y=ty, mode="lines", line=dict(color="#c9c8c3", width=1, dash="dash"),
                             name="center line", hoverinfo="skip"))
    x, y = racing_line(tr, s, df["n"].to_numpy())
    kmh = 3.6 * df["speed"].to_numpy()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers+lines", name="optimal line",
                             line=dict(color="rgba(0,0,0,0.15)", width=1),
                             marker=dict(size=5, color=kmh, colorscale="Turbo", showscale=True,
                                         colorbar=dict(title="km/h", thickness=12)),
                             customdata=np.c_[s, kmh, df["n"]],
                             hovertemplate="s %{customdata[0]:.0f} m<br>%{customdata[1]:.1f} km/h<br>"
                                           "offset %{customdata[2]:.2f} m<extra></extra>"))
    fig.add_trace(go.Scatter(x=[x[0]], y=[y[0]], mode="markers", marker=dict(size=11, symbol="triangle-up", color="#222"),
                             name="start", hoverinfo="skip"))
    if s_mark is not None:
        xm, ym = racing_line(tr, np.array([s_mark]), np.array([np.interp(s_mark, s, df["n"])]))
        fig.add_trace(go.Scatter(x=xm, y=ym, mode="markers", marker=dict(size=16, color="#222", symbol="circle-open",
                                                                       line=dict(width=3)), name=f"s = {s_mark:.0f} m"))
    fig.update_layout(**{**LAYOUT, "height": height, "hovermode": "closest"},
                      title=f"{r.event}: optimal line ({r.settings.model} model)")
    fig.update_yaxes(scaleanchor="x", scaleratio=1, showgrid=False, zeroline=False)
    fig.update_xaxes(showgrid=False, zeroline=False)
    return fig


def speed(r, others: dict | None = None, s_mark=None):
    _need()
    df = r.df
    fig = go.Figure()
    if r.log and r.log.get("trace") is not None:
        lg = r.log["trace"]
        fig.add_trace(go.Scatter(x=lg["s"], y=3.6 * lg["v"], name="logged", line=dict(color=C_LOG, width=1.2)))
    if r.qss is not None:
        fig.add_trace(go.Scatter(x=np.asarray(r.qss.s), y=3.6 * np.asarray(r.qss.v),
                                 name=f"quasi-steady {float(r.qss.time):.3f} s", line=dict(color=C_QSS, width=1.5)))
    if r.replay is not None and len(r.replay.df):
        rp = r.replay.df
        fig.add_trace(go.Scatter(x=rp["s"], y=3.6 * np.hypot(rp["u"], rp["v"]), name="replay",
                                 line=dict(color=C_RP, width=1, dash="dot")))
    for nm, o in (others or {}).items():
        fig.add_trace(go.Scatter(x=o.df["s"], y=3.6 * o.df["speed"], name=f"{nm} {o.time:.3f} s", line=dict(width=1.2)))
    fig.add_trace(go.Scatter(x=df["s"], y=3.6 * df["speed"], name=f"optimal {r.time:.3f} s", line=dict(color=C_OCP, width=2)))
    fig.update_layout(**LAYOUT, title="speed", xaxis_title="distance [m]", yaxis_title="speed [km/h]")
    return _mark(fig, s_mark)


def inputs(r, s_mark=None):
    _need()
    df = r.df
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("steer at the road wheels", "drive and brake"))
    fig.add_trace(go.Scatter(x=df["s"], y=_deg(df["delta"]), name="steer [deg]", line=dict(color="#222")), 1, 1)
    if "T_drive" in df:
        fig.add_trace(go.Scatter(x=df["s"], y=df["T_drive"], name="drive torque [N m]", line=dict(color=C_RP)), 2, 1)
        fig.add_trace(go.Scatter(x=df["s"], y=df["T_drive_max"], name="drive limit", line=dict(color=C_RP, dash="dot", width=1)), 2, 1)
        fig.add_trace(go.Scatter(x=df["s"], y=-df["T_brake"], name="brake torque [N m] (neg.)", line=dict(color=C_OCP)), 2, 1)
    else:
        fig.add_trace(go.Scatter(x=df["s"], y=df["F_drive"], name="drive force [N]", line=dict(color=C_RP)), 2, 1)
        fig.add_trace(go.Scatter(x=df["s"], y=-df["F_brake"], name="brake force [N] (neg.)", line=dict(color=C_OCP)), 2, 1)
    fig.update_layout(**{**LAYOUT, "height": 520}, title="driver inputs")
    fig.update_xaxes(title_text="distance [m]", row=2, col=1)
    return _mark(fig, s_mark, rows=(1, 2))


def _ay(df, m):
    if "ay" in df:
        return df["ay"].to_numpy()
    cd, sd = np.cos(df["delta"]), np.sin(df["delta"])
    fy = (df["Fx_fl"] + df["Fx_fr"]) * sd + (df["Fy_fl"] + df["Fy_fr"]) * cd + df["Fy_rl"] + df["Fy_rr"]
    return (fy / m).to_numpy()


def _ax(df, m):
    if "ax" in df:
        return df["ax"].to_numpy()
    v = df["speed"].to_numpy()
    return np.gradient(v, df["t"].to_numpy())


def gg(r, s_mark=None):
    _need()
    df = r.df
    mass = getattr(r, "mass", None) or 280.0
    ay, ax = _ay(df, mass) / G0, _ax(df, mass) / G0
    fig = go.Figure()
    if r.qss is not None:
        fig.add_trace(go.Scatter(x=np.asarray(r.qss.ay) / G0, y=np.asarray(r.qss.ax) / G0, mode="markers",
                                 marker=dict(size=3, color=C_QSS, opacity=0.4), name="quasi-steady"))
    fig.add_trace(go.Scatter(x=ay, y=ax, mode="markers", marker=dict(size=5, color=df["speed"] * 3.6, colorscale="Turbo",
                                                                     showscale=True, colorbar=dict(title="km/h", thickness=12)),
                             customdata=np.c_[df["s"]], name="optimal",
                             hovertemplate="s %{customdata[0]:.0f} m<br>ay %{x:.2f} g<br>ax %{y:.2f} g<extra></extra>"))
    if s_mark is not None:
        i = int(np.argmin(np.abs(df["s"] - s_mark)))
        fig.add_trace(go.Scatter(x=[ay[i]], y=[ax[i]], mode="markers", name=f"s = {s_mark:.0f} m",
                                 marker=dict(size=16, symbol="circle-open", color="#222", line=dict(width=3))))
    fig.update_layout(**{**LAYOUT, "height": 460, "hovermode": "closest"}, title="g-g diagram",
                      xaxis_title="lateral [g]", yaxis_title="longitudinal [g]")
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def loads(r, s_mark=None):
    _need()
    df = r.df
    corner = "util_fl" in df and "slip_ratio_fl" in df
    rows = 3 if corner else 2
    titles = ("wheel load [N]", "tire use (1 = at the limit)", "slip angle [deg] / slip ratio x 10")[:rows] if corner \
        else ("wheel load [N]", "tire use (1 = at the limit)")
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.07, subplot_titles=titles)
    for c in CORNERS:
        col = C_CORNER[c]
        fig.add_trace(go.Scatter(x=df["s"], y=df[f"Fz_{c}"], name=c, legendgroup=c, line=dict(color=col, width=1.2)), 1, 1)
        if f"util_{c}" in df:
            fig.add_trace(go.Scatter(x=df["s"], y=df[f"util_{c}"], name=c, legendgroup=c, showlegend=False,
                                     line=dict(color=col, width=1.2)), 2, 1)
        if corner:
            fig.add_trace(go.Scatter(x=df["s"], y=_deg(df[f"slip_angle_{c}"]), name=c, legendgroup=c, showlegend=False,
                                     line=dict(color=col, width=1.2)), 3, 1)
            fig.add_trace(go.Scatter(x=df["s"], y=10 * df[f"slip_ratio_{c}"], name=f"{c} slip ratio x10", legendgroup=c,
                                     showlegend=False, line=dict(color=col, width=1, dash="dot")), 3, 1)
    fig.update_layout(**{**LAYOUT, "height": 240 * rows}, title="tires")
    fig.update_xaxes(title_text="distance [m]", row=rows, col=1)
    return _mark(fig, s_mark, rows=range(1, rows + 1))


def attitude(r, s_mark=None):
    _need()
    df = r.df
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=("roll and pitch [deg]", "heave [mm] (+ down)", "body slip [deg] and yaw rate [deg/s]"))
    fig.add_trace(go.Scatter(x=df["s"], y=_deg(df["phi"]), name="roll (+ right down)", line=dict(color=C_OCP)), 1, 1)
    fig.add_trace(go.Scatter(x=df["s"], y=_deg(df["theta"]), name="pitch (+ nose down)", line=dict(color=C_QSS)), 1, 1)
    fig.add_trace(go.Scatter(x=df["s"], y=1e3 * df["z"], name="heave", line=dict(color="#222")), 2, 1)
    fig.add_trace(go.Scatter(x=df["s"], y=_deg(np.arctan2(df["v"], df["u"])), name="body slip", line=dict(color=C_RP)), 3, 1)
    fig.add_trace(go.Scatter(x=df["s"], y=_deg(df["r"]), name="yaw rate", line=dict(color="#6250d6", width=1)), 3, 1)
    fig.update_layout(**{**LAYOUT, "height": 640}, title="chassis")
    fig.update_xaxes(title_text="distance [m]", row=3, col=1)
    return _mark(fig, s_mark, rows=(1, 2, 3))


def robustness(r, s_mark=None):
    _need()
    df = r.df
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=("speed: replay minus optimum [km/h]", "lateral offset [m]"))
    fig.add_trace(go.Scatter(x=df["s"], y=df["n"], name="optimal line", line=dict(color=C_OCP)), 2, 1)
    if r.replay is not None and len(r.replay.df):
        rp = r.replay.df
        v_opt = np.interp(rp["s"], df["s"], df["speed"])
        fig.add_trace(go.Scatter(x=rp["s"], y=3.6 * (np.hypot(rp["u"], rp["v"]) - v_opt), name="replay - optimum",
                                 line=dict(color=C_RP)), 1, 1)
        fig.add_trace(go.Scatter(x=rp["s"], y=rp["n"], name="replay line", line=dict(color=C_RP, dash="dot")), 2, 1)
    fig.update_layout(**{**LAYOUT, "height": 480}, title="robustness: can a driver model follow the optimum?")
    fig.update_xaxes(title_text="distance [m]", row=2, col=1)
    return _mark(fig, s_mark, rows=(1, 2))


def powertrain(r, s_mark=None):
    _need()
    df = r.df
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=("rear-axle torque [N m]", "power from fuel / accumulator [kW]"))
    if "T_drive" in df:
        fig.add_trace(go.Scatter(x=df["s"], y=df["T_drive"], name="drive", line=dict(color=C_RP)), 1, 1)
        fig.add_trace(go.Scatter(x=df["s"], y=df["T_drive_max"], name="limit", line=dict(color="#222", dash="dot")), 1, 1)
        fig.add_trace(go.Scatter(x=df["s"], y=df["T_drive_min"], name="engine braking / regen limit",
                                 line=dict(color="#888", dash="dot")), 1, 1)
        if "P_source" in df:
            fig.add_trace(go.Scatter(x=df["s"], y=df["P_source"] / 1e3, name="source power", line=dict(color=C_OCP)), 2, 1)
    else:
        fig.add_trace(go.Scatter(x=df["s"], y=df["F_drive"], name="drive force [N]", line=dict(color=C_RP)), 1, 1)
    fig.update_layout(**{**LAYOUT, "height": 480}, title="powertrain")
    fig.update_xaxes(title_text="distance [m]", row=2, col=1)
    return _mark(fig, s_mark, rows=(1, 2))


def state_at(r, s_mark) -> pd.DataFrame:
    """The car at one distance: one row per corner plus the whole-car numbers (for the panel's card)."""
    df = r.df
    i = int(np.argmin(np.abs(df["s"].to_numpy() - s_mark)))
    row = df.iloc[i]
    car = {"distance [m]": row["s"], "time [s]": row["t"], "speed [km/h]": 3.6 * row["speed"],
           "offset from center [m]": row["n"], "steer [deg]": np.degrees(row["delta"]),
           "roll [deg]": np.degrees(row["phi"]), "pitch [deg]": np.degrees(row["theta"]),
           "body slip [deg]": np.degrees(np.arctan2(row["v"], row["u"])), "yaw rate [deg/s]": np.degrees(row["r"])}
    if "T_drive" in df:
        car.update({"drive torque [N m]": row["T_drive"], "brake torque [N m]": row["T_brake"]})
    else:
        car.update({"drive force [N]": row["F_drive"], "brake force [N]": row["F_brake"]})
    corners = pd.DataFrame({c: {"load [N]": row.get(f"Fz_{c}", np.nan), "Fx [N]": row.get(f"Fx_{c}", np.nan),
                                "Fy [N]": row.get(f"Fy_{c}", np.nan), "tire use": row.get(f"util_{c}", np.nan),
                                "slip angle [deg]": np.degrees(row[f"slip_angle_{c}"]) if f"slip_angle_{c}" in row
                                else (np.degrees(row[f"alpha_{c}"]) if f"alpha_{c}" in row else np.nan),
                                "slip ratio": row.get(f"slip_ratio_{c}", np.nan),
                                "travel [mm]": 1e3 * row[f"travel_{c}"] if f"travel_{c}" in row else np.nan}
                            for c in CORNERS})
    return pd.Series(car).to_frame("value"), corners


def sweep_plot(df: pd.DataFrame, label="value"):
    _need()
    x = [str(v) for v in df.index]
    col = {"A": "#008300", "B": "#eda100", "C": "#eb6834", "F": "#e34948"}
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=df["lap time [s]"], mode="lines+markers", name="optimal lap",
                             marker=dict(size=11, color=[col.get(g, "#888") for g in df["grade"]]),
                             customdata=np.c_[df["grade"]], hovertemplate="%{x}: %{y:.3f} s, grade %{customdata[0]}<extra></extra>"))
    if "quasi-steady [s]" in df:
        fig.add_trace(go.Scatter(x=x, y=df["quasi-steady [s]"], mode="lines+markers", name="quasi-steady",
                                 line=dict(color=C_QSS, dash="dot")))
    fig.update_layout(**{**LAYOUT, "hovermode": "closest"}, title="sweep (marker color = grade: green A, amber B, orange C, red F)",
                      xaxis_title=label, yaxis_title="lap time [s]")
    return fig


def speed_matplotlib(r, ax=None):
    """Fallback figure without plotly."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 3.6))
    if r.qss is not None:
        ax.plot(r.qss.s, 3.6 * np.asarray(r.qss.v), color=C_QSS, lw=1.2, label="quasi-steady")
    ax.plot(r.df["s"], 3.6 * r.df["speed"], color=C_OCP, lw=1.6, label=f"optimal {r.time:.3f} s")
    ax.set_xlabel("distance [m]"); ax.set_ylabel("speed [km/h]"); ax.legend(frameon=False)
    return ax.figure
