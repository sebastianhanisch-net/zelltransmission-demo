"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.

Neue Diagramme mit Plotly, kleine Figuren: Werte runden, lange Verläufe ausdünnen (DEMO-PLAYBOOK §1c)."""

import numpy as np
import plotly.graph_objects as go

import ztm_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _duenn(x, y, hoechstens=700):
    """Dünnt eine Zellreihe für die Anzeige aus (jede k-te Zelle), die Rechnung bleibt unberührt."""
    k = max(1, int(np.ceil(len(x) / hoechstens)))
    return np.round(np.asarray(x)[::k], 4), np.round(np.asarray(y)[::k], 4)


def build_profil(a):
    """Dichte über dem Ort zur Zeit T: CTM (Zellmittel) gegen die exakte Lösung (Riemann-Lösung)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.round(a.x_fein, 4), y=np.round(a.rho_fein, 4), mode="lines", line=dict(color=C.COLOR_EXAKT, width=2), name="exakte Lösung",
                             hovertemplate="x = %{x:.2f} km: %{y:.1f} Fz/km<extra>exakt</extra>"))
    x, y = _duenn(a.x, a.rho_ctm)
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=C.COLOR_CTM, width=2, shape="hv"), name=f"CTM, N = {a.n}",
                             hovertemplate="x = %{x:.2f} km: %{y:.1f} Fz/km<extra>CTM</extra>"))
    fig.add_hline(y=a.fd.rho_c, line=dict(color="rgba(120,120,120,0.5)", dash="dot"), annotation_text="ρ_c", annotation_position="top right")
    fig.update_xaxes(title_text="Ort x (km)", range=[0, C.STRECKE_KM])
    fig.update_yaxes(title_text="Dichte ρ (Fz/km)", range=[-5, a.fd.rho_j + 5])
    return _base(fig)


def build_ordnung(zellen, fehler, ordnung=None, titel_zusatz=""):
    """Fehler (L1, Fahrzeuge) über der Zellzahl, doppeltlogarithmisch, mit Hilfslinien für Ordnung 1/2 und 1 durch den ersten Punkt."""
    fig = go.Figure()
    n = np.array(zellen, float)
    e = np.array(fehler, float)
    fig.add_trace(go.Scatter(x=n, y=e, mode="lines+markers", line=dict(color=C.COLOR_CTM, width=3), name="gemessen" + titel_zusatz,
                             hovertemplate="N = %{x:.0f}: L1 = %{y:.3g} Fz<extra></extra>"))
    if np.all(e > 0):
        for p, farbe, name in ((0.5, "rgba(120,120,120,0.6)", "Ordnung 1/2"), (1.0, "rgba(120,120,120,0.35)", "Ordnung 1")):
            fig.add_trace(go.Scatter(x=n, y=e[0] * (n / n[0]) ** -p, mode="lines", line=dict(color=farbe, dash="dot"), name=name, hoverinfo="skip"))
    fig.update_xaxes(title_text="Zellen N", type="log")
    fig.update_yaxes(title_text="Fehler L1 (Fz)", type="log")
    return _base(fig)


def build_zeitschritt(a):
    """Dichteprofil bei zu großem Zeitschritt gegen die exakte Lösung; die Achse zeigt auch Werte außerhalb von [0, ρ_j] (die Ränder sind eingezeichnet)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.round(a.x, 4), y=np.round(a.rho_exakt, 4), mode="lines", line=dict(color=C.COLOR_EXAKT, width=2), name="exakt (Zellmittel)",
                             hovertemplate="x = %{x:.2f} km: %{y:.1f} Fz/km<extra>exakt</extra>"))
    fig.add_trace(go.Scatter(x=np.round(a.x, 4), y=np.round(a.rho, 4), mode="lines", line=dict(color=C.COLOR_CTM, width=2, shape="hv"), name="CTM",
                             hovertemplate="x = %{x:.2f} km: %{y:.4g} Fz/km<extra>CTM</extra>"))
    for grenze in (0.0, a.fd.rho_j):
        fig.add_hline(y=grenze, line=dict(color="rgba(192,57,43,0.5)", dash="dash"))
    lo, hi = min(float(a.rho.min()), 0.0), max(float(a.rho.max()), a.fd.rho_j)
    spanne = max(hi - lo, 1.0)
    fig.update_xaxes(title_text="Ort x (km)", range=[0, C.CFL_STRECKE_KM])
    fig.update_yaxes(title_text="Dichte ρ (Fz/km), gestrichelt: 0 und ρ_j", range=[lo - 0.05 * spanne, hi + 0.05 * spanne])
    return _base(fig)


def build_raumzeit(e):
    """Raum-Zeit-Bild der Dichte am Engpass (Farbe = Dichte), mit der Front des CTM (weiß) und der Rankine-Hugoniot-Geraden (gestrichelt)."""
    fig = go.Figure(go.Heatmap(z=np.round(e["feld"], 2), x=np.round(e["orte"], 3), y=np.round(e["zeiten"], 4), colorscale="Viridis_r", zmin=0, zmax=C.RHO_J,
                               colorbar=dict(title="ρ (Fz/km)", thickness=12), hovertemplate="x = %{x:.2f} km, t = %{y:.3f} h: %{z:.1f} Fz/km<extra></extra>"))
    front = np.asarray(e["front"], float)
    if front.size and not np.all(np.isnan(front)):
        fig.add_trace(go.Scatter(x=np.round(front, 3), y=np.round(e["zeiten"], 4), mode="lines", line=dict(color="white", width=2), name="Front (CTM)", hoverinfo="skip"))
        if not np.isnan(e["s_rh"]):
            t = np.asarray(e["zeiten"], float)
            fig.add_trace(go.Scatter(x=np.round(C.ENGPASS_ORT_KM + e["s_rh"] * t, 3), y=np.round(t, 4), mode="lines", line=dict(color="black", dash="dash", width=1),
                                     name="Rankine-Hugoniot", hoverinfo="skip"))
    fig.add_vline(x=C.ENGPASS_ORT_KM, line=dict(color="rgba(192,57,43,0.8)", dash="dot"), annotation_text="Engpass", annotation_position="top")
    fig.update_xaxes(title_text="Ort x (km)", range=[0, C.ENGPASS_STRECKE_KM])
    fig.update_yaxes(title_text="Zeit t (h)", range=[0, float(np.max(e["zeiten"]))])
    return _base(fig, 380)


def build_klassen(zeilen):
    """Anteil der Zufallspaare mit Dichten außerhalb [0, ρ_j] je Klasse und Schrittzahl (eingefrorene Reihe); `zeilen`: {Klasse: [Anteil je Schrittzahl]}."""
    fig = go.Figure()
    schritte = [str(s) for s in C.SCHRITTE_WAHL]
    for name, anteile in zeilen.items():
        fig.add_trace(go.Scatter(x=schritte, y=anteile, mode="lines+markers", name=name, hovertemplate="%{x} Schritte: %{y:.0%}<extra>" + name + "</extra>"))
    fig.update_xaxes(title_text="Zahl der Zeitschritte", type="category")
    fig.update_yaxes(title_text="Anteil der Paare außerhalb [0, ρ_j]", range=[-0.03, 1.03], tickformat=".0%")
    return _base(fig)
