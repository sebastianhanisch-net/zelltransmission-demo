"""Abbildungen: jede Achse gesperrt, die erwarteten Kurven sind da, die Zahlen in den Kurven stimmen mit der Analyse überein (kein leeres Diagramm)."""

import numpy as np
import pytest

import ztm_constants as C
import ztm_evaluation as E
import ztm_visualization as V


def _gesperrt(fig):
    achsen = [fig.layout[k] for k in fig.layout if k.startswith(("xaxis", "yaxis"))]
    assert achsen and all(a.fixedrange is True for a in achsen)


def test_profil_hat_exakte_loesung_und_ctm_in_den_daten_der_analyse():
    a = E.analyse_welle(E.Settings(n=600))                                  # unter 700 Zellen wird nichts ausgedünnt
    fig = V.build_profil(a)
    _gesperrt(fig)
    assert [t.name for t in fig.data] == ["exakte Lösung", f"CTM, N = {a.n}"]
    ctm = fig.data[1]
    assert len(ctm.y) == a.n and np.allclose(ctm.y, np.round(a.rho_ctm, 4))
    assert fig.layout.xaxis.range == (0, C.STRECKE_KM) and fig.layout.yaxis.range[1] == a.fd.rho_j + 5


def test_profil_duennt_nur_die_anzeige_aus_bei_n_2000():
    a = E.analyse_welle(E.Settings(n=2000))
    fig = V.build_profil(a)
    assert len(fig.data[1].x) == 667 and len(a.rho_ctm) == 2000               # jede 3. Zelle: ceil(2000 / 700) = 3


def test_ordnung_zeichnet_hilfslinien_nur_bei_positiven_fehlern():
    fig = V.build_ordnung([200, 400, 800], [1.0, 0.5, 0.25])
    _gesperrt(fig)
    assert [t.name for t in fig.data] == ["gemessen", "Ordnung 1/2", "Ordnung 1"]
    assert fig.data[2].y[1] == pytest.approx(0.5) and fig.data[1].y[2] == pytest.approx(0.5)       # Hilfslinien durch den ersten Punkt
    ohne = V.build_ordnung([200, 400, 800], [0.0, 0.0, 0.0])
    assert [t.name for t in ohne.data] == ["gemessen"]


def test_zeitschritt_zeigt_auch_werte_ausserhalb_des_zulaessigen_bereichs():
    a = E.analyse_zeitschritt(100.0, 20.0, 5.0, 20.0, 1.5, 160)
    fig = V.build_zeitschritt(a)
    _gesperrt(fig)
    lo, hi = fig.layout.yaxis.range
    assert lo <= a.rho.min() and hi >= a.rho.max() and lo < 0
    a2 = E.analyse_zeitschritt(100.0, 20.0, 105.0, 7.5, 0.9, 80)
    lo, hi = V.build_zeitschritt(a2).layout.yaxis.range
    assert lo < 0 and hi > a2.fd.rho_j                           # die Grenzen 0 und rho_j liegen im Bild


def test_raumzeit_mit_und_ohne_rueckstau():
    e = E.analyse_engpass(2100.0, 2000.0)
    fig = V.build_raumzeit(e)
    _gesperrt(fig)
    assert [t.type for t in fig.data] == ["heatmap", "scatter", "scatter"] and fig.data[1].name == "Front (CTM)" and fig.data[2].name == "Rankine-Hugoniot"
    ohne = V.build_raumzeit(E.analyse_engpass(1500.0, 2000.0))
    assert [t.type for t in ohne.data] == ["heatmap"]


def test_klassen_hat_eine_kurve_je_klasse_und_schrittzahl_auf_der_x_achse():
    fig = V.build_klassen({"a": [0.0, 0.1, 0.2, 0.3], "b": [1.0, 1.0, 1.0, 1.0]})
    _gesperrt(fig)
    assert [t.name for t in fig.data] == ["a", "b"] and list(fig.data[0].x) == [str(s) for s in C.SCHRITTE_WAHL]
