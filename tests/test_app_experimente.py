"""Die fünf Experimente der App über Streamlits AppTest (kein Browser): Presets, Live-Messung, Zeitschritt, Engpass, Regel 184, eigener Zustand."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ztm_constants as C

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texte(at, art):
    return [e.value for e in getattr(at, art)]


def test_standard_ist_der_rueckstau_aufbau_mit_front_metriken():
    at = _app()
    metriken = {m.label: m.value for m in at.metric}
    assert metriken["Geschwindigkeit der Front (km/h)"] == "-6,67" and metriken["Zellen außerhalb [0, ρ_j]"] == "0 von 400"
    assert any("Rankine-Hugoniot-Geschwindigkeit -6,67 km/h" in t for t in _texte(at, "info"))


@pytest.mark.parametrize("name,teil", [
    ("Auflösung des Rückstaus", "Front des freien Verkehrs mit 100,00 km/h"),
    ("Anfahren an der Ampel", "stetiger Fächer"),
    ("Lineare Welle (freier Verkehr)", "lineare Welle mit 100,00 km/h"),
    ("Gleichmäßiger Verkehr (kein Sprung)", "es gibt keine Welle"),
])
def test_preset_aendert_das_verdikt_von_experiment_1(name, teil):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    assert any(teil in t for t in _texte(at, "info")), name


def test_live_messung_zeigt_zweite_reihe_mit_n_100_bis_6400():
    at = _app()
    vorher = len(_texte(at, "success"))
    at.button(key="e2_live_knopf").click().run()
    assert not at.exception
    texte = _texte(at, "success")
    assert len(texte) == vorher + 1 and any("N = 100 bis 6 400" in t for t in texte)


def test_zeitschritt_ueber_der_schwelle_wird_ungueltig_gemeldet():
    at = _app()
    at.selectbox(key="e3_welle").select("Freier Verkehr, aufsteigend (5 → 20)")
    at.slider(key="e3_c").set_value(1.5)
    at.select_slider(key="e3_schritte").set_value(160)
    at.run()
    assert not at.exception
    assert any("Rechnung ungültig" in t for t in _texte(at, "error"))


def test_zeitschritt_unter_der_schwelle_ist_zulaessig():
    at = _app()
    at.slider(key="e3_c").set_value(1.0)
    at.run()
    assert not at.exception and not _texte(at, "error")
    assert any("C = 1,00 ≤ C* = 1,00" in t for t in _texte(at, "success"))


def test_engpassfall_setzt_zufluss_und_kapazitaet_und_zufallsknopf_zieht_auf_50er_raster():
    at = _app()
    at.selectbox(key="e4_fall").select("Stark überlastet").run()
    assert (at.slider(key="e4_qin").value, at.slider(key="e4_qb").value) == (2400, 1200)
    at.button(key="e4_zufall").click().run()
    assert not at.exception
    q_in, q_b = at.slider(key="e4_qin").value, at.slider(key="e4_qb").value
    assert q_in % C.Q_STEP == 0 and q_b % C.Q_STEP == 0 and (q_in, q_b) != (2400, 1200)


def test_engpass_ohne_rueckstau_zeigt_info_und_keine_front():
    at = _app()
    at.selectbox(key="e4_fall").select("Zufluss unter der Kapazität").run()
    assert any("kein Rückstau" in t for t in _texte(at, "info"))
    assert {m.label: m.value for m in at.metric}["Front im CTM (km/h)"] == "–"


def test_eigener_ringzustand_gueltig_und_ungueltig():
    at = _app()
    at.text_input(key="e5_eigen").set_value("0102").run()
    assert not at.exception and any("braucht genau 6 Ziffern aus 0 und 1" in t for t in _texte(at, "warning"))
    at = _app()
    at.text_input(key="e5_eigen").set_value("100000").run()
    assert not at.exception and not any("braucht genau" in t for t in _texte(at, "warning"))
    tabelle = at.dataframe[-1].value
    assert list(tabelle["Zustand nach einem Schritt"]) == ["0 1 0 0 0 0", "0 1 0 0 0 0", "1/2 1/2 0 0 0 0", "1/2 1/2 0 0 0 0"]
    assert list(tabelle["gleich Regel 184?"]) == ["–", "ja", "nein", "nein"]


def test_ringlaenge_an_den_grenzen():
    for n in (C.RING_MIN, C.RING_MAX):
        at = _app()
        at.slider(key="e5_n").set_value(n).run()
        assert not at.exception
        assert any(f"Rings mit n = {n}" in t for t in _texte(at, "success"))
