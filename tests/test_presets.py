"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Permalink; und jedes Preset zeigt, was seine Hilfe sagt."""

import numpy as np
import pytest

import ztm_constants as C
import ztm_evaluation as E
import ztm_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds_and_on_the_grid():
    for name, preset in C.PRESETS.items():
        assert preset["diagramm"] in C.DIAGRAMME, name
        for key in ("rho_l", "rho_r"):
            assert C.RHO_MIN <= preset[key] <= C.RHO_MAX and preset[key] % C.RHO_STEP == 0, (name, key)
        assert C.N_MIN <= preset["n"] <= C.N_MAX and preset["n"] % C.N_STEP == 0, name
        assert C.C_MIN - 1e-9 <= preset["c"] <= C.C_MAX + 1e-9 and abs(round(preset["c"] / C.C_STEP) * C.C_STEP - preset["c"]) < 1e-9, name


def test_default_preset_is_the_first_and_equals_the_default_settings():
    assert C.DEFAULT_PRESET == next(iter(C.PRESETS))
    assert E.Settings(**C.PRESETS[C.DEFAULT_PRESET]) == E.Settings()


def test_setting_specs_cover_every_preset_key_and_have_a_default_inside_the_bounds():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    for key, spec in P.SETTING_SPECS.items():
        if spec.choices is not None:
            assert spec.default in spec.choices, key
        else:
            assert spec.lo <= spec.default <= spec.hi, key


def test_url_parameters_are_unique():
    params = [s.url_param for s in P.SETTING_SPECS.values()]
    assert len(params) == len(set(params))


def test_jedes_preset_zeigt_die_in_der_hilfe_genannte_wellenart():
    """Die Hilfe nennt je Preset die Wellenart; die Analyse muss sie bestätigen."""
    erwartet = {
        "Rückstau-Aufbau": "stoss",
        "Auflösung des Rückstaus": "aufloesung",
        "Anfahren an der Ampel": "faecher",
        "Fächer im freien Verkehr": "faecher",
        "Lineare Welle (freier Verkehr)": "kontakt",
        "Gleichmäßiger Verkehr (kein Sprung)": "keine",
    }
    assert set(erwartet) == set(C.PRESETS)
    for name, art in erwartet.items():
        assert E.analyse_welle(E.Settings(**C.PRESETS[name])).art == art, name


def test_presets_unterscheiden_sich_im_ergebnis():
    """Kein Preset ist ein Zwilling eines anderen: die Dichteprofile nach der Endzeit sind paarweise verschieden (auch der Fall ohne Welle)."""
    profile = {name: E.analyse_welle(E.Settings(**p)).rho_ctm for name, p in C.PRESETS.items()}
    namen = list(profile)
    for i, a in enumerate(namen):
        for b in namen[i + 1:]:
            assert not np.allclose(profile[a], profile[b]), (a, b)


def test_nur_das_preset_ohne_welle_hat_fehler_null():
    for name, p in C.PRESETS.items():
        l1 = E.analyse_welle(E.Settings(**p)).l1
        assert (l1 < 1e-9) == (p["rho_l"] == p["rho_r"]), name


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_permalink_wert_wird_auf_die_reglergrenzen_begrenzt(state_key, monkeypatch):
    """Ein Wert außerhalb der Grenzen in der Adresszeile wird auf die Grenze gesetzt, ein ungültiger Text ignoriert, eine ungültige Auswahl ignoriert."""
    spec = P.SETTING_SPECS[state_key]
    state, qp = {}, {}
    monkeypatch.setattr(P.st, "session_state", state)
    monkeypatch.setattr(P.st, "query_params", qp)
    if spec.choices is not None:
        qp[spec.url_param] = "gibt es nicht"
        P.load_permalink_settings()
        assert state_key not in state
        return
    qp[spec.url_param] = "999999999"
    P.load_permalink_settings()
    assert state[state_key] == spec.hi
    state.clear()
    qp[spec.url_param] = "-999999999"
    P.load_permalink_settings()
    assert state[state_key] == spec.lo
    state.clear()
    qp[spec.url_param] = "abc"
    P.load_permalink_settings()
    assert state_key not in state


def test_preset_anwenden_setzt_jeden_regler(monkeypatch):
    state = {"rho_l_slider": 1.0, "n_slider": 2000}
    monkeypatch.setattr(P.st, "session_state", state)
    P.apply_preset("Anfahren an der Ampel")
    assert (state["diagramm_radio"], state["rho_l_slider"], state["rho_r_slider"], state["n_slider"], state["c_slider"]) == ("Greenshields", 150.0, 0.0, 800, 0.9)
    assert P.aktives_preset() == "Anfahren an der Ampel"
