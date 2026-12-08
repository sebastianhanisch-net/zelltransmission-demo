"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle der Art und jede genannte Zahl steht hier.

Ein Verdikt ist eine reine Funktion `(Art, Text)`; sie bekommt Zeilen und Analysen, nicht Zufalls-Seeds. So prüfen die Tests die Grenzen
(inklusive Bänder, C = C*, q_in = Q_B) und jede Zahl im Text direkt."""

import numpy as np
import pytest

import ztm_constants as C
import ztm_ctm as K
import ztm_evaluation as E
import ztm_riemann as R


def _welle(art, rho_l, rho_r, front_ctm, front_exakt, s_rh, fd=None, l1=0.5, bilanz=1e-16):
    fd = fd or K.dreieck()
    z = np.zeros(1)
    return E.WellenAnalyse(fd, art, 800, 0.03, 0.00027, 296, 0.9, z, z, z, z, z, l1, bilanz, front_ctm, front_exakt, s_rh, rho_l, rho_r)


# ------------------------------------------------------------------ Experiment 1
def test_wellenart_an_den_grenzen_des_dreiecks():
    fd = K.dreieck()      # rho_c = 25
    erwartet = {
        (40.0, 40.0): "keine", (15.0, 105.0): "stoss", (20.0, 25.0): "kontakt", (25.0, 105.0): "kontakt", (24.0, 26.0): "stoss",
        (25.0, 15.0): "kontakt", (105.0, 25.0): "kontakt", (105.0, 15.0): "aufloesung", (26.0, 24.0): "aufloesung", (60.0, 120.0): "kontakt",
    }
    for (rl, rr), art in erwartet.items():
        assert E.wellenart(fd, rl, rr) == art, (rl, rr)
    gs = K.greenshields()
    assert E.wellenart(gs, 60.0, 130.0) == "stoss" and E.wellenart(gs, 120.0, 30.0) == "faecher" and E.wellenart(gs, 5.0, 5.0) == "keine"


def test_ordnungs_klasse_fasst_kontakt_und_aufloesung_zusammen():
    assert [E.ordnungs_klasse(a) for a in ("stoss", "faecher", "kontakt", "aufloesung")] == ["stoss", "faecher", "linear", "linear"]


def test_front_niveau_und_exakte_front_per_hand():
    fd = K.dreieck()
    assert E.front_niveau(fd, 15.0, 105.0) == 60.0                    # Mitte
    assert E.front_niveau(fd, 105.0, 15.0) == pytest.approx(20.0)     # Auflösung: halb zwischen rho_r = 15 und rho_c = 25
    # Stoß 15 -> 105: s = (900 - 1500) / 90 = -20/3 km/h, nach 0,08 h um 8/15 km zurück
    assert E.front_exakt(fd, 15.0, 105.0, 12.321, 0.08) == pytest.approx(12.321 - 20.0 / 3.0 * 0.08)
    # Auflösung 105 -> 15: die Front des freien Verkehrs läuft mit v_f = 100 km/h
    assert E.front_exakt(fd, 105.0, 15.0, 12.321, 0.08) == pytest.approx(12.321 + 8.0)
    assert E.front_exakt(K.greenshields(), 120.0, 30.0, 12.321, 0.08) is None
    assert E.front_exakt(fd, 40.0, 40.0, 12.321, 0.08) is None


def test_verdict_welle_stoss_nennt_front_abweichung_und_geschwindigkeit():
    kind, text = E.verdict_welle(_welle("stoss", 15.0, 105.0, 11.9, 11.5, -20.0 / 3.0))
    assert kind == "info"
    for teil in ("N = 800", "Δx = 30 m", "Δt = 0,97 s", "C = 0,900", "x = 11,90 km (exakt 11,50 km)", "0,400 km daneben", "L1 = 0,50 Fz",
                 "-6,67 km/h (der Rückstau wächst gegen die Fahrtrichtung)"):
        assert teil in text, teil


def test_verdict_welle_kontakt_und_aufloesung():
    _, text = E.verdict_welle(_welle("kontakt", 20.0, 5.0, 20.0, 20.1, 100.0))
    assert "lineare Welle mit 100,00 km/h" in text and "0,100 km daneben" in text
    _, text = E.verdict_welle(_welle("aufloesung", 105.0, 15.0, 20.3, 20.321, 100.0))
    assert "Front des freien Verkehrs mit 100,00 km/h, dahinter das Plateau bei 25,0 Fz/km" in text


def test_verdict_welle_faecher_und_keine_welle():
    _, text = E.verdict_welle(_welle("faecher", 120.0, 30.0, float("nan"), None, None, fd=K.greenshields(), l1=1.234))
    assert "stetiger Fächer" in text and "120,0 und 30,0 Fz/km" in text and "L1 = 1,23 Fz" in text
    _, text = E.verdict_welle(_welle("keine", 40.0, 40.0, float("nan"), None, None, l1=0.0))
    assert "beide Seiten haben 40,0 Fz/km, es gibt keine Welle" in text


# ------------------------------------------------------------------ Experiment 2
def _messung(art, ordnung, **mehr):
    r = {"art": art, "diagramm": "Dreieck", "von": 15.0, "nach": 105.0, "c": 0.9, "zellen": [200, 400, 800], "ordnung": ordnung, "paarweise": [1.0, 1.0], "fehler": [1.0, 0.5, 0.25]}
    r.update(mehr)
    return r


@pytest.mark.parametrize("art,ordnung,erwartet", [
    ("stoss", 0.90, "success"), ("stoss", 1.10, "success"), ("stoss", 0.8999, "warning"), ("stoss", 1.1001, "warning"),
    ("faecher", 0.70, "success"), ("faecher", 0.95, "success"), ("faecher", 0.6999, "warning"), ("faecher", 0.9501, "warning"),
    ("kontakt", 0.40, "success"), ("kontakt", 0.60, "success"), ("aufloesung", 0.39, "warning"), ("aufloesung", 0.61, "warning"),
])
def test_verdict_ordnung_baender_sind_inklusive(art, ordnung, erwartet):
    assert E.verdict_ordnung(_messung(art, ordnung))[0] == erwartet


def test_verdict_ordnung_nennt_ordnung_faktor_und_band():
    kind, text = E.verdict_ordnung(_messung("stoss", 1.0))
    assert kind == "success" and "Ordnung 1,00" in text and "das 0,50-fache" in text and "N = 200 bis 800" in text
    kind, text = E.verdict_ordnung(_messung("kontakt", 0.5, von=20.0, nach=5.0))
    assert "Ordnung 0,50" in text and f"das {E.dez(2.0 ** -0.5)}-fache" in text
    kind, text = E.verdict_ordnung(_messung("stoss", 0.8))
    assert kind == "warning" and "Bandes 0,90 bis 1,10" in text


def test_verdict_ordnung_faecher_laesst_den_grenzwert_offen():
    kind, text = E.verdict_ordnung(_messung("faecher", 0.82, diagramm="Greenshields"))
    assert kind == "success" and "bleibt offen" in text


def test_verdict_ordnung_ohne_welle_und_praktisch_exakt():
    kind, text = E.verdict_ordnung(_messung("keine", None))
    assert kind == "info" and "keine Welle" in text and "eine Ordnung gibt es nicht" in text
    kind, text = E.verdict_ordnung(_messung("kontakt", None))
    assert kind == "info" and "unter 1e-9 Fz" in text


def test_fein_urteil_schwellen():
    assert E.fein_urteil([0.5, 0.92, 0.92])[0] == "strebt gegen 1"      # genau 0,92 gilt
    assert E.fein_urteil([0.9, 0.9199, 0.9199])[0] == "offen"
    assert E.fein_urteil([0.8, 0.88, 0.88])[0] == "offen"               # genau 0,88 gilt noch als offen
    assert E.fein_urteil([0.9, 0.8799, 0.8799])[0] == "bleibt deutlich unter 1"
    urteil, mittel = E.fein_urteil([1.0, 0.8, 0.9])                    # nur die letzten zwei zählen
    assert mittel == pytest.approx(0.85) and urteil == "bleibt deutlich unter 1"


# ------------------------------------------------------------------ Experiment 3
def _zeitschritt(c, c_stern, ausserhalb=0, kleinstes=0.0, groesstes=100.0, front=12.0, front_exakt=12.0, erster=None, schritte=80, bilanz=1e-16, l1=1.0):
    z = np.zeros(1)
    return E.ZeitschrittAnalyse(K.dreieck(), c, c_stern, schritte, kleinstes, groesstes, ausserhalb, erster, bilanz, front, front_exakt, l1, z, z, z, 0.06)


def test_verdict_zeitschritt_zulaessig_bei_c_gleich_c_stern():
    kind, text = E.verdict_zeitschritt(_zeitschritt(1.0, 1.0, kleinstes=0.0, groesstes=105.0))
    assert kind == "success" and "C = 1,00 ≤ C* = 1,00" in text and "0,0 bis 105,0 Fz/km" in text and "L1 = 1,00 Fz" in text


def test_verdict_zeitschritt_still_falsch_nennt_richtung_der_frontabweichung():
    kind, text = E.verdict_zeitschritt(_zeitschritt(1.25, 1.0, front=11.0, front_exakt=12.0))
    assert kind == "warning" and "still falsch" in text and "Front um 1,00 km zu weit hinten (gegen die Fahrtrichtung)" in text and "Keine Meldung" in text
    _, text = E.verdict_zeitschritt(_zeitschritt(1.25, 1.0, front=13.0, front_exakt=12.0))
    assert "zu weit vorn (in Fahrtrichtung)" in text
    _, text = E.verdict_zeitschritt(_zeitschritt(1.25, 1.0, front=float("nan"), front_exakt=12.0))
    assert "die Front ist nicht bestimmbar" in text


def test_verdict_zeitschritt_ungueltig_wird_ein_fehler():
    kind, text = E.verdict_zeitschritt(_zeitschritt(1.5, 1.0, ausserhalb=17, kleinstes=-3.5, groesstes=160.0, erster=44, schritte=160, bilanz=0.02))
    assert kind == "error"
    for teil in ("nach 44 Schritten", "-3,5 bis 160", "17 von 400 Zellen", "Bilanzfehler 0,02", "(160 hier)", "C = 1,50"):
        assert teil in text, teil


def test_analyse_zeitschritt_bleibt_bei_c_unter_und_gleich_der_schwelle_zulaessig():
    """Dreieck mit w > v_f (v_f 60, w 100): C* = 0,6; C = 0,5 bleibt zulässig. Zweiter Fall: Standarddreieck bei genau C = C* = 1."""
    a = E.analyse_zeitschritt(60.0, 100.0, 20.0, 5.0, 0.5, 80)
    assert a.c_stern == pytest.approx(0.6) and a.ausserhalb == 0 and E.verdict_zeitschritt(a)[0] == "success"
    assert E.analyse_zeitschritt(100.0, 20.0, 105.0, 7.5, 1.0, 80).ausserhalb == 0     # genau C = C* = 1: zulässig, Auflösung


# ------------------------------------------------------------------ Experiment 4
def _engpass(steigung=-10.0, s_rh=-10.5, abfluss=2000.0, rueckstau=5.0):
    return {"steigung": steigung, "s_rh": s_rh, "abfluss": abfluss, "rueckstau_km": rueckstau}


def test_verdict_engpass_ohne_rueckstau_bei_q_in_gleich_q_b():
    kind, text = E.verdict_engpass(_engpass(abfluss=2000.0), 2000.0, 2000.0)
    assert kind == "info" and "2000 Fz/h ≤ Kapazität des Engpasses 2000 Fz/h" in text and "kein Rückstau" in text


def test_verdict_engpass_nennt_front_stau_und_abfluss():
    kind, text = E.verdict_engpass(_engpass(), 2400.0, 2000.0)
    assert kind == "warning"
    for teil in ("-10,00 km/h gegen die Fahrtrichtung", "(Rankine-Hugoniot -10,50 km/h)", "nach 0,50 h ist der Stau 5,00 km lang", "|s| · t = 5,25 km", "2000 Fz/h", "und nicht der Zufluss 2400 Fz/h"):
        assert teil in text, teil


def test_verdict_engpass_ohne_verfolgbare_front():
    kind, text = E.verdict_engpass(_engpass(steigung=float("nan")), 2400.0, 2000.0)
    assert kind == "warning" and "nicht verfolgen" in text


def test_zufalls_engpass_ist_reproduzierbar_und_hat_rueckstau():
    a, b = E.zufalls_engpass(17), E.zufalls_engpass(17)
    assert a == b and a[0] > a[1] and E.zufalls_engpass(18) != a


# ------------------------------------------------------------------ Experiment 5
def test_verdict_regel184_nennt_zaehlungen():
    kind, text = E.verdict_regel184(6, 62, 64)
    assert kind == "success" and "allen 64 Zuständen des Rings mit n = 6" in text and "in 62 von 64 Zuständen" in text and "Q = N/2" in text


def test_ring_presets_haben_n_zellen_und_nur_nullen_und_einsen():
    for name, bauen in E.RING_PRESETS.items():
        for n in (C.RING_MIN, 6, C.RING_MAX):
            z = bauen(n)
            assert len(z) == n and set(z) <= {0, 1}, (name, n)
    assert E.RING_PRESETS["Ein Fahrzeug"](4) == (1, 0, 0, 0) and E.RING_PRESETS["Zwei Fahrzeuge hintereinander"](4) == (1, 1, 0, 0)
    assert E.RING_PRESETS["Jede zweite Zelle besetzt"](5) == (1, 0, 1, 0, 1)


# ------------------------------------------------------------------ eingefrorene Reihen
def test_verdict_cfl1_trennt_ganzzahlig_und_nicht():
    cfl1 = {"zeilen": [
        {"zellen": 300, "schritte": 100, "c_wirklich": 1.0, "l1": 1e-14, "ganzzahlig": True},
        {"zellen": 400, "schritte": 133, "c_wirklich": 0.9992, "l1": 0.02, "ganzzahlig": False},
        {"zellen": 800, "schritte": 267, "c_wirklich": 0.9985, "l1": 0.05, "ganzzahlig": False},
    ]}
    kind, text = E.verdict_cfl1(cfl1)
    assert kind == "info" and "bei N = 300 (v_f T / Δx ganzzahlig) ist der Fehler höchstens 1e-14 Fz" in text
    assert "bei N = 400, 800 (nicht ganzzahlig, wirkliche CFL-Zahl 0,9985 bis 0,9992 statt 1) 0,02 bis 0,05 Fz" in text


def test_verdict_klassen_je_klasse_anteile_und_urteil():
    def eintrag(a20, a160, urteil):
        return {"anteil": a20, "urteil": urteil, "paare": 30}, {"anteil": a160, "urteil": urteil, "paare": 30}
    klassen = {}
    for k, (a20, a160, u) in {"F": (0.5, 1.0, "divergiert"), "G": (0.0, 0.05, "bleibt zulässig"), "A": (0.0, 0.0, "bleibt zulässig"), "B": (0.1, 0.4, "gemischt")}.items():
        klassen[f"{k}|1.25|20"], klassen[f"{k}|1.25|160"] = eintrag(a20, a160, u)
    kind, text = E.verdict_klassen({"klassen": klassen}, 1.25)
    assert kind == "info" and "C = 1,250, je 30 Zufallspaare" in text
    assert "frei–frei: 50 % bei 20 Schritten, 100 % bei 160 (divergiert)" in text
    assert "gestaut–gestaut: 0 % bei 20 Schritten, 5 % bei 160 (bleibt zulässig)" in text
    assert "Aufbau (links frei, rechts gestaut): 10 % bei 20 Schritten, 40 % bei 160 (gemischt)" in text
    assert "ab 90 % „divergiert“, bis 10 % „bleibt zulässig“" in text


def test_dez_und_sig_setzen_ein_dezimalkomma():
    assert E.dez(1234.5678, 2) == "1234,57" and E.dez(-3.14159, 2) == "-3,14" and E.dez(7.0, 0) == "7"
    assert E.sig(0.000123456, 3) == "0,000123" and E.sig(1e-14, 2) == "1e-14"
