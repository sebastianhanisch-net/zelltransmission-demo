"""Randfälle der Kernroutinen (DEMO-PLAYBOOK §12): eine Zelle, zwei Zellen, gleiche Zustände, leer und voll, w = v_f, Front am Rand, Engpass ohne Rückstau.

Die Erwartungen sind Handrechnungen (Fixture `mini` in conftest.py) oder Eigenschaften, die ohne den Kern gelten (nichts verändert sich, wo nichts zu ändern ist)."""

import numpy as np
import pytest

import ztm_constants as C
import ztm_ctm as K
import ztm_evaluation as E
import ztm_measure as M
import ztm_riemann as R


def test_handrechnung_vier_zellen(mini):
    """Dreieck, C = 0,5 (lam = C / v_f = 0,005 h/km), [15, 15, 105, 105]: Flüsse 1500, 1500, 900, 900, 900; nur die zweite Zelle ändert sich: 15 - 0,005 (900 - 1500) = 18."""
    fd, rho = mini
    neu, fluss = K.schritt(fd, rho, 0.5 / fd.vf)
    assert fluss.tolist() == pytest.approx([1500.0, 1500.0, 900.0, 900.0, 900.0])
    assert neu.tolist() == pytest.approx([15.0, 18.0, 105.0, 105.0])


def test_eine_zelle_bleibt_unveraendert_bei_offenem_und_periodischem_rand(dreieck, greenshields):
    """n = 1: Zufluss gleich Abfluss, also keine Änderung (Zweige für n < 2 greifen nicht und teilen nicht durch n - 1)."""
    for fd in (dreieck, greenshields):
        for rho in (0.0, 20.0, 99.0, fd.rho_j):
            for periodisch in (False, True):
                neu, _ = K.schritt(fd, [rho], 0.4 / fd.vf, periodisch=periodisch)
                assert neu.tolist() == pytest.approx([rho])


def test_genau_zwei_zellen_mit_gleichem_zustand_bleiben_gleich(dreieck, greenshields):
    for fd in (dreieck, greenshields):
        rho = 0.37 * fd.rho_j
        lauf = K.lauf(fd, [rho, rho], 0.1, 0.9 * 0.1 / fd.vf, 50)
        assert lauf.rho.tolist() == pytest.approx([rho, rho], abs=1e-12)
        assert lauf.bilanzfehler < 1e-12


def test_gleiche_zustaende_links_und_rechts_aendern_nichts_in_der_analyse():
    """Preset „Gleichmäßiger Verkehr“: keine Welle, Fehler null, Verdikt nennt ausdrücklich keine Welle (kein stiller Nulleffekt)."""
    a = E.analyse_welle(E.Settings(rho_l=40.0, rho_r=40.0))
    assert a.art == "keine" and a.l1 < 1e-9 and np.allclose(a.rho_ctm, 40.0)
    kind, text = E.verdict_welle(a)
    assert kind == "info" and "keine Welle" in text


@pytest.mark.parametrize("name", ["Dreieck", "Greenshields"])
def test_leere_und_volle_strecke_bleiben_stehen(name):
    fd = E.diagramm_von(name)
    for wert in (0.0, fd.rho_j):
        a = E.analyse_welle(E.Settings(diagramm=name, rho_l=wert, rho_r=wert, n=50))
        assert np.allclose(a.rho_ctm, wert) and a.bilanzfehler < 1e-12


def test_dichten_an_den_grenzen_der_regler_geben_endliche_zahlen():
    """ρ = 0 und ρ = ρ_j an den Reglergrenzen, kleinstes und größtes N, kleinstes und größtes C: nichts wird nan oder unendlich."""
    for diagramm in C.DIAGRAMME:
        for rl, rr in ((C.RHO_MIN, C.RHO_MAX), (C.RHO_MAX, C.RHO_MIN)):
            for n, c in ((C.N_MIN, C.C_MIN), (C.N_MAX, C.C_MAX)):
                a = E.analyse_welle(E.Settings(diagramm, rl, rr, n, c))
                assert np.all(np.isfinite(a.rho_ctm)) and np.isfinite(a.l1) and a.bilanzfehler < 1e-9, (diagramm, rl, rr, n, c)
                assert a.rho_ctm.min() >= -1e-9 and a.rho_ctm.max() <= a.fd.rho_j + 1e-9


def test_w_gleich_vf_gibt_schwelle_eins():
    """w = v_f: C* = v_f / max(v_f, w) = 1, rho_c = rho_j / 2, Kapazität v_f rho_j / 2."""
    fd = K.dreieck(100.0, 100.0, 150.0)
    assert K.cfl_schwelle(fd) == pytest.approx(1.0)
    assert fd.rho_c == pytest.approx(75.0) and fd.q_max == pytest.approx(7500.0)
    assert R.rh_geschwindigkeit(fd, 20.0, 130.0) == pytest.approx((fd.q(130.0) - fd.q(20.0)) / 110.0)


def test_w_groesser_als_vf_senkt_die_schwelle():
    assert K.cfl_schwelle(K.dreieck(60.0, 100.0, 150.0)) == pytest.approx(0.6)
    assert K.cfl_schwelle(K.dreieck(100.0, 20.0, 150.0)) == pytest.approx(1.0)


def test_front_kreuzung_ohne_kreuzung_ist_nan_und_am_rand_gefunden():
    assert np.isnan(K.front_kreuzung(np.full(10, 5.0), 0.1, 50.0))
    # Kreuzung zwischen der ersten und der zweiten Zelle: Mitten bei 0,05 und 0,15 km, Pegel 20 zwischen 10 und 30 liegt genau dazwischen
    assert K.front_kreuzung([10.0, 30.0, 30.0], 0.1, 20.0) == pytest.approx(0.1)
    # und zwischen den letzten beiden Zellen
    assert K.front_kreuzung([30.0, 30.0, 10.0], 0.1, 20.0) == pytest.approx(0.2)


def test_front_am_rand_ist_nan_statt_falscher_zahl():
    """Eine Welle, deren Front nach der Endzeit nicht mehr im Gebiet liegt, liefert keine Front (nan), keinen Fehler."""
    a = E.analyse_welle(E.Settings("Dreieck", 15.0, 105.0, 50, 0.9))
    assert np.isfinite(a.front_ctm)          # auf 24 km bei 0,08 h bleibt die Front im Gebiet
    rho = np.full(50, 105.0)
    assert np.isnan(K.front_kreuzung(rho, 24.0 / 50, 60.0))


def test_engpass_ohne_rueckstau_hat_keine_front():
    """Zufluss gleich Kapazität und darunter: kein Rückstau (q_in <= Q_B), Abfluss gleich Zufluss, Front nan, Länge 0."""
    for q_in, q_b in ((2000.0, 2000.0), (1500.0, 2000.0)):
        e = E.analyse_engpass(q_in, q_b)
        assert np.isnan(e["steigung"]) and e["rueckstau_km"] == 0.0
        assert e["abfluss"] == pytest.approx(q_in, rel=1e-9)
        kind, text = E.verdict_engpass(e, q_in, q_b)
        assert kind == "info" and "kein Rückstau" in text


def test_engpass_knapp_ueber_der_kapazitaet_hat_einen_rueckstau():
    e = E.analyse_engpass(2000.1, 2000.0)
    assert e["abfluss"] == pytest.approx(2000.0, rel=1e-9) and e["s_rh"] < 0


def test_engpass_verlangt_durch_spalten_teilbare_zellzahl():
    with pytest.raises(ValueError):
        M.engpass(K.dreieck(), 2100.0, 2000.0, n=801)


def test_zufallspaare_haben_mindestens_5_unterschied_und_die_richtige_klasse():
    fd = K.dreieck()
    for k in "FGAB":
        for links, rechts in M.zufallspaare(12345, k, 40):
            assert abs(links - rechts) >= 5.0 - 1e-12
            assert (links <= fd.rho_c) == (k in "FB") and (rechts <= fd.rho_c) == (k in "FA")


def test_zeitschritt_ganze_schrittzahl_und_untere_grenze_eins():
    """Mindestens ein Schritt, auch wenn Endzeit und Zellbreite winzig sind; die Schrittzahl ist ganz und dt * Schritte gleich Endzeit."""
    fd = K.dreieck()
    schritte, dt, _ = K.zeitschritt(fd, 1000.0, 0.001, 0.9)
    assert schritte == 1 and dt == pytest.approx(0.001)
    schritte, dt, c = K.zeitschritt(fd, 0.03, 0.08, 0.9)
    assert isinstance(schritte, int) and schritte * dt == pytest.approx(0.08) and abs(c - 0.9) < 0.01
