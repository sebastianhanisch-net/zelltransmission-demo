"""Exakte Riemann-Lösung (ztm_riemann.py): Handbeispiele B und C, Orakel über Legendre-Maximum und Massenbilanz (anderer Rechenweg als die Lösungsformeln)."""

from fractions import Fraction as Fr

import numpy as np
import pytest

import ztm_ctm as K
import ztm_riemann as R
from ztm_rng import SplitMix64

TRI = K.dreieck()
GRN = K.greenshields()


def test_handbeispiel_b_rankine_hugoniot_und_massenbilanz_der_front():
    s = R.rh_geschwindigkeit(TRI, 15.0, 105.0)
    assert s == pytest.approx(-20 / 3)
    assert (Fr(900) - Fr(1500)) / (Fr(105) - Fr(15)) == Fr(-20, 3)       # dieselbe Rechnung in Brüchen
    t, laenge, x0 = 0.08, 24.0, 12.0
    xf = x0 + s * t
    masse = 15.0 * xf + 105.0 * (laenge - xf)
    assert masse - (15.0 * x0 + 105.0 * (laenge - x0)) == pytest.approx(t * (1500.0 - 900.0))   # Massenzuwachs = T (q_L - q_R)
    assert R.fronten(TRI, 15.0, 105.0) == [pytest.approx(-20 / 3)]


def test_handbeispiel_c_faecher_greenshields_120_nach_30():
    st = R.stuecke(GRN, 120.0, 30.0)
    assert st[0][1] == pytest.approx(-60.0) and st[1][1] == pytest.approx(60.0)          # Fächerränder +-60 km/h
    assert float(R.dichte(GRN, 120.0, 30.0, [10.0], 10.0, 0.05)[0]) == pytest.approx(75.0)  # bei x/t = 0 ist rho = rho_c
    assert float(GRN.q(75.0)) == 3750.0                                                    # dort fließt die Kapazität
    assert float(GRN.q(120.0)) == pytest.approx(2400.0) and float(GRN.q(30.0)) == pytest.approx(2400.0)


def test_faecher_gegen_legendre_maximum_zweites_verfahren():
    """rho(xi) maximiert q(rho) - xi rho über dem Bereich der beiden Zustände (konkaves q); Gitter 0,1 Fz/km."""
    for rho_l, rho_r in ((120.0, 30.0), (60.0, 20.0), (130.0, 90.0), (140.0, 10.0)):
        gitter = np.arange(rho_r, rho_l + 1e-9, 0.1)
        st = R.stuecke(GRN, rho_l, rho_r)
        for xi in np.linspace(st[1][0] + 1.0, st[1][1] - 1.0, 9):
            gewaehlt = float(R.dichte(GRN, rho_l, rho_r, [100.0 + xi * 0.1], 100.0, 0.1)[0])
            legendre = gitter[int(np.argmax(GRN.q(gitter) - xi * gitter))]
            assert gewaehlt == pytest.approx(legendre, abs=0.06), (rho_l, rho_r, xi)


def test_dreieck_aufloesung_hat_plateau_bei_rho_c_und_kontakte_sonst():
    assert [round(f, 9) for f in R.fronten(TRI, 105.0, 15.0)] == [-20.0, 100.0]              # -w und v_f, Plateau dazwischen
    rho = R.dichte(TRI, 105.0, 15.0, [0.0, 5.0, 12.0], 10.0, 0.1)  # xi = -100, -50, +20: links, links, Plateau zwischen -20 und 100
    assert list(rho) == [105.0, 105.0, 25.0]
    assert [round(f, 9) for f in R.fronten(TRI, 20.0, 5.0)] == [100.0]                          # freier Kontakt
    assert [round(f, 9) for f in R.fronten(TRI, 100.0, 60.0)] == [-20.0]                        # gestauter Kontakt
    assert R.rh_geschwindigkeit(TRI, 20.0, 20.0) == 100.0 and R.rh_geschwindigkeit(TRI, 90.0, 90.0) == -20.0
    assert R.rh_geschwindigkeit(GRN, 75.0, 75.0) == pytest.approx(0.0)


def test_massenbilanz_der_exakten_loesung_in_brueche_ueber_viele_zustandspaare():
    """Summe der Zellmittel zur Zeit t = Anfangsmasse + t (q_L - q_R), solange keine Welle den Rand erreicht."""
    rng = SplitMix64(5)
    for fd in (TRI, GRN):
        for _ in range(60):
            rho_l, rho_r = rng.random() * 150, rng.random() * 150
            laenge, x0, t, n = 40.0, 20.0, 0.1, 400
            mittel = R.zellmittel(fd, rho_l, rho_r, x0, laenge, n, t)
            anfang = rho_l * x0 + rho_r * (laenge - x0)
            erwartet = anfang + t * float(fd.q(rho_l) - fd.q(rho_r))
            assert mittel.sum() * (laenge / n) == pytest.approx(erwartet, rel=1e-12, abs=1e-9)


def test_zellmittel_gleicht_dem_mittel_einer_feinen_abtastung():
    for fd, (rl, rr) in ((TRI, (105.0, 15.0)), (GRN, (120.0, 30.0)), (TRI, (15.0, 105.0)), (GRN, (30.0, 120.0))):
        n, laenge, x0, t = 20, 24.0, 12.321, 0.08
        dx = laenge / n
        fein = 400
        xs = (np.arange(n * fein) + 0.5) * (dx / fein)
        punkt = R.dichte(fd, rl, rr, xs, x0, t).reshape(n, fein).mean(axis=1)
        assert R.zellmittel(fd, rl, rr, x0, laenge, n, t) == pytest.approx(punkt, abs=0.2 * abs(rl - rr) / fein * 4)


def test_gleiche_zustaende_geben_konstante_loesung():
    for fd in (TRI, GRN):
        assert np.all(R.zellmittel(fd, 40.0, 40.0, 10.0, 24.0, 12, 0.08) == 40.0)


def test_exakt_stoss_hat_richtige_richtung_beide_diagramme():
    """Entropie: nur rho_l < rho_r bleibt ein Stoß (konkaves q); der umgekehrte Sprung ist ein Fächer oder Kontakt, nie ein Stoß."""
    for fd in (TRI, GRN):
        assert len(R.stuecke(fd, 20.0, 100.0)) == 2
        assert len(R.stuecke(fd, 100.0, 20.0)) >= 2
    assert len(R.stuecke(GRN, 100.0, 20.0)) == 3
