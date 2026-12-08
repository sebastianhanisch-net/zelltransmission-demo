"""Eigenschaftstests (metamorphe Tests) des CTM-Kerns: Aussagen, die für jedes Profil gelten und ohne Handrechnung geprüft werden.

* Maximumprinzip und Gesamtvariation: für C <= C* bleiben alle Dichten zwischen dem kleinsten und größten Anfangswert, und die Gesamtvariation wächst nicht.
* Teilchen-Loch-Symmetrie: Greenshields und das Dreieck mit w = v_f haben q(rho) = q(rho_j - rho); spiegelt man Ort und Dichte (rho -> rho_j - rho, x -> -x), spiegelt sich die Lösung.
* Verschiebung: auf dem Ring gilt: erst um k Zellen verschieben, dann rechnen, ist dasselbe wie erst rechnen, dann verschieben.
* Skalierung: gleiche Faktoren auf Zellbreite und Zeitschritt ändern bei gleicher CFL-Zahl nichts an der Dichte.
* Ein freier Sprung bei C = 1 wird exakt um ganze Zellen verschoben (Transport mit v_f)."""

import numpy as np
import pytest

import ztm_ctm as K
from ztm_rng import SplitMix64

DIAGRAMME = [K.dreieck(), K.dreieck(100.0, 100.0, 150.0), K.greenshields(), K.dreieck(60.0, 100.0, 150.0)]
IDS = ["dreieck", "dreieck_w_gleich_vf", "greenshields", "dreieck_w_groesser_vf"]


def profil(fd, rng, n):
    return np.array([rng.random() * fd.rho_j for _ in range(n)])


@pytest.mark.parametrize("fd", DIAGRAMME, ids=IDS)
def test_maximumprinzip_und_gesamtvariation_bei_c_bis_zur_schwelle(fd):
    rng = SplitMix64(4711)
    for k in range(25):
        n = 20 + int(rng.random() * 60)
        rho0 = profil(fd, rng, n)
        c = (0.2 + 0.8 * rng.random()) * K.cfl_schwelle(fd)
        lam = c / fd.vf
        rho = rho0.copy()
        tv = np.abs(np.diff(rho)).sum()
        for _ in range(40):
            rho, _ = K.schritt(fd, rho, lam)
            assert rho.min() >= rho0.min() - 1e-9 and rho.max() <= rho0.max() + 1e-9, (k,)
            tv_neu = np.abs(np.diff(rho)).sum()
            assert tv_neu <= tv + 1e-9, (k, tv, tv_neu)
            tv = tv_neu


@pytest.mark.parametrize("fd", [DIAGRAMME[1], DIAGRAMME[2]], ids=["dreieck_w_gleich_vf", "greenshields"])
def test_teilchen_loch_symmetrie(fd):
    assert fd.q(30.0) == pytest.approx(fd.q(fd.rho_j - 30.0))
    rng = SplitMix64(99)
    for k in range(20):
        n = 15 + int(rng.random() * 40)
        rho0 = profil(fd, rng, n)
        lam = (0.3 + 0.7 * rng.random()) / fd.vf
        a = K.lauf(fd, rho0, 1.0, lam, 30).rho
        b = K.lauf(fd, fd.rho_j - rho0[::-1], 1.0, lam, 30).rho
        assert b == pytest.approx(fd.rho_j - a[::-1], abs=1e-9), k


@pytest.mark.parametrize("fd", DIAGRAMME, ids=IDS)
def test_verschiebung_auf_dem_ring_vertauscht_mit_dem_rechnen(fd):
    rng = SplitMix64(2024)
    for k in range(15):
        n = 12 + int(rng.random() * 30)
        rho0 = profil(fd, rng, n)
        shift = 1 + int(rng.random() * (n - 1))
        lam = (0.2 + 0.8 * rng.random()) / fd.vf * K.cfl_schwelle(fd)
        erst_rechnen = np.roll(K.lauf(fd, rho0, 1.0, lam, 25, periodisch=True).rho, shift)
        erst_verschieben = K.lauf(fd, np.roll(rho0, shift), 1.0, lam, 25, periodisch=True).rho
        assert erst_verschieben == pytest.approx(erst_rechnen, abs=1e-9), k


@pytest.mark.parametrize("fd", DIAGRAMME, ids=IDS)
def test_skalierung_von_zellbreite_und_zeitschritt_aendert_nichts_bei_gleichem_c(fd):
    rng = SplitMix64(7)
    rho0 = profil(fd, rng, 40)
    c = 0.8 * K.cfl_schwelle(fd)
    a = K.lauf(fd, rho0, 0.1, c * 0.1 / fd.vf, 30).rho
    b = K.lauf(fd, rho0, 2.5, c * 2.5 / fd.vf, 30).rho
    assert b == pytest.approx(a, abs=1e-9)


def test_freier_sprung_wird_bei_c_gleich_eins_um_ganze_zellen_verschoben():
    fd = K.dreieck()
    rho0 = np.array([20.0] * 10 + [5.0] * 10)
    rho = K.lauf(fd, rho0, 1.0, 1.0 / fd.vf, 4).rho              # C = 1: vier Schritte, vier Zellen nach rechts
    assert rho[:14].tolist() == pytest.approx([20.0] * 14) and rho[14:].tolist() == pytest.approx([5.0] * 6)


@pytest.mark.parametrize("fd", DIAGRAMME, ids=IDS)
def test_gleichgewicht_ohne_sprung_bleibt_bei_jedem_c_gleich(fd):
    for rho in (0.0, 0.3 * fd.rho_c, fd.rho_c, 0.5 * (fd.rho_c + fd.rho_j), fd.rho_j):
        out = K.lauf(fd, np.full(30, rho), 0.05, 0.5 * 0.05 / fd.vf, 20).rho
        assert out == pytest.approx(np.full(30, rho), abs=1e-12)
