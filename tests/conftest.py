"""Gemeinsame Fixtures: Wurzelordner im Importpfad, die zwei Fundamentaldiagramme und eine Mini-Instanz, die von Hand gerechnet ist (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ztm_ctm as K  # noqa: E402


@pytest.fixture
def dreieck():
    """Dreieck-Diagramm der Demo: v_f 100 km/h, w 20 km/h, rho_j 150 Fz/km, also rho_c 25 Fz/km und Kapazität 2500 Fz/h."""
    return K.dreieck()


@pytest.fixture
def greenshields():
    """Greenshields-Diagramm: v_f 100 km/h, rho_j 150 Fz/km, rho_c 75 Fz/km, Kapazität 3750 Fz/h."""
    return K.greenshields()


@pytest.fixture
def mini(dreieck):
    """Vier Zellen, Dreieck, C = 0,5, links 15 und rechts 105 Fz/km (Handrechnung: Fluss über die mittlere Kante min(S(15), R(105)) = min(1500, 900) = 900 Fz/h)."""
    return dreieck, [15.0, 15.0, 105.0, 105.0]
