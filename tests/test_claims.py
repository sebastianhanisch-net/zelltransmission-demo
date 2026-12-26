"""Jede Zahl der README und der Kernantworten der App steht hier: Tabellen werden aus data/ztm_*.json neu gebildet und zeilenweise in der README gesucht,
Sätze als Bedingungen über die ganzen Reihen geprüft. Zahlen aus der Planung oder früheren Messungen stehen nicht in der README (nur qualitativ im Abschnitt „Befunde und Korrekturen“).

Zahl in der README -> Test:
* Tabellen (Front, Engpass, Ordnung, C = 0,5, feine Zellen, Lagen, Schwelle, zwei Gesichter, Klassen, Ausmaß, C = 1, Regel 184): `test_tabelle_steht_in_der_readme[...]`
* 300 Läufe, Bilanzfehler, keine Zelle außerhalb: `test_dauertest_aussage`; Vergleichsmaß: `test_front_innerhalb_der_messaufloesung`; Zwei Tripel über C*: `test_zwei_tripel_verlassen_den_bereich_nur_ueber_cstern`
* Engpassfälle (Q_B-Bereich, 3 %, |s| 2 bis 28): `test_engpassfaelle_haben_die_beschriebene_form`; Abfluss gleich Q_B: `test_abfluss_gleich_q_b`
* Bänder, Urteile „im Band“, „offen“: `test_alle_ordnungen_liegen_in_ihrem_band`, `test_feine_zellen_urteil_offen_und_kriterium`
* Schwelle: `test_schwelle_*`; „Δx/Δt ≥ min(u, w)“ bis 5: `test_alte_zeitschrittform_erlaubte_c_bis_5`
* zwei Gesichter, Klassen, Richtung, Ausmaß: `test_zwei_gesichter_*`, `test_klassen_*`, `test_richtung_*`, `test_ausmass_waechst`
* C = 1: `test_cfl1_*`; Regel 184: `test_regel184_*`; Lagen: `test_lagen_*`; Konstanten: `test_konstanten_*`; Kernantworten: `test_kernantworten_*`"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL / "tools"))

import ztm_constants as C  # noqa: E402
import ztm_ctm as K  # noqa: E402
import ztm_evaluation as E  # noqa: E402
import ztm_make_tables as MT  # noqa: E402
import ztm_measure as M  # noqa: E402
import ztm_readme_tables as T  # noqa: E402
import ztm_regel184 as G  # noqa: E402
from ztm_evaluation import dez, sig  # noqa: E402

README = (WURZEL / "README.md").read_text(encoding="utf-8")
APP = (WURZEL / "app.py").read_text(encoding="utf-8")


def daten(name):
    return json.loads((WURZEL / "data" / f"ztm_{name}.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ Tabellen
@pytest.mark.parametrize("name", list(T.TABELLEN))
def test_tabelle_steht_in_der_readme(name):
    zeilen = T.TABELLEN[name]()
    assert len(zeilen) >= 3
    fehlend = [z for z in zeilen if z not in README.splitlines()]
    assert not fehlend, fehlend


def test_readme_ohne_platzhalter():
    for wort in ("TODO", "TESTZAHL", "ORAKEL-STUB", "Gerüst"):
        assert wort not in README, wort


# ------------------------------------------------------------------ Erhaltung und Front
def test_dauertest_aussage():
    d = daten("front")["dauertest"]
    assert d["laeufe"] == 300 and d["ausserhalb"] == 0 and d["bilanz"] < 1e-12
    assert f"In {d['laeufe']} Läufen" in README and f"höchstens {sig(d['bilanz'], 2)}, und nach 300 Schritten lag keine Zelle außerhalb von [0, ρ_j]" in README
    assert "relative Bilanzfehler höchstens 6,9e-15" in README          # die Zahl, so wie die Kernantwort der App sie nennt
    assert "höchstens " + sig(d["bilanz"], 2) in E.kernfragen()[0][1]


def test_front_innerhalb_der_messaufloesung():
    """Für jede Zeile der Front-Tabelle: größte Abweichung kleiner als das Vergleichsmaß dx/(T/2) = (24/N)/(0,04) km/h."""
    s = daten("front")["stoesse"]
    for k, v in s.items():
        n = int(k.split("|")[1])
        assert v["aufloesung"] == pytest.approx(M.GEBIET_KM / n / (M.ENDZEIT_H / 2)) and v["groesste"] < v["aufloesung"], k
        assert v["anzahl"] == 200


def test_engpassfaelle_haben_die_beschriebene_form():
    for fd, seed in ((K.dreieck(), MT.SEEDS["engpass_tri"]), (K.greenshields(), MT.SEEDS["engpass_grn"])):
        faelle = M.zufalls_engpaesse(fd, seed, 100)
        assert len(faelle) == 100
        for q_in, q_b in faelle:
            assert 0.5 * fd.q_max <= q_b <= 0.95 * fd.q_max and q_in >= 1.03 * q_b - 1e-9 and q_in <= 0.995 * fd.q_max + 1e-9
            assert 2.0 <= abs(M.rueckstau_rh(fd, q_in, q_b)) <= 28.0 + 1e-9
    assert "|s| zwischen 2 und 28 km/h" in README and "mindestens 3 % über Q_B" in README and "zwischen 0,5 und 0,95 der Kapazität" in README


def test_abfluss_gleich_q_b():
    e = daten("front")["engpass"]
    assert all(v["abfluss_rel"] == 0 and v["anzahl"] == 100 for v in e.values())
    assert "größte relative Abweichung 0 in allen Fällen" in README


def test_standardrueckstau_geschwindigkeit():
    assert R_s() == pytest.approx(-20.0 / 3.0) and dez(R_s()) == "-6,67"
    assert "wächst mit −6,67 km/h" in README


def R_s():
    import ztm_riemann as R
    return R.rh_geschwindigkeit(K.dreieck(), 15.0, 105.0)


# ------------------------------------------------------------------ Ordnung
def test_alle_ordnungen_liegen_in_ihrem_band():
    for schluessel in E.konvergenz_schluessel(0.9):
        r = E.konvergenz_fall(schluessel)
        lo, hi = E.ORDNUNGS_BAND[E.ordnungs_klasse(r["art"])]
        assert lo <= r["ordnung"] <= hi, (schluessel, r["ordnung"])
    assert len(E.konvergenz_schluessel(0.9)) == 10
    assert E.ORDNUNGS_BAND == {"stoss": (0.90, 1.10), "faecher": (0.70, 0.95), "linear": (0.40, 0.60)}
    assert "Stoß 0,90 bis 1,10, Greenshields-Fächer 0,70 bis 0,95, lineare Welle im Dreieck 0,40 bis 0,60" in README


def test_nur_der_stoss_15_105_ist_im_dreieck_ein_echter_stoss():
    arten = {k: E.konvergenz_fall(k)["art"] for k in E.konvergenz_schluessel(0.9) if k.startswith("dreieck")}
    assert [k for k, a in arten.items() if a == "stoss"] == ["dreieck|stoss_aufbau|0.9"]
    assert all(a in ("kontakt", "aufloesung") for k, a in arten.items() if a != "stoss")


def test_feine_zellen_urteil_offen_und_kriterium():
    f = daten("fein")["faelle"]
    for name, r in f.items():
        urteil, mittel = E.fein_urteil(r["paarweise"])
        assert urteil == "offen" and 0.88 <= mittel < 0.92, name
        assert r["zellen"][0] == 12800
    assert f["aufloesung_120_30"]["zellen"][-1] == 204800 and f["faecher_frei_60_20"]["zellen"][-1] == 102400
    assert "mindestens 0,92 „strebt gegen 1“, unter 0,88 „bleibt deutlich unter 1“" in README
    kern = E.kernfragen()[1][1]
    assert "„offen“" in kern and "0,89" in kern


def test_c_05_fenster_und_ordnung():
    zeilen = [k for k in daten("konvergenz")["faelle"] if k.endswith("|0.5")]
    assert len(zeilen) == 3
    for k in zeilen:
        assert max(daten("konvergenz")["faelle"][k]["zellen"]) == 6400


def test_lagen_aussagen():
    streu = daten("konvergenz")["lagenstreuung_stoss_dreieck"]
    mittel = daten("lagen")["mittel4_gegen_mittel8_stoss_dreieck"]
    rel = [v["relativ"] for v in mittel.values()]
    assert f"um {dez(100 * min(rel), 1)} bis {dez(100 * max(rel), 1)} % ab" in README
    sp = [v["relativ"] for v in streu.values()]
    assert f"beträgt {dez(100 * min(sp), 0)} bis {dez(100 * max(sp), 0)} % des Mittels" in README
    assert all(v["lagen"] == 8 for v in streu.values()) and all(v["lagen_gegen"] == 8 for v in mittel.values())
    assert MT.lagen(6400) == 4 and MT.lagen(12800) == 2
    p = daten("konvergenz")["faelle"]["dreieck|stoss_aufbau|0.9"]["paarweise"]
    assert (dez(p[-2], 2), dez(p[-1], 2)) == ("0,56", "2,05") and "0,56 und 2,05" in README
    assert dez(daten("konvergenz")["faelle"]["dreieck|stoss_aufbau|0.9"]["ordnung"], 2) == "1,00"


# ------------------------------------------------------------------ Zeitschritt
def test_schwelle_vorhersage_und_erste_verletzung():
    s = daten("cfl")["schwelle"]
    assert set(s) == {"100|100", "100|20", "60|100", "60|150"}
    for k, v in s.items():
        vf, w = (float(x) for x in k.split("|"))
        assert v["vorhersage"] == pytest.approx(vf / max(vf, w))
        assert v["erste_verletzung"] == pytest.approx(round(v["vorhersage"] + 0.01, 2))      # nächster Rasterpunkt über C*
        assert v["verletzungen_bis_cstern"] == 0 and v["tripel_dort"] > 0
    assert "das erste C mit einer Verletzung im Raster ist der nächste Rasterpunkt darüber" in README


def test_zwei_tripel_verlassen_den_bereich_nur_ueber_cstern():
    """Die Begründung der Schwelle: bis C* bleiben die beiden Tripel zulässig, darüber verlässt das passende den Bereich."""
    for fd in (K.dreieck(100.0, 20.0), K.dreieck(100.0, 100.0), K.dreieck(60.0, 150.0), K.greenshields()):
        duenn = np.array([0.0, 0.01, 0.0])
        voll = np.array([fd.rho_j, fd.rho_j - 0.01, fd.rho_j])

        def mitte(rho, c):
            neu, _ = K.schritt(fd, rho, c / fd.vf, links=float(rho[0]), rechts=float(rho[2]))
            return neu[1]

        cstern = K.cfl_schwelle(fd)
        assert mitte(duenn, cstern) >= -1e-12 and mitte(voll, cstern) <= fd.rho_j + 1e-12
        if fd.w > fd.vf:
            assert mitte(voll, 1.01 * cstern) > fd.rho_j
        else:
            assert mitte(duenn, 1.01 * cstern) < 0
    assert "ergibt sich aus zwei Schranken" in README and "nicht bewiesen" not in README and "nicht bewiesen" not in APP


def test_keine_front_messung_wird_als_stoss_messung_bezeichnet():
    """Im Dreieck sind 165 der 200 Zufallssprünge Kontakte."""
    fd = K.dreieck()
    spruenge = M.zufalls_stoesse(fd, MT.SEEDS["stoesse_tri"], 200)
    assert sum(1 for l, r in spruenge if l >= fd.rho_c - 1e-9 or r <= fd.rho_c + 1e-9) == 165
    assert "im Dreieck sind 165 davon Kontakte" in README and "200 zufällige Stöße" not in README


def test_alte_zeitschrittform_erlaubte_c_bis_5():
    vf, w = 100.0, 20.0
    assert vf / min(vf, w) == 5.0
    assert "ein C bis 5, gemessen wird ab 1,01 verletzt" in README and daten("cfl")["schwelle"]["100|20"]["erste_verletzung"] == 1.01


def test_zwei_gesichter_fuenf_wellen():
    s = daten("cfl")["still_falsch"]
    a = s["aufloesung_105_7.5|1.5"]
    assert a["ausserhalb"] == 0 and 7.5 - 1e-9 <= a["kleinstes"] and a["groesstes"] <= 105 + 1e-9
    assert a["front_exakt"] - a["front"] == pytest.approx(1.99, abs=0.01) and "rund 2 km zu weit hinten" in README
    assert s["frei_absteigend_20_5|1.5"]["ausserhalb"] == 63 and s["frei_aufsteigend_5_20|1.5"]["ausserhalb"] == 91
    for k in ("aufloesung_105_7.5", "gestaut_100_60", "aufbau_15_105"):
        assert s[f"{k}|1.5"]["ausserhalb"] == 0 and s[f"{k}|1.0"]["ausserhalb"] == 0
    for k in FALL_KEYS:
        assert s[f"{k}|1.0"]["ausserhalb"] == 0 and s[f"{k}|1.0"]["bilanz"] < 1e-12


FALL_KEYS = list(T.FALL_NAMEN)


def test_klassen_urteile_und_kriterium():
    k = daten("cfl")["klassen"]
    assert M.urteil_klasse(0.9) == "divergiert" and M.urteil_klasse(0.8999) == "gemischt" and M.urteil_klasse(0.1) == "bleibt zulässig" and M.urteil_klasse(0.1001) == "gemischt"
    assert all(v["paare"] == 30 for v in k.values())
    for c in (1.0, 1.053, 1.25, 1.5):
        assert k[f"G|{c}|160"]["anteil"] == 0 and k[f"A|{c}|160"]["anteil"] == 0
    assert k["B|1.5|160"]["urteil"] == "gemischt" and k["B|1.25|160"]["urteil"] == "bleibt zulässig" and k["B|1.053|160"]["urteil"] == "bleibt zulässig"
    assert round(100 * k["B|1.5|160"]["anteil"]) == 23 and "liegt der Anteil bei 23 % und damit über der 10-%-Grenze" in README
    assert "Bei C = 1,053 und 1,25 gilt „bleibt zulässig“ wie vorher" in README
    for c in (1.053, 1.25, 1.5):
        assert 0.7 <= k[f"F|{c}|160"]["anteil"] < 0.9 and k[f"F|{c}|160"]["urteil"] == "gemischt"


def test_richtung_aussage():
    r = daten("cfl")["richtung"]
    assert (round(100 * r["60"]["aufsteigend"]), round(100 * r["60"]["absteigend"]), r["60"]["paare"]) == (100, 67, 60)
    assert (round(100 * r["30"]["aufsteigend"]), round(100 * r["30"]["absteigend"]), r["30"]["paare"]) == (100, 67, 30)
    assert "aufsteigend 100 %, absteigend 67 % (60 Paare)" in README and "bei 30 Paaren sind es 100 % und 67 %" in README


def test_ausmass_waechst():
    k = daten("cfl")["klassen"]
    werte = [k[f"F|1.25|{s}"]["median_kleinstes"] for s in (20, 40, 80, 160)]
    assert all(w < 0 for w in werte) and all(abs(b) > 10 * abs(a) for a, b in zip(werte, werte[1:]))      # mehr als eine Zehnerpotenz je Verdopplung
    assert [abs(w) for w in werte][-1] > 1e12 and "um Größenordnungen" in README
    ausfall = daten("cfl")["ausfall_5_20"]
    assert all(v["anteil"] == 1.0 for v in ausfall.values())


def test_cfl1_ganzzahlig_genau_dann_exakt():
    z = daten("cfl1")["zeilen"]
    for r in z:
        dx = M.GEBIET_KM / r["zellen"]
        assert r["ganzzahlig"] == (r["zellen"] % 3 == 0) == (abs(100 * 0.08 / dx - round(100 * 0.08 / dx)) < 1e-9)
        assert (r["l1"] < 1e-9) == r["ganzzahlig"], r
        assert (abs(r["c_wirklich"] - 1.0) < 1e-12) == r["ganzzahlig"]


# ------------------------------------------------------------------ Regel 184
def test_regel184_aufzaehlung_in_den_zahlen_der_readme():
    r = daten("regel184")["n"]
    assert sorted(int(k) for k in r) == list(range(3, 15))
    for n, v in r.items():
        n = int(n)
        assert v["zustaende"] == 2**n and v["godunov_weicht_ab"] == 2**n - 2          # nur „leer“ und „voll“ stimmen überein
        assert v["daganzo_q_gleich_n_weicht_von_184_ab"] == 0 and v["daganzo_q_halbe_weicht_vom_godunov_ab"] == 0
    assert G.wolfram_nummer() == 184 and format(184, "08b") == "10111000" and "Wolfram-Tabelle 10111000" in README


def test_regel184_godunov_liefert_bruchwerte_und_bleibt_ganzzahlig_nur_bei_leer_und_voll():
    n = 6
    ganz = [m for m in range(2**n) if all(x.denominator == 1 for x in G.godunov(G.zustand(n, m)))]
    assert len(ganz) == 2 ** n - 62 and set(ganz) == {0, 2**n - 1}
    assert G.godunov((1, 0, 0, 0, 0, 0)) == (G.Fraction(1, 2), G.Fraction(1, 2), 0, 0, 0, 0)


# ------------------------------------------------------------------ Konstanten und Kernantworten
def test_konstanten_stimmen_zwischen_app_und_messung_ueberein():
    assert (C.STRECKE_KM, C.ENDZEIT_H, C.SPRUNG_KM) == (M.GEBIET_KM, M.ENDZEIT_H, M.SPRUNG_KM) == (24.0, 0.08, 12.321)
    assert (C.CFL_N, C.CFL_STRECKE_KM, C.CFL_SPRUNG_KM) == (M.CFL_ZELLEN, M.CFL_STRECKE_KM, M.CFL_SPRUNG_KM) == (400, 20.0, 8.642) and M.CFL_ENDZEIT_H == 0.06
    assert (C.VF, C.W, C.RHO_J) == (K.dreieck().vf, K.dreieck().w, K.dreieck().rho_j) == (100.0, 20.0, 150.0)
    assert (C.ENGPASS_N, C.ENGPASS_STRECKE_KM, C.ENGPASS_ORT_KM, C.ENGPASS_ENDZEIT_H) == (800, 20.0, 15.0, 0.5)
    assert C.GEGENFALL == (60.0, 100.0) and K.cfl_schwelle(K.dreieck(*C.GEGENFALL, 150.0)) == pytest.approx(0.6)


def test_diagramm_zahlen_der_readme():
    d, g = K.dreieck(), K.greenshields()
    assert (d.rho_c, d.q_max, g.rho_c, g.q_max) == (25.0, 2500.0, 75.0, 3750.0)
    assert "ρ_c = 25 Fz/km und Kapazität 2500 Fz/h" in README and "ρ_c = 75 Fz/km und Kapazität 3750 Fz/h" in README
    assert "Sprung bei 12,321 km, Endzeit 0,08 h" in README and "Sprung bei 8,642 km" in README and "Engpass bei 15 km, 800 Zellen, 0,5 h" in README


def test_kernantworten_nennen_ihre_bedingungen_und_zahlen_aus_den_reihen():
    (k1, t1), (k2, t2), (k3, t3) = E.kernfragen()
    assert (k1, k2, k3) == ("success", "info", "warning")
    front = daten("front")
    assert f"{dez(front['stoesse']['dreieck|800']['groesste'], 2)} km/h (Dreieck)" in t1 and f"{dez(front['stoesse']['greenshields|800']['groesste'], 2)} km/h (Greenshields)" in t1
    assert "je 200 zufällige Sprünge" in t1 and "C ≤ 1" in t1
    kv = daten("konvergenz")["faelle"]
    for k in ("dreieck|stoss_aufbau|0.9", "greenshields|stoss_aufbau|0.9", "greenshields|faecher_frei|0.9", "greenshields|aufloesung_120_30|0.9", "dreieck|kontakt_frei|0.9"):
        assert dez(kv[k]["ordnung"], 2) in t2, k
    assert "C = 0,9" in t2 and "N = 200 bis 25 600" in t2
    cfl = daten("cfl")
    assert "Dichten bei C = 1,50" in t3 and f"{dez(cfl['klassen']['F|1.25|160']['anteil'] * 100, 0)} % von 30" in t3 and "keine Einzelzahl" in t3


def test_app_texte_nennen_die_geschwisterdemos_ohne_link_und_ohne_planwoerter():
    for name in ("kapazitaetsabfall-demo", "stringstabilitaet-demo", "nagel-schreckenberg-demo"):
        assert name in APP
        assert f"github.com/sebastian-hanisch/{name}" not in APP + README and f"github.com/sebastianhanisch-net/{name}" not in APP + README
        assert f"{name}.streamlit" not in APP + README
    for wort in ("geplant", "folgt", "Stück 2", "Stück 4", "Phase 0"):
        assert wort not in APP and wort not in README, wort
    assert "Regel 184 ist das CTM" not in APP.replace("„Regel 184 ist das CTM“ gilt", "")
