"""Erzeugt die Messtabellen der README aus `data/ztm_*.json` (eine Quelle: `tests/test_claims.py` baut dieselben Zeilen und sucht sie in der README).

Aufruf (Test-venv, aus dem Demo-Ordner): python tools/ztm_readme_tables.py [Name]   druckt eine Tabelle oder alle."""

import sys
from pathlib import Path

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))

import ztm_evaluation as E  # noqa: E402
from ztm_evaluation import dez, sig, tsd  # noqa: E402

FALL_NAMEN = {
    "aufloesung_105_7.5": "Auflösung 105 → 7,5 (Dreieck)",
    "frei_absteigend_20_5": "freier Verkehr 20 → 5",
    "frei_aufsteigend_5_20": "freier Verkehr 5 → 20",
    "gestaut_100_60": "gestaut 100 → 60",
    "aufbau_15_105": "Aufbau 15 → 105",
}
KLASSEN = {"F": "frei–frei", "G": "gestaut–gestaut", "A": "Auflösung (links gestaut, rechts frei)", "B": "Aufbau (links frei, rechts gestaut)"}
KLASSEN_C = (1.0, 1.053, 1.25, 1.5)
REGEL184_N = (3, 6, 10, 14)


def ja(x):
    return "ja" if x else "nein"


def ordnung():
    z = ["| Welle (C = 0,9, N = 200 bis 25 600) | Wellenart | Ordnung | Band | im Band? |", "|---|---|---|---|---|"]
    for schluessel in E.konvergenz_schluessel(0.9):
        r = E.konvergenz_fall(schluessel)
        lo, hi = E.ORDNUNGS_BAND[E.ordnungs_klasse(r["art"])]
        z.append(f"| {E.KONV_NAMEN[schluessel.rsplit('|', 1)[0]]} | {E.WELLEN_NAMEN[r['art']]} | {dez(r['ordnung'], 2)} | {dez(lo, 2)} bis {dez(hi, 2)} | {ja(lo <= r['ordnung'] <= hi)} |")
    return z


def ordnung_c05():
    faelle = E.tabelle("konvergenz")["faelle"]
    z = ["| Welle (N = 200 bis 6 400) | Ordnung bei C = 0,5 | Ordnung bei C = 0,9 (gleiches N-Fenster) |", "|---|---|---|"]
    for schluessel, r in faelle.items():
        if not schluessel.endswith("|0.5"):
            continue
        basis = schluessel.rsplit("|", 1)[0]
        zellen = [n for n in r["zellen"]]
        r9 = faelle[basis + "|0.9"]
        from ztm_measure import auswertung_ordnung
        o9 = auswertung_ordnung(zellen, r9["fehler"][: len(zellen)])["ordnung"]
        z.append(f"| {E.KONV_NAMEN[basis]} | {dez(r['ordnung'], 2)} | {dez(o9, 2)} |")
    return z


def fein():
    f = E.tabelle("fein")["faelle"]
    z = ["| Fächer (Greenshields, C = 0,9, eine Lage) | N | Ordnung je Verdopplung | Mittel der letzten zwei | Urteil nach dem Kriterium |", "|---|---|---|---|---|"]
    for name, titel in (("aufloesung_120_30", "Auflösung 120 → 30"), ("faecher_frei_60_20", "Fächer im freien Verkehr 60 → 20")):
        r = f[name]
        urteil, mittel = E.fein_urteil(r["paarweise"])
        z.append(f"| {titel} | {tsd(r['zellen'][0])} bis {tsd(r['zellen'][-1])} | {' / '.join(dez(p, 2) for p in r['paarweise'])} | {dez(mittel, 2)} | {urteil} |")
    return z


def schwelle():
    s = E.tabelle("cfl")["schwelle"]
    z = ["| v_f, w (km/h) | C* = v_f / max(v_f, w) | erstes C mit Verletzung (Raster 0,01) | Tripel mit Verletzung dort | Verletzungen bei C ≤ C* |", "|---|---|---|---|---|"]
    for k, v in s.items():
        vf, w = k.split("|")
        z.append(f"| {vf}, {w} | {dez(v['vorhersage'], 2)} | {dez(v['erste_verletzung'], 2)} | {v['tripel_dort']} | {v['verletzungen_bis_cstern']} |")
    return z


def still_falsch():
    s = E.tabelle("cfl")["still_falsch"]
    z = ["| Welle (Dreieck, N = 400) | C | Front im CTM (km) | Front exakt (km) | Zellen außerhalb [0, ρ_j] | L1 (Fz) |", "|---|---|---|---|---|---|"]
    for name, titel in FALL_NAMEN.items():
        for c in (1.0, 1.5):
            r = s[f"{name}|{c}"]
            z.append(f"| {titel} | {dez(c, 1)} | {dez(r['front'], 2)} | {dez(r['front_exakt'], 2)} | {r['ausserhalb']} | {sig(r['l1'], 3)} |")
    return z


def klassen():
    k = E.tabelle("cfl")["klassen"]
    z = ["| Klasse (30 Zufallspaare, 160 Schritte) | " + " | ".join(f"C = {dez(c, 3)}" for c in KLASSEN_C) + " |", "|---|" + "---|" * len(KLASSEN_C)]
    for kl, titel in KLASSEN.items():
        z.append(f"| {titel} | " + " | ".join(f"{dez(100 * k[f'{kl}|{c}|160']['anteil'], 0)} % ({k[f'{kl}|{c}|160']['urteil']})" for c in KLASSEN_C) + " |")
    return z


def ausmass():
    k = E.tabelle("cfl")["klassen"]
    z = ["| Schritte | 20 | 40 | 80 | 160 |", "|---|---|---|---|---|",
         "| Median der kleinsten Dichte, frei–frei, C = 1,25 (Fz/km) | " + " | ".join(sig(k[f"F|1.25|{s}"]["median_kleinstes"], 2) for s in (20, 40, 80, 160)) + " |"]
    return z


def front():
    s = E.tabelle("front")["stoesse"]
    z = ["| Diagramm | N | größte Abweichung (km/h) | mittlere (km/h) | Messauflösung dx/(T/2) (km/h) |", "|---|---|---|---|---|"]
    for name, titel in (("dreieck", "Dreieck"), ("greenshields", "Greenshields")):
        for n in (200, 800, 3200):
            r = s[f"{name}|{n}"]
            z.append(f"| {titel} | {n} | {dez(r['groesste'], 3)} | {dez(r['mittel'], 3)} | {dez(r['aufloesung'], 3)} |")
    return z


def engpass():
    s = E.tabelle("front")["engpass"]
    z = ["| Diagramm | N | größte Abweichung der Rückstaufront (km/h) | mittlere (km/h) | größte relative Abweichung des Abflusses von Q_B |", "|---|---|---|---|---|"]
    for name, titel in (("dreieck", "Dreieck"), ("greenshields", "Greenshields")):
        for n in (200, 800):
            r = s[f"{name}|{n}"]
            z.append(f"| {titel} | {n} | {dez(r['groesste'], 3)} | {dez(r['mittel'], 3)} | {sig(r['abfluss_rel'], 2)} |")
    return z


def regel184():
    r = E.tabelle("regel184")["n"]
    z = ["| Ring n | Zustände 2^n | Godunov-CTM weicht von Regel 184 ab | Daganzo-Form Q = N weicht von Regel 184 ab | Daganzo-Form Q = N/2 weicht vom Godunov-CTM ab |", "|---|---|---|---|---|"]
    for n in REGEL184_N:
        v = r[str(n)]
        z.append(f"| {n} | {v['zustaende']} | {v['godunov_weicht_ab']} | {v['daganzo_q_gleich_n_weicht_von_184_ab']} | {v['daganzo_q_halbe_weicht_vom_godunov_ab']} |")
    return z


def cfl1():
    z = ["| Zellen N | Schritte | wirkliche CFL-Zahl | L1 (Fz) | v_f T / Δx ganzzahlig? |", "|---|---|---|---|---|"]
    for r in E.tabelle("cfl1")["zeilen"]:
        z.append(f"| {r['zellen']} | {r['schritte']} | {dez(r['c_wirklich'], 4)} | {sig(r['l1'], 2)} | {ja(r['ganzzahlig'])} |")
    return z


def lagen():
    streu = E.tabelle("konvergenz")["lagenstreuung_stoss_dreieck"]
    mittel = E.tabelle("lagen")["mittel4_gegen_mittel8_stoss_dreieck"]
    z = ["| N | Fehler einer einzelnen Lage: Spannweite über 8 Lagen, relativ zum Mittel | Mittel über 4 Lagen weicht vom Mittel über 8 Lagen ab |", "|---|---|---|"]
    for n in ("200", "800", "3200"):
        z.append(f"| {n} | {dez(100 * streu[n]['relativ'], 0)} % | {dez(100 * mittel[n]['relativ'], 1)} % |")
    return z


TABELLEN = {f.__name__: f for f in (ordnung, ordnung_c05, fein, schwelle, still_falsch, klassen, ausmass, front, engpass, regel184, cfl1, lagen)}


if __name__ == "__main__":
    namen = sys.argv[1:] or list(TABELLEN)
    for name in namen:
        print(f"### {name}")
        print("\n".join(TABELLEN[name]()))
        print()
