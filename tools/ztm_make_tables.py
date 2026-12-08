"""Erzeugt die eingefrorenen Messreihen `data/ztm_<teil>.json` der Demo und prüft sie (`--check`).

Aufruf (Test-venv, aus dem Demo-Ordner, immer mit `< /dev/null`):
    python tools/ztm_make_tables.py --teil konvergenz|fein|lagen|cfl|cfl1|front|regel184|alle    schreibt die Dateien neu
    python tools/ztm_make_tables.py --check                                            rechnet eine kleinere Teilmenge neu und vergleicht (Band, keine Laufzeit)

Zufalls-Seeds (getrennt von allen Seeds der Pläne, Basis 21061210 + 100000 N mit N = 1): 21161211 Zeitschrittschwelle, 21161212 Stöße (Dreieck),
22161212 Stöße (Greenshields), 21161213 Engpass (Dreieck), 22161213 Engpass (Greenshields), 21161214 Dauertest, 21161215 bis 21161218 Klassen F, G, A, B,
21161219 Richtung. Nichts wurde abgestimmt: N, C und Schrittzahlen sind Messreihen, keine Regler, die ein Optimum suchen.

Kriterien, die VOR dem Lauf festgelegt waren:
* Ordnung je Wellenart: Ausgleichsgerade über N = 200 ... 25 600, je Zellzahl Mittel über 4 Lagen der Sprungstelle (2 ab N = 12 800). Stoß erwartet 0,9 bis 1,1,
  Greenshields-Fächer 0,7 bis 0,95, lineare Welle im Dreieck 0,4 bis 0,6 (Bänder des Plans).
* „strebt gegen 1“, wenn die letzten zwei paarweisen Ordnungen bei feinen Zellen im Mittel mindestens 0,92 sind; „bleibt deutlich unter 1“ unter 0,88; dazwischen offen.
* Zeitschritt: eine Klasse „divergiert“ bei mindestens 90 % der Paare außerhalb [0, rho_j], „bleibt zulässig“ bei höchstens 10 %, sonst „gemischt“.
* Front gegen Rankine-Hugoniot: bestätigt, wenn die größte Abweichung bei N = 800 unter 0,5 km/h liegt; Abfluss gleich Q_B auf 1e-9 relativ; Dauertest
  Bilanzfehler unter 1e-12, keine Dichte außerhalb [0, rho_j] bei C <= 1."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))

import ztm_ctm as K  # noqa: E402
import ztm_measure as M  # noqa: E402
import ztm_regel184 as G  # noqa: E402

DATA = WURZEL / "data"
TRI, GRN = K.dreieck(), K.greenshields()
NS = [200 * 2**k for k in range(8)]                      # 200 ... 25 600
FAELLE_TRI = [("stoss_aufbau", 15.0, 105.0), ("kontakt_frei", 20.0, 5.0), ("kontakt_gestaut", 100.0, 60.0), ("aufloesung", 105.0, 15.0), ("kontakt_aufbau_gestaut", 60.0, 120.0)]
FAELLE_GRN = [("stoss_aufbau", 60.0, 130.0), ("faecher_frei", 60.0, 20.0), ("faecher_gestaut", 130.0, 90.0), ("aufloesung_120_30", 120.0, 30.0), ("aufloesung_stark", 140.0, 10.0)]
SEEDS = {"schwelle": 21161211, "stoesse_tri": 21161212, "stoesse_grn": 22161212, "engpass_tri": 21161213, "engpass_grn": 22161213, "dauertest": 21161214,
         "klasse_F": 21161215, "klasse_G": 21161216, "klasse_A": 21161217, "klasse_B": 21161218, "richtung": 21161219}


def lagen(n):
    return 4 if n <= 6400 else 2


def log(text):
    print(text, flush=True)


# ------------------------------------------------------------------ Teile
def teil_konvergenz(ns=NS, nur_c09=False):
    ergebnis = {"zellzahlen": ns, "gebiet_km": M.GEBIET_KM, "endzeit_h": M.ENDZEIT_H, "sprung_km": M.SPRUNG_KM, "faelle": {}}
    plan = [("dreieck", TRI, FAELLE_TRI, 0.9), ("greenshields", GRN, FAELLE_GRN, 0.9)]
    if not nur_c09:
        plan += [("dreieck", TRI, [FAELLE_TRI[0]], 0.5), ("greenshields", GRN, [FAELLE_GRN[0], FAELLE_GRN[3]], 0.5)]
    for name, fd, faelle, c in plan:
        n_liste = ns if c == 0.9 else [n for n in ns if n <= 6400]
        for fall, rl, rr in faelle:
            t0 = time.time()
            r = M.konvergenz(fd, rl, rr, c, n_liste, lagen)
            r.update({"diagramm": name, "von": rl, "nach": rr, "c": c})
            ergebnis["faelle"][f"{name}|{fall}|{c}"] = r
            log(f"konvergenz {name} {fall} C={c}: Ordnung {r['ordnung']:.3f}, paarweise {[round(p, 2) for p in r['paarweise']]} ({time.time() - t0:.0f} s)")
    # Lage der Sprungstelle: Streuung des Einzel-L1 um das Mittel über 8 Lagen (Stoß, Dreieck, C = 0,9)
    streu = {}
    for n in (200, 800, 3200):
        werte = [M.l1_fehler(TRI, 15.0, 105.0, n, 0.9, 1, x0=x0)[0] for x0 in M.lagen_der_sprungstelle(n, 8)]
        streu[str(n)] = {"relativ": float((max(werte) - min(werte)) / np.mean(werte)), "lagen": 8}
    ergebnis["lagenstreuung_stoss_dreieck"] = streu
    log(f"Lagenstreuung {streu}")
    return ergebnis


def teil_lagen():
    """Wie weit liegt das Mittel über 4 Lagen der Sprungstelle (so wird in der Ordnungsreihe gemittelt) vom Mittel über 8 Lagen (Stoß, Dreieck, C = 0,9)?"""
    mittel = {}
    for n in (200, 800, 3200):
        m4 = M.l1_fehler(TRI, 15.0, 105.0, n, 0.9, 4)[0]
        m8 = M.l1_fehler(TRI, 15.0, 105.0, n, 0.9, 8)[0]
        mittel[str(n)] = {"relativ": float(abs(m4 - m8) / m8), "lagen_gegen": 8}
    log(f"Mittel über 4 gegen 8 Lagen {mittel}")
    return {"mittel4_gegen_mittel8_stoss_dreieck": mittel}


def teil_fein(ns_aufloesung=(12800, 25600, 51200, 102400, 204800), ns_faecher=(12800, 25600, 51200, 102400)):
    ergebnis = {"faelle": {}}
    for fall, rl, rr, ns in (("aufloesung_120_30", 120.0, 30.0, ns_aufloesung), ("faecher_frei_60_20", 60.0, 20.0, ns_faecher)):
        e1 = M.l1_fehler(GRN, rl, rr, 12800, 0.9, 1)[0]
        e3 = M.l1_fehler(GRN, rl, rr, 12800, 0.9, 3)[0]
        fehler = []
        for n in ns:
            t0 = time.time()
            fehler.append(M.l1_fehler(GRN, rl, rr, n, 0.9, 1)[0])
            log(f"fein {fall} N={n}: L1 {fehler[-1]:.4e} ({time.time() - t0:.0f} s)")
        r = M.auswertung_ordnung(list(ns), fehler)
        r.update({"von": rl, "nach": rr, "lageprobe_relativ": abs(e1 - e3) / e3})
        ergebnis["faelle"][fall] = r
        log(f"fein {fall}: paarweise {[round(p, 3) for p in r['paarweise']]}")
    return ergebnis


def teil_cfl1(zellzahlen=(300, 400, 600, 800, 1200, 1600)):
    """Falle „C = 1 ist exakt“: freier Kontakt 20 -> 5, Dreieck, Ziel C = 1; ganzzahlig, wenn v_f T / dx ganzzahlig ist (hier N durch 3 teilbar)."""
    zeilen = []
    for n in zellzahlen:
        dx = M.GEBIET_KM / n
        l1, bilanz, c_wirklich = M.l1_fehler(TRI, 20.0, 5.0, n, 1.0, 4)
        schritte = K.zeitschritt(TRI, dx, M.ENDZEIT_H, 1.0)[0]
        ganz = abs(TRI.vf * M.ENDZEIT_H / dx - round(TRI.vf * M.ENDZEIT_H / dx)) < 1e-9
        zeilen.append({"zellen": n, "schritte": int(schritte), "c_wirklich": float(c_wirklich), "l1": float(l1), "ganzzahlig": bool(ganz), "bilanz": float(bilanz)})
        log(f"cfl1 N={n}: Schritte {schritte}, C {c_wirklich:.5f}, L1 {l1:.3e}, ganzzahlig {ganz}")
    return {"von": 20.0, "nach": 5.0, "zeilen": zeilen}


def teil_cfl(klein=False):
    paare = {k: M.zufallspaare(SEEDS[f"klasse_{k}"], k) for k in "FGAB"}
    ergebnis = {"schwelle": {}, "still_falsch": {}, "klassen": {}, "richtung": {}, "ausfall_5_20": {}}
    for vf, w in ((100.0, 20.0), (100.0, 100.0), (60.0, 100.0), (60.0, 150.0)):
        fd = K.dreieck(vf, w, 150.0)
        erste, n_erste, bis = M.schwelle_zufallstripel(fd, SEEDS["schwelle"], 40000)
        ergebnis["schwelle"][f"{vf:.0f}|{w:.0f}"] = {"vorhersage": K.cfl_schwelle(fd), "erste_verletzung": erste, "tripel_dort": n_erste, "verletzungen_bis_cstern": bis}
        log(f"schwelle vf={vf} w={w}: C* {K.cfl_schwelle(fd):.3f}, erste Verletzung {erste} ({n_erste} Tripel), bis C*: {bis}")
    for name, rl, rr in (("frei_absteigend_20_5", 20.0, 5.0), ("frei_aufsteigend_5_20", 5.0, 20.0), ("gestaut_100_60", 100.0, 60.0), ("aufloesung_105_7.5", 105.0, 7.5), ("aufbau_15_105", 15.0, 105.0)):
        for c in (0.5, 0.9, 1.0, 1.053, 1.25, 1.5, 2.0):
            r = M.still_falsch(rl, rr, c)
            r.pop("rho"), r.pop("exakt")
            r["bilanz"] = float(r["bilanz"])
            ergebnis["still_falsch"][f"{name}|{c}"] = r
    for k in "FGAB":
        for c in (1.0, 1.053, 1.25, 1.5):
            for s in (20, 40, 80, 160):
                r = M.divergenz(paare[k], c, s)
                r["urteil"] = M.urteil_klasse(r["anteil"])
                ergebnis["klassen"][f"{k}|{c}|{s}"] = r
        log(f"klasse {k}: {[(c, ergebnis['klassen'][f'{k}|{c}|160']['anteil']) for c in (1.0, 1.053, 1.25, 1.5)]}")
    for anzahl in (30, 60):
        ergebnis["richtung"][str(anzahl)] = M.richtung(SEEDS["richtung"], anzahl)
    log(f"richtung {ergebnis['richtung']}")
    for c in (1.25, 1.5, 2.0):
        for s in (40, 96, 160):
            r = M.divergenz([(5.0, 20.0)], c, s)
            ergebnis["ausfall_5_20"][f"{c}|{s}"] = r
    return ergebnis


def teil_front(klein=False):
    ergebnis = {"stoesse": {}, "engpass": {}, "dauertest": {}}
    for name, fd, seed in (("dreieck", TRI, SEEDS["stoesse_tri"]), ("greenshields", GRN, SEEDS["stoesse_grn"])):
        for n in (200, 800, 3200):
            ergebnis["stoesse"][f"{name}|{n}"] = M.abweichung_rh(fd, seed, n, 200)
            log(f"stoesse {name} N={n}: {ergebnis['stoesse'][f'{name}|{n}']}")
    for name, fd, seed in (("dreieck", TRI, SEEDS["engpass_tri"]), ("greenshields", GRN, SEEDS["engpass_grn"])):
        for n in (200, 800):
            ergebnis["engpass"][f"{name}|{n}"] = M.abweichung_engpass(fd, seed, n, 100)
            log(f"engpass {name} N={n}: {ergebnis['engpass'][f'{name}|{n}']}")
    ergebnis["dauertest"] = M.dauertest_erhaltung(SEEDS["dauertest"], 300, 300)
    log(f"dauertest {ergebnis['dauertest']}")
    return ergebnis


def teil_regel184(n_max=G.N_MAX_EINGEFROREN):
    ergebnis = {"n": {}}
    for n in range(3, n_max + 1):
        god, alle = G.abweichungen(n, G.godunov)
        dag1, _ = G.abweichungen(n, lambda c: G.daganzo(c, 1))
        dag_halb, _ = G.abweichungen(n, lambda c: G.daganzo(tuple(G.Fraction(x) for x in c), G.Fraction(1, 2)), referenz=G.godunov)
        ergebnis["n"][str(n)] = {"zustaende": alle, "godunov_weicht_ab": god, "daganzo_q_gleich_n_weicht_von_184_ab": dag1, "daganzo_q_halbe_weicht_vom_godunov_ab": dag_halb}
        log(f"regel184 n={n}: {ergebnis['n'][str(n)]}")
    return ergebnis


TEILE = {"konvergenz": teil_konvergenz, "fein": teil_fein, "lagen": teil_lagen, "cfl": teil_cfl, "cfl1": teil_cfl1, "front": teil_front, "regel184": teil_regel184}


def schreiben(name, daten):
    DATA.mkdir(exist_ok=True)
    pfad = DATA / f"ztm_{name}.json"
    pfad.write_text(json.dumps(daten, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    log(f"geschrieben: {pfad} ({pfad.stat().st_size} Bytes)")


# ------------------------------------------------------------------ Prüfung
def gleich(a, b, pfad, fehler, rel=1e-7):
    if isinstance(a, dict):
        for k in a:
            if k not in b:
                fehler.append(f"{pfad}/{k}: fehlt in der Datei")
            else:
                gleich(a[k], b[k], f"{pfad}/{k}", fehler, rel)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            fehler.append(f"{pfad}: Länge {len(a)} gegen {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                gleich(x, y, f"{pfad}[{i}]", fehler, rel)
    elif isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            if a is not b:
                fehler.append(f"{pfad}: {a} gegen {b}")
        elif not (np.isnan(a) and np.isnan(b)) and abs(a - b) > rel * max(abs(a), abs(b), 1e-300) and abs(a - b) > 1e-12:
            fehler.append(f"{pfad}: {a} gegen {b}")
    elif a != b:
        fehler.append(f"{pfad}: {a} gegen {b}")


def teilmenge(daten, schluessel_filter):
    return {k: v for k, v in daten.items() if schluessel_filter(k)}


def pruefen():
    fehler, geprueft = [], 0
    gespeichert = {n: json.loads((DATA / f"ztm_{n}.json").read_text(encoding="utf-8")) for n in TEILE}
    # konvergenz: nur N <= 1600 neu
    kl = [n for n in NS if n <= 1600]
    neu = {"faelle": {}}
    for name, fd, faelle in (("dreieck", TRI, FAELLE_TRI), ("greenshields", GRN, FAELLE_GRN)):
        for fall, rl, rr in faelle:
            r = M.konvergenz(fd, rl, rr, 0.9, kl, lagen)
            alt = gespeichert["konvergenz"]["faelle"][f"{name}|{fall}|0.9"]
            gleich(r["fehler"], alt["fehler"][: len(kl)], f"konvergenz/{name}/{fall}/fehler", fehler)
            geprueft += len(kl)
    # fein: die ersten zwei Zellzahlen der Auflösung
    alt = gespeichert["fein"]["faelle"]["aufloesung_120_30"]
    for n, e_alt in zip(alt["zellen"][:2], alt["fehler"][:2]):
        gleich(M.l1_fehler(GRN, 120.0, 30.0, n, 0.9, 1)[0], e_alt, f"fein/{n}", fehler)
        geprueft += 1
    # cfl und regel184 ganz (n <= 12), front: Dauertest und die kleinen Zellzahlen
    neu_cfl = teil_cfl()
    gleich(neu_cfl, gespeichert["cfl"], "cfl", fehler)
    geprueft += 1
    gleich(teil_lagen(), gespeichert["lagen"], "lagen", fehler)
    gleich(teil_cfl1(), gespeichert["cfl1"], "cfl1", fehler)
    geprueft += 1
    neu_r = teil_regel184(12)
    gleich(neu_r["n"], {k: v for k, v in gespeichert["regel184"]["n"].items() if int(k) <= 12}, "regel184", fehler)
    geprueft += len(neu_r["n"])
    for name, fd, seed in (("dreieck", TRI, SEEDS["stoesse_tri"]), ("greenshields", GRN, SEEDS["stoesse_grn"])):
        gleich(M.abweichung_rh(fd, seed, 200, 200), gespeichert["front"]["stoesse"][f"{name}|200"], f"front/stoesse/{name}/200", fehler)
        geprueft += 1
    gleich(M.dauertest_erhaltung(SEEDS["dauertest"], 300, 300), gespeichert["front"]["dauertest"], "front/dauertest", fehler)
    geprueft += 1
    for f in fehler:
        log(f"FEHLER {f}")
    log(f"GESAMT: {geprueft} Prüfungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--teil", choices=[*TEILE, "alle"])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        sys.exit(pruefen())
    if not a.teil:
        ap.error("--teil oder --check angeben")
    for name in (TEILE if a.teil == "alle" else [a.teil]):
        t0 = time.time()
        schreiben(name, TEILE[name]())
        log(f"Teil {name}: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
