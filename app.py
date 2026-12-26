"""Verkehrswellen und Zelltransmissionsmodell - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Eine Strecke, ein Fundamentaldiagramm, das Zelltransmissionsmodell (CTM, Godunov-Verfahren) gegen die exakte Lösung des Riemann-Problems.
Alle Daten sind erfunden. Aufbau nach DEMO-PLAYBOOK §2; Messreihen in data/, erzeugt von tools/ztm_make_tables.py.

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import ztm_constants as C
import ztm_ctm as K
import ztm_evaluation as E
import ztm_regel184 as G
from ztm_layout import dunkles_design, kopf_css
from ztm_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    sidebar_presets,
    sync_query_params,
)
from ztm_visualization import build_klassen, build_ordnung, build_profil, build_raumzeit, build_zeitschritt

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Verkehrswellen und Zelltransmissionsmodell – Sebastian Hanisch", layout="wide")

dez, sig = E.dez, E.sig


@st.cache_data(show_spinner=False)
def _welle(settings):
    return E.analyse_welle(settings)


@st.cache_data(show_spinner=False)
def _zeitschritt(vf, w, rho_l, rho_r, c, schritte):
    return E.analyse_zeitschritt(vf, w, rho_l, rho_r, c, schritte)


@st.cache_data(show_spinner=False)
def _engpass(q_in, q_b):
    return E.analyse_engpass(q_in, q_b)


@st.cache_data(show_spinner=False)
def _ring_zaehlung(n):
    return G.abweichungen(n, G.godunov)[0]


def _setze_engpass_fall():
    q_in, q_b = E.ENGPASS_PRESETS[st.session_state["e4_fall"]]
    st.session_state["e4_qin"], st.session_state["e4_qb"] = q_in, q_b


def _ziehe_engpass_fall():
    """Zufälliger Fall aus dem Zufalls-Seed, auf das Raster der Regler (50 Fz/h) gerundet und in deren Grenzen gehalten."""
    q_in, q_b = E.zufalls_engpass(st.session_state["e4_seed"])
    runde = lambda v, lo, hi: int(min(hi, max(lo, round(v / C.Q_STEP) * C.Q_STEP)))  # noqa: E731
    st.session_state["e4_qin"] = runde(q_in, C.Q_IN_MIN, C.Q_IN_MAX)
    st.session_state["e4_qb"] = runde(q_b, C.Q_B_MIN, C.Q_B_MAX)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in ztm_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🌊 Verkehrswellen und Zelltransmissionsmodell")
st.markdown(
    """
Auf einer Strecke bildet sich ein **Rückstau** und löst sich wieder auf: Das ist eine **Welle** der Verkehrsdichte. Das **Zelltransmissionsmodell** (englisch Cell Transmission Model, **CTM**) rechnet sie
zellenweise nach, und die **exakte Lösung** des zugehörigen Riemann-Problems (ein Sprung der Dichte) zeigt, wie gut. Gemessen wird: wie schnell die Front läuft, wie schnell der Fehler mit
feineren Zellen fällt (**Konvergenzordnung**, je Wellenart verschieden) und was bei einem zu großen Zeitschritt passiert (**CFL-Bedingung**). Ein Fachteil am Ende prüft durch Aufzählung aller Zustände,
dass die Regel 184 der Zellularautomaten die Daganzo-Form des CTM mit einer bestimmten Sendegrenze ist.

*Alle Zahlen sind Annahmen und erfundene Daten; das Anwendungsbeispiel ist eine einspurige Autobahnstrecke mit einem Engpass. Das ist ein Lehrmodell, keine Verkehrsplanung und keine Beratung.*

Weiter unten: **🎯 Ergebnis**, **❓ Drei Kernfragen**, **🔬 Experimente 1 bis 5**, **🚧 Wo die Annahmen enden**, **⚠️ Annahmen, Grenzen und bekannte Probleme** und
der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/stauwellen-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Stauende ist die Grenze zwischen freier Fahrt und dicht gedrängten Wagen. Kommen hinten mehr Wagen nach, als im Stau weiterfahren, wandert diese Grenze **gegen die Fahrtrichtung**, obwohl alle vorwärts fahren. Wie schnell, lässt sich abzählen. Die Demo zerlegt eine Straße in kurze Abschnitte, die Zellen. Jede gibt an die nächste höchstens so viele Fahrzeuge weiter, wie sie schicken und die nächste aufnehmen kann. Dieses Rechenverfahren heißt **Zelltransmissionsmodell**. Die Demo vergleicht sein Ergebnis mit der genauen Lösung: Wie weit liegt die Grenze daneben, und was bringen kürzere Zellen? Ist der Zeitschritt zu groß, kann die Rechnung falsch werden, ohne zu warnen. Alle Werte sind angenommen.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/stauwellen-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert das Zelltransmissionsmodell", expanded=True):
    st.markdown(
        r"""
1. **Fundamentaldiagramm.** Es legt fest, wie viele Fahrzeuge je Stunde (Fluss $q$) bei einer Dichte $\rho$ (Fahrzeuge je km) fließen können. Hier das **Dreieck**: freier Verkehr mit $v_f = 100$ km/h bis zur
   kritischen Dichte $\rho_c = 25$ Fz/km (Kapazität 2500 Fz/h), im Stau läuft eine Rückwärtswelle mit $w = 20$ km/h bis zur Staudichte $\rho_j = 150$ Fz/km; zum Vergleich **Greenshields**
   ($q = v_f \rho (1 - \rho / \rho_j)$, $\rho_c = 75$, Kapazität 3750 Fz/h). Beide Diagramme sind Annahmen.
2. **Senden und Empfangen.** Jede Zelle kann höchstens $S(\rho) = q(\min(\rho, \rho_c))$ Fahrzeuge nach vorn schicken, und die Zelle dahinter kann höchstens $R(\rho) = q(\max(\rho, \rho_c))$ aufnehmen. Der Fluss über den
   Zellrand ist das Kleinere von beidem, je Zelle zusätzlich höchstens die Kapazität eines Engpasses. Das ist das **Godunov-Verfahren** (CTM nach Daganzo).
3. **Bilanz.** Die Dichte einer Zelle ändert sich um (Zufluss minus Abfluss) $\cdot\, \Delta t / \Delta x$. Damit bleibt die Fahrzeugzahl in jedem Zeitschritt erhalten; die **CFL-Bedingung** $\Delta t \le \Delta x / \max(v_f, w)$ sorgt dafür, dass die Dichten in $[0, \rho_j]$ bleiben;
   die **CFL-Zahl** (Courant-Friedrichs-Lewy) ist $C = v_f \Delta t / \Delta x$.
4. **Wahrheit.** Ein Sprung zwischen zwei Dichten (**Riemann-Problem**) hat eine exakte Lösung: einen **Stoß** mit der Geschwindigkeit nach **Rankine-Hugoniot** $s = (q_R - q_L)/(\rho_R - \rho_L)$,
   einen **Fächer** oder, im Dreieck, nur Kontakte und ein Plateau bei $\rho_c$. Sie dient als Maßstab.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen. (Sie gilt für die Welle in der Seitenleiste.)")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Welle (Experiment 1 und 2)**")
    diagramm = st.radio("Fundamentaldiagramm", C.DIAGRAMME, key="diagramm_radio", help="Dreieck: v_f 100, w 20, ρ_j 150. Greenshields: v_f 100, ρ_j 150.")
    rho_l = st.slider("Dichte links vom Sprung ρ_L (Fz/km)", *bounds("rho_l_slider"), step=C.RHO_STEP, key="rho_l_slider", help="Zustand stromaufwärts (links) zur Zeit 0.")
    rho_r = st.slider("Dichte rechts vom Sprung ρ_R (Fz/km)", *bounds("rho_r_slider"), step=C.RHO_STEP, key="rho_r_slider", help="Zustand stromabwärts (rechts) zur Zeit 0. Die Fahrzeuge fahren nach rechts.")
    n = st.slider("Zellen N auf 24 km", *bounds("n_slider"), step=C.N_STEP, key="n_slider", help="Je mehr Zellen, desto feiner die Rechnung.")
    c = st.slider("CFL-Zahl C = v_f Δt / Δx", *bounds("c_slider"), step=C.C_STEP, key="c_slider", help="Bis 1 ist der Zeitschritt zulässig; über 1 zeigt Experiment 3, was geschieht.")

sync_query_params({"diagramm_radio": diagramm, "rho_l_slider": float(rho_l), "rho_r_slider": float(rho_r), "n_slider": int(n), "c_slider": float(c)})

settings = E.Settings(diagramm, float(rho_l), float(rho_r), int(n), float(c))
a = _welle(settings)

# --- Ergebnis (Experiment 1) --------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
st.subheader("🔬 Experiment 1: Eine Welle gegen die exakte Lösung")
st.caption(f"Strecke {dez(C.STRECKE_KM, 0)} km, Sprung bei {dez(C.SPRUNG_KM, 1)} km, Zustand nach {dez(C.ENDZEIT_H)} h; Welle: {E.WELLEN_NAMEN[a.art]}.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Front im CTM (km)", "–" if a.front_exakt is None else dez(a.front_ctm))
m2.metric("Front exakt (km)", "–" if a.front_exakt is None else dez(a.front_exakt))
m3.metric("Geschwindigkeit der Front (km/h)", "–" if a.s_rh is None else dez(a.s_rh), help="Rankine-Hugoniot für den Stoß, v_f oder −w für Kontakte.")
m4.metric("Fehler L1 (Fz)", dez(a.l1), help="Integral des Betrags der Differenz zwischen CTM und exakter Lösung, in Fahrzeugen.")
st.plotly_chart(build_profil(a), width="stretch", key="profil_chart")
st.caption("Rot: exakte Lösung der Riemann-Aufgabe, Grün: CTM (Zellmittel). Gestrichelt: kritische Dichte ρ_c.")
kind, text = E.verdict_welle(a)
getattr(st, kind)(text)

# --- Kernfragen ----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Drei Kernfragen")
st.caption("Die Antworten stammen aus den eingefrorenen Messreihen (data/, Zufalls-Seeds und Bedingungen in der README); gemessen in dieser Demo, an erfundenen Daten.")
for kind, text in E.kernfragen():
    getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Wie schnell wird es mit feineren Zellen besser?")
st.markdown(
    "Der Fehler gegen die exakte Lösung fällt mit der Zellzahl **je nach Wellenart verschieden schnell**. **Ordnung p** heißt: doppelt so viele Zellen verkleinern den Fehler auf das $2^{-p}$-fache. "
    "Gemessen wird die L1-Ordnung (Fehler in Fahrzeugen) über N = 200 bis 25 600, je Zellzahl gemittelt über vier Lagen der Sprungstelle (scharfe Stöße hängen an der Lage in der Zelle)."
)
schluessel = E.konvergenz_schluessel(0.9)
wahl = st.selectbox("Eingefrorene Reihe (C = 0,9)", schluessel, format_func=lambda k: E.KONV_NAMEN[k.rsplit("|", 1)[0]], key="e2_fall")
r2 = E.konvergenz_fall(wahl)
st.plotly_chart(build_ordnung(r2["zellen"], r2["fehler"]), width="stretch", key="ordnung_chart")
st.dataframe(
    {"Zellen N": r2["zellen"], "Fehler L1 (Fz)": [sig(v, 4) for v in r2["fehler"]], "Ordnung zur vorigen Zellzahl": ["–"] + [dez(p, 2) for p in r2["paarweise"]]},
    hide_index=True, width="stretch",
)
kind, text = E.verdict_ordnung(r2)
getattr(st, kind)(text)

st.markdown("**Feine Zellen: strebt der Greenshields-Fächer gegen Ordnung 1?** Eingefrorene Reihe bis N = 204 800 (eine Lage, je Verdopplung ein Lauf):")
for name, fall in E.tabelle("fein")["faelle"].items():
    urteil, mittel = E.fein_urteil(fall["paarweise"])
    st.markdown(
        f"* Greenshields {dez(fall['von'], 0)} → {dez(fall['nach'], 0)} Fz/km, N = {E.tsd(fall['zellen'][0])} bis {E.tsd(fall['zellen'][-1])}: Ordnung je Verdopplung "
        + ", ".join(dez(p, 3) for p in fall["paarweise"])
        + f"; Mittel der letzten zwei {dez(mittel, 3)} → **{urteil}** (Kriterium vorab: mindestens 0,92 „strebt gegen 1“, unter 0,88 „bleibt deutlich unter 1“)."
    )

with st.expander("Die Welle der Seitenleiste live nachmessen"):
    st.caption(f"N = 100 bis 6 400, je Zellzahl 4 Lagen; Rechenzeit wenige Sekunden. Es gilt die Welle aus der Seitenleiste: {settings.diagramm}, {dez(settings.rho_l, 1)} → {dez(settings.rho_r, 1)}, C = {dez(settings.c, 2)}.")
    if st.button("📏 Live nachmessen", key="e2_live_knopf"):
        with st.spinner("Rechne N = 100 bis 6 400 (wenige Sekunden) …"):
            st.session_state["e2_live"] = (settings, E.konvergenz_live(settings))
    gespeichert = st.session_state.get("e2_live")
    if gespeichert and gespeichert[0] == settings:
        kind, text = E.verdict_ordnung(gespeichert[1], lagen_text="4 Lagen")
        st.plotly_chart(build_ordnung(gespeichert[1]["zellen"], gespeichert[1]["fehler"]), width="stretch", key="ordnung_live_chart")
        getattr(st, kind)(text)
    elif gespeichert:
        st.info("Die Seitenleiste hat sich seit der letzten Messung geändert: bitte erneut nachmessen.")

st.markdown("**Falle: Bei C = 1 sieht freier Verkehr fehlerfrei aus.** Im Dreieck verschiebt das CTM bei C = 1 den Sprung genau um ganze Zellen, wenn $v_f T / \\Delta x$ ganzzahlig ist:")
cfl1 = E.tabelle("cfl1")
st.dataframe(
    {
        "Zellen N": [z["zellen"] for z in cfl1["zeilen"]],
        "Schritte bei C = 1": [z["schritte"] for z in cfl1["zeilen"]],
        "wirkliche CFL-Zahl": [dez(z["c_wirklich"], 4) for z in cfl1["zeilen"]],
        "Fehler L1 (Fz)": [sig(z["l1"], 3) for z in cfl1["zeilen"]],
        "ganzzahlig?": ["ja" if z["ganzzahlig"] else "nein" for z in cfl1["zeilen"]],
    },
    hide_index=True, width="stretch",
)
kind, text = E.verdict_cfl1(cfl1)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Zeitschritt zu groß")
st.markdown(
    "Die CFL-Bedingung $\\Delta t \\le \\Delta x / \\max(v_f, w)$ ist keine Formsache: Bei $C > C^*$ ($C^* = v_f / \\max(v_f, w)$) rechnet das CTM weiter, **ohne Fehlermeldung**. "
    "Es gibt zwei Gesichter: Die Dichten bleiben zulässig und die Front liegt trotzdem falsch (*still falsch*), oder die Dichten verlassen den Bereich 0 bis ρ_j (*ungültig*). "
    "Wie weit sie auslaufen, hängt an der **Schrittzahl**: darum gibt es hier keine Einzelzahl für das Ausmaß."
)
e1, e2, e3, e4 = st.columns(4)
dia3 = e1.selectbox("Diagramm", list(E.DIAGRAMME_EXP3), key="e3_diagramm")
welle3 = e2.selectbox("Welle", list(E.WELLEN_EXP3), key="e3_welle")
c3 = e3.slider("CFL-Zahl C", C.C3_MIN, C.C3_MAX, C.DEFAULT_C3, step=C.C3_STEP, key="e3_c")
s3 = e4.select_slider("Zeitschritte", options=C.SCHRITTE_WAHL, value=C.DEFAULT_SCHRITTE, key="e3_schritte")
vf3, w3 = E.DIAGRAMME_EXP3[dia3]
z3 = _zeitschritt(vf3, w3, *E.WELLEN_EXP3[welle3], float(c3), int(s3))
x1, x2, x3, x4 = st.columns(4)
x1.metric("kleinste Dichte (Fz/km)", sig(z3.kleinstes))
x2.metric("größte Dichte (Fz/km)", sig(z3.groesstes))
x3.metric("Zellen außerhalb [0, ρ_j]", f"{z3.ausserhalb} von {C.CFL_N}")
x4.metric("Bilanzfehler (relativ)", sig(z3.bilanzfehler, 2), help="Abweichung von Zufluss minus Abfluss gleich Bestandsänderung, geteilt durch die Anfangsmasse.")
st.plotly_chart(build_zeitschritt(z3), width="stretch", key="zeitschritt_chart")
kind, text = E.verdict_zeitschritt(z3)
getattr(st, kind)(text)

cfl = E.tabelle("cfl")
st.markdown("**Eingefroren: ab welchem C geht es schief?** Je 40 000 Zufallstripel (Dichten 0 und ρ_j je in 12 % der Ziehungen), kleinstes C im Raster 0,30 bis 1,30, bei dem eine Dichte den Bereich verlässt:")
zeilen = []
for schluessel, z in cfl["schwelle"].items():
    vf_s, w_s = schluessel.split("|")
    zeilen.append((vf_s, w_s, z))
st.dataframe(
    {
        "v_f (km/h)": [z[0] for z in zeilen],
        "w (km/h)": [z[1] for z in zeilen],
        "Vorhersage C* = v_f / max(v_f, w)": [dez(z[2]["vorhersage"], 2) for z in zeilen],
        "erste Verletzung bei C": [dez(z[2]["erste_verletzung"], 2) for z in zeilen],
        "Verletzungen bis C*": [z[2]["verletzungen_bis_cstern"] for z in zeilen],
    },
    hide_index=True, width="stretch",
)
st.caption("Die Form mit min statt max, Δx/Δt ≥ min(v_f, w), genügt nicht: Sie erlaubte für (100, 20) ein C bis 5, gemessen wird ab 1,01 verletzt.")
c_klasse = st.radio("Eingefroren: Anteil der Zufallspaare mit Dichten außerhalb [0, ρ_j], je 30 Paare und Klasse", (1.053, 1.25, 1.5), horizontal=True, key="e3_klassen_c", format_func=lambda v: f"C = {dez(v, 3)}")
klassen = {name: [cfl["klassen"][f"{k}|{c_klasse}|{s}"]["anteil"] for s in C.SCHRITTE_WAHL] for k, name in (("F", "frei–frei"), ("G", "gestaut–gestaut"), ("A", "Auflösung (links gestaut, rechts frei)"), ("B", "Aufbau (links frei, rechts gestaut)"))}
st.plotly_chart(build_klassen(klassen), width="stretch", key="klassen_chart")
kind, text = E.verdict_klassen(cfl, float(c_klasse))
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 4 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Rückstau am Engpass")
st.markdown(
    f"Ein Engpass bei km {dez(C.ENGPASS_ORT_KM, 0)} lässt höchstens seine **Kapazität** $Q_B$ durch. Kommt mehr an ($q_{{in}} > Q_B$), wächst ein Rückstau gegen die Fahrtrichtung, "
    f"dessen Front mit $s = (Q_B - q_{{in}})/(\\rho_q - \\rho_u)$ läuft ($\\rho_u$: freier Zustand vor dem Stau, $\\rho_q$: gestauter Zustand mit dem Fluss $Q_B$). Dreieck, N = {C.ENGPASS_N}, {dez(C.ENGPASS_ENDZEIT_H)} h."
)
if "e4_qin" not in st.session_state:
    st.session_state["e4_qin"], st.session_state["e4_qb"] = E.ENGPASS_PRESETS["Knapp über der Kapazität"]
f1, f2, f3 = st.columns([2, 2, 2])
f1.selectbox("Fall", list(E.ENGPASS_PRESETS), key="e4_fall", on_change=_setze_engpass_fall, help="Setzt Zufluss und Kapazität; die Regler bleiben danach frei.")
q_in = f2.slider("Zufluss q_in (Fz/h)", C.Q_IN_MIN, C.Q_IN_MAX, step=C.Q_STEP, key="e4_qin")
q_b = f3.slider("Kapazität des Engpasses Q_B (Fz/h)", C.Q_B_MIN, C.Q_B_MAX, step=C.Q_STEP, key="e4_qb")
g1, g2 = st.columns([2, 4])
g1.number_input("Zufalls-Seed", 0, C.ZUFALLS_SEED_MAX, C.DEFAULT_ZUFALLS_SEED, step=1, key="e4_seed")
g2.button("🎲 Zufälligen Engpassfall ziehen", key="e4_zufall", on_click=_ziehe_engpass_fall, help="Zufluss und Kapazität aus dem Zufalls-Seed (auf 50 Fz/h gerundet), wie die 100 Fälle der eingefrorenen Reihe.")
e = _engpass(float(q_in), float(q_b))
y1, y2, y3, y4 = st.columns(4)
y1.metric("Front im CTM (km/h)", "–" if e["steigung"] != e["steigung"] else dez(e["steigung"]))
y2.metric("Rankine-Hugoniot (km/h)", "–" if e["s_rh"] != e["s_rh"] else dez(e["s_rh"]))
y3.metric("Abfluss am Engpass (Fz/h)", dez(e["abfluss"], 0))
y4.metric("Länge des Rückstaus nach 0,5 h (km)", dez(e["rueckstau_km"]))
st.plotly_chart(build_raumzeit(e), width="stretch", key="raumzeit_chart")
kind, text = E.verdict_engpass(e, float(q_in), float(q_b))
getattr(st, kind)(text)
kind, text = E.verdict_front_gefroren(E.tabelle("front"))
st.caption(text)

st.markdown("---")

# --- Experiment 5 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5 (Fachteil): Zelle gleich Fahrzeug, Regel 184")
st.markdown(
    "Die **Regel 184** ist ein Zellularautomat für Verkehr: Jede Zelle ist leer (0) oder besetzt (1), ein Fahrzeug rückt vor, wenn die Zelle vor ihm frei ist. In der Daganzo-Form des CTM, "
    "$y_i = \\min(n_i, Q, N - n_{i+1})$ und $n_i' = n_i + y_{i-1} - y_i$, ist das genau dann Regel 184, wenn die Sendegrenze $Q$ mindestens so groß ist wie das Fassungsvermögen $N = 1$ je Zelle (bei 0/1-Zuständen wirkt jedes $Q \\ge 1$ gleich). "
    "Mit $Q = N/2$ ist es das Godunov-CTM zum Diagramm $q = \\min(\\rho, 1 - \\rho)$ (Kapazität 1/2) und liefert Bruchwerte. Das ist eine Aufzählung dieser Demo. Die Verwandtschaft ist beschrieben (Daganzo, „In Traffic Flow, Cellular Automata = Kinematic Waves“, Research Report UCB-ITS-RR-2004-5): Sein Automat CA(L) (so weit wie möglich vorrücken, höchstens θ Felder; für θ = 1 ist das die Bewegungsregel von Regel 184) stimmt bis auf etwa einen Stauabstand mit dem Kinematic-Wave-Modell mit Dreiecksdiagramm überein."
)
r1, r2c, r3 = st.columns([1, 2, 2])
n5 = r1.slider("Ringlänge n", C.RING_MIN, C.RING_MAX, C.DEFAULT_RING, key="e5_n")
zustand_name = r2c.selectbox("Zustand", list(E.RING_PRESETS), key="e5_zustand")
eigen = r3.text_input("Oder eigener Zustand (n Ziffern 0 und 1, Zelle 1 links)", key="e5_eigen", max_chars=C.RING_MAX)
zustand = E.RING_PRESETS[zustand_name](int(n5))
if eigen.strip():
    if len(eigen.strip()) == n5 and set(eigen.strip()) <= {"0", "1"}:
        zustand = tuple(int(ch) for ch in eigen.strip())
    else:
        st.warning(f"Der eigene Zustand braucht genau {n5} Ziffern aus 0 und 1; es gilt der gewählte Zustand „{zustand_name}“.")
spalten = G.vergleich_je_zustand(zustand)
st.markdown("Zustand vorher: **" + " ".join(str(v) for v in zustand) + "**")
st.dataframe(
    {
        "Rechenweg": list(spalten),
        "Zustand nach einem Schritt": [" ".join(str(v) for v in zeile) for zeile in spalten.values()],
        "gleich Regel 184?": ["–" if k == "Regel 184" else ("ja" if zeile == spalten["Regel 184"] else "nein") for k, zeile in spalten.items()],
    },
    hide_index=True, width="stretch",
)
abw = _ring_zaehlung(int(n5))
kind, text = E.verdict_regel184(int(n5), abw, 2 ** int(n5))
getattr(st, kind)(text)
reg = E.tabelle("regel184")["n"]
st.caption(
    f"Eingefroren, Aufzählung aller 2^n Zustände für n = 3 bis {max(int(k) for k in reg)}: Daganzo-Form mit Q = N gleich Regel 184 in jedem Zustand (Abweichungen: {sum(v['daganzo_q_gleich_n_weicht_von_184_ab'] for v in reg.values())}); "
    f"Daganzo-Form mit Q = N/2 gleich Godunov-CTM in jedem Zustand (Abweichungen: {sum(v['daganzo_q_halbe_weicht_vom_godunov_ab'] for v in reg.values())}); "
    f"Godunov-CTM weicht von Regel 184 ab in {', '.join(str(reg[k]['godunov_weicht_ab']) for k in ('3', '6', '10'))} Zuständen für n = 3, 6, 10."
)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Ein Fundamentaldiagramm, Dreieck oder Greenshields, eine Strecke** | Gemessen sind nur diese zwei Diagramme (kein Trapez), nur Riemann-Anfangswerte (keine Wechselwirkung mehrerer Wellen), keine Zufahrten, kein Spurwechsel. | kapazitaetsabfall-demo (Engpass und Kapazitätsabfall) |
| **Kapazität des Engpasses ist fest** | Ein Kapazitätsabfall nach dem Zusammenbruch des Verkehrs (in der Literatur diskutiert, hier nicht gemessen) fehlt im Modell: der Abfluss ist immer genau Q_B. | kapazitaetsabfall-demo |
| **Alle Fahrzeuge gleich, kein Fahrerverhalten** | Stau, der ohne Engpass nur aus dem Fahrzeugfolgen entsteht, kommt im Wellenmodell nicht vor. | stringstabilitaet-demo |
| **Zeitschritt ≤ Δx / max(v_f, w)** | Darüber rechnet das CTM ohne Meldung weiter: still falsch oder mit Dichten außerhalb [0, ρ_j] (Experiment 3). | – |
| **Eine Ordnung gilt je Wellenart** | „Ordnung 1“ gilt für den Stoß, nicht für die lineare Welle im Dreieck (½) und beim Greenshields-Fächer (unter 1, Grenzwert offen). | – |
| **Regel 184 gleich CTM** | Nur als Daganzo-Form mit Q = N; das Godunov-CTM mit Q = N/2 liefert Bruchwerte. | nagel-schreckenberg-demo (Zellularautomaten) |
"""
)

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        """
**Annahmen.** Alle Zahlen (v_f, w, ρ_j, Strecke, Zeiten, Zuflüsse) sind erfundene Annahmen eines Lehrmodells. Einspurig gerechnet; mehrspurig würde man Dichte und Kapazität mit der Spurzahl multiplizieren.
Die Wellengeschwindigkeit −20 km/h ist das w des Dreiecks, kein Messwert über echte Straßen.

**Grenzen.** Die Konvergenzordnungen gelten für diese Strecke (24 km), Endzeit 0,08 h, CFL-Zahl 0,9 und je Wellenart für die gemessenen Zustandspaare. Die Klassentabelle zum zu großen Zeitschritt beruht auf je 30
Zufallspaaren; ihre Anteile schwanken mit der Stichprobe. Warum die Klassen gestaut–gestaut und Auflösung zulässig bleiben, frei–frei meist (73 bis 87 %) nicht und Aufbau teilweise (3 bis 23 %), ist nicht untersucht. Die Zeitschrittbedingung
C ≤ v_f / max(v_f, w) ergibt sich aus zwei Schranken (📐-Expander) und ist an Zufallstripeln nachgemessen. Gegen Messdaten ist nichts geprüft.

**Bekannte Probleme.** Die „Live nachmessen“-Messung in Experiment 2 braucht einige Sekunden und läuft deshalb erst auf Knopfdruck.
        """
    )

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/stauwellen-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein Fundamentaldiagramm $q(\rho)$ und die Dichten zu Beginn. Gesucht sind die Dichten zu einem späteren Zeitpunkt und die Antwort, wie gut das Zelltransmissionsmodell sie trifft.

| Symbol | Bedeutung |
|---|---|
| $\rho$ | Dichte: Fahrzeuge je Kilometer |
| $\rho_j$, $\rho_c$ | Staudichte (nichts fließt) und kritische Dichte (am meisten fließt) |
| $q(\rho)$, $Q$ | Fluss in Fahrzeugen je Stunde; größter Fluss (Kapazität) |
| $v_f$, $w$ | Geschwindigkeit im freien Verkehr; Tempo, mit dem Änderungen im Stau rückwärts laufen |
| $\Delta x$, $\Delta t$ | Länge einer Zelle, Dauer eines Zeitschritts |
| $C$ | CFL-Zahl: wie viele Zellen ein freies Fahrzeug je Schritt schafft |
| $S$, $R$ | größter Fluss, den eine Zelle abgeben bzw. aufnehmen kann |
| $s$ | Geschwindigkeit einer Grenze; negativ heißt gegen die Fahrtrichtung |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/stauwellen-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind ein Fundamentaldiagramm $q(\rho)$ und Anfangsdichten, gesucht ist die Dichte $\rho(x, t)$ der Erhaltungsgleichung $\partial_t \rho + \partial_x q(\rho) = 0$ (LWR-Modell, Lighthill-Whitham-Richards), und
wie gut das CTM sie nachbildet.

| Symbol | Bedeutung |
|---|---|
| $\rho$ | Dichte in Fz/km; $\rho_j$ Staudichte (150), $\rho_c$ kritische Dichte |
| $q(\rho)$ | Fluss in Fz/h; Kapazität $Q = q(\rho_c)$ |
| $v_f$, $w$ | Geschwindigkeit im freien Verkehr, Rückwärtswelle im Stau (km/h) |
| $\Delta x$, $\Delta t$ | Zellenlänge (km), Zeitschritt (h) |
| $C$ | CFL-Zahl $v_f \Delta t / \Delta x$ |
| $S$, $R$ | Senden und Empfangen einer Zelle |
| $Q_B$, $q_{in}$ | Kapazität des Engpasses, Zufluss |
| $s$ | Geschwindigkeit einer Front (negativ: gegen die Fahrtrichtung) |

**Fundamentaldiagramme.**

$$q_{\triangle}(\rho) = \min\bigl(v_f\,\rho,\; w\,(\rho_j - \rho)\bigr), \qquad \rho_c = \frac{w\,\rho_j}{v_f + w}$$

$$q_{G}(\rho) = v_f\,\rho\,\Bigl(1 - \frac{\rho}{\rho_j}\Bigr), \qquad \rho_c = \frac{\rho_j}{2}$$

**CTM (Godunov).** Mit $S(\rho) = q(\min(\rho, \rho_c))$ und $R(\rho) = q(\max(\rho, \rho_c))$:

$$F_{i+1/2} = \min\bigl(S(\rho_i),\, R(\rho_{i+1})\bigr), \qquad \rho_i^{k+1} = \rho_i^{k} - \frac{\Delta t}{\Delta x}\,\bigl(F_{i+1/2} - F_{i-1/2}\bigr)$$

**Exakte Lösung des Riemann-Problems** ($\rho_L$ links, $\rho_R$ rechts vom Sprung). Für $\rho_L < \rho_R$ ein Sprung (ein Stoß, im Dreieck auf demselben Ast ein Kontakt) mit der Rankine-Hugoniot-Geschwindigkeit

$$s = \frac{q(\rho_R) - q(\rho_L)}{\rho_R - \rho_L}.$$

Für $\rho_L > \rho_R$ ein Fächer: bei Greenshields $\rho(\xi) = \tfrac{\rho_j}{2}\bigl(1 - \xi / v_f\bigr)$ zwischen $\xi = v_f(1 - 2\rho_L/\rho_j)$ und $\xi = v_f(1 - 2\rho_R/\rho_j)$ mit $\xi = (x - x_0)/t$;
im Dreieck nur Kontakte mit $v_f$ oder $-w$ und das Plateau $\rho_c$.

**Zeitschrittbedingung.** Dichten bleiben in $[0, \rho_j]$ für

$$C \le C^{*} = \frac{v_f}{\max(v_f,\, w)}.$$

Begründung: Aus einer Zelle fließt höchstens $S(\rho_i) \le v_f\,\rho_i$ ab, und es fließt höchstens $R(\rho_i) \le w\,(\rho_j - \rho_i)$ zu (Greenshields: $w = v_f$). Daraus ergibt sich für die neue Dichte
$\rho_i' \ge (1 - C)\,\rho_i \ge 0$ und $\rho_j - \rho_i' \ge (1 - C\,w/v_f)\,(\rho_j - \rho_i) \ge 0$. Darüber gibt es Zustände, die den Bereich verlassen: für $C > 1$ eine schwach belegte Zelle zwischen zwei leeren,
für $C > v_f/w$ eine fast volle Zelle zwischen zwei vollen.

**Fehler und Ordnung.** $E(N) = \int |\rho_{CTM} - \rho_{exakt}|\,dx$ in Fahrzeugen; die Ordnung $p$ ist die Steigung von $\log E$ über $\log \Delta x$, und $E(2N)/E(N) \approx 2^{-p}$.

**Engpass.** Mit der Kapazitätsgrenze $Q_B$ in einer Zelle und dem Zufluss $q_{in} > Q_B$ entsteht ein Rückstau, dessen Front mit

$$s = \frac{Q_B - q_{in}}{\rho_q - \rho_u}$$

läuft ($\rho_u$: freier Zustand mit Fluss $q_{in}$, $\rho_q$: gestauter Zustand mit Fluss $Q_B$).

**Regel 184 und Daganzo-Form.** Mit Fassungsvermögen $N$ und Sendegrenze $Q$ je Zelle:

$$y_i = \min\bigl(n_i,\; Q,\; N - n_{i+1}\bigr), \qquad n_i' = n_i + y_{i-1} - y_i.$$

Für $N = Q = 1$ und $n_i \in \{0, 1\}$ ist das Regel 184; für $N = 1$, $Q = 1/2$ das Godunov-CTM zum Diagramm $\min(\rho, 1 - \rho)$.

**Literatur.** Das CTM stammt von Daganzo: „The Cell Transmission Model. Part I“, PATH Research Report UCB-ITS-PRR-93-7 (1993). Dort ist die Zellenlänge die Strecke, die ein Fahrzeug bei freier Fahrt in einem Zeitschritt zurücklegt (C = 1); im allgemeinen Fall
(Abschnitt 6, Rückwärtswelle w ≤ v_f) fließt y = min{n, Q, (w/v_f)(N − n)} über den Zellrand. Das LWR-Modell geht auf Lighthill und Whitham (1955) und Richards (1956) zurück; als Lösungsweg dafür dient das Godunov-Verfahren (unter anderem Lebacque 1995).
Beides ist zitiert nach Helbing, „Traffic and related self-driven many-particle systems“ (arXiv cond-mat/0012229). „Regel 184 = Daganzo-Form mit Q = N“ ist eine eigene Aufzählung dieser Demo; zur Verwandtschaft mit dem Kinematic-Wave-Modell Daganzo,
„In Traffic Flow, Cellular Automata = Kinematic Waves“, UCB-ITS-RR-2004-5.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
