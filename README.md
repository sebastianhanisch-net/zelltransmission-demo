# Verkehrswellen und Zelltransmissionsmodell – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-zelltransmission-demo.streamlit.app/)**

Erstes Stück der Linie **Verkehrsfluss** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Vehikel ist das **Zelltransmissionsmodell** (englisch Cell Transmission Model, CTM; hier das Godunov-Verfahren für das LWR-Verkehrsmodell), Aufgabe: eine Dichtewelle auf einer einspurigen Strecke nachrechnen und gegen die **exakte Lösung** des Riemann-Problems (ein Dichtesprung) messen. Alle Zahlen sind Annahmen und erfundene Daten eines Lehrmodells, keine Verkehrsplanung und keine Beratung. Verwandt in derselben Linie sind kapazitaetsabfall-demo, auffahrt-dosierung-demo, stringstabilitaet-demo und nagel-schreckenberg-demo; sie sind hier nur benannt, nicht verlinkt.

## Warum dieses Problem

Ein Rückstau ist eine Welle der Dichte, und das CTM rechnet sie zellenweise nach. Ob und wie gut das gelingt, hängt an drei Dingen, die hier einzeln gemessen werden: ob die Fahrzeugzahl erhalten bleibt und die Front richtig läuft, wie schnell der Fehler mit feineren Zellen fällt (je Wellenart verschieden), und was bei einem zu großen Zeitschritt geschieht (keine Fehlermeldung, aber zwei verschiedene Arten von Falschheit).

## Kernfrage

**Wie weit kann man dem CTM bei Verkehrswellen trauen?** Die App beantwortet drei Teilfragen, jede mit ihren Bedingungen im selben Satz: (1) Erhaltung und Front, (2) Ordnung je Wellenart, (3) Zeitschritt zu groß. Dazu fünf Experimente: eine Welle gegen die exakte Lösung, Konvergenz, Zeitschritt zu groß, Rückstau am Engpass, und als Fachteil die Frage, in welchem Sinn die Regel 184 der Zellularautomaten das CTM ist.

## Modell

* **Einheiten:** km, h, Fz/km (Dichte ρ), Fz/h (Fluss q), km/h. Einspurig gerechnet.
* **Fundamentaldiagramme** (Annahmen): **Dreieck** mit v_f = 100 km/h, w = 20 km/h, ρ_j = 150 Fz/km, also ρ_c = 25 Fz/km und Kapazität 2500 Fz/h; **Greenshields** mit v_f = 100 km/h, ρ_j = 150 Fz/km, ρ_c = 75 Fz/km und Kapazität 3750 Fz/h. Die Kapazitäten der beiden Diagramme sind nicht vergleichbar, weil beide Annahmen sind.
* **Verfahren:** je Zelle Senden S(ρ) = q(min(ρ, ρ_c)) und Empfangen R(ρ) = q(max(ρ, ρ_c)); der Fluss über einen Zellrand ist das Kleinere von Senden der Zelle davor und Empfangen der Zelle dahinter, bei einem Engpass zusätzlich höchstens seine Kapazität Q_B. Die Dichte ändert sich um (Zufluss minus Abfluss)·Δt/Δx. **CFL-Zahl** C = v_f·Δt/Δx.
* **Exakte Lösung:** Rankine-Hugoniot-Stoß, Fächer (Greenshields) oder Kontakte mit einem Plateau bei ρ_c (Dreieck), im Modul `ztm_riemann.py`, unabhängig vom Verfahren geschrieben.
* **Aufbau der Messungen:** Experiment 1 und 2: 24 km, Sprung bei 12,321 km, Endzeit 0,08 h, Fehler L1 = ∫|ρ_CTM − ρ_exakt| dx in Fahrzeugen. Experiment 3: 400 Zellen auf 20 km, Sprung bei 8,642 km; die Tabelle „Zwei Gesichter“ rechnet bis zur festen Endzeit 0,06 h (die Schrittzahl ergibt sich aus C), die Klassentabelle und die Regler der App mit fester Schrittzahl (Δt = C·Δx/v_f). Experiment 4: 20 km, Engpass bei 15 km, 800 Zellen, 0,5 h. Experiment 5: Ring aus n Zellen.
* Formeln und Symbole stehen im 📐-Expander der App.

## Methodik

* **Erhaltung und Front:** 300 Läufe mit zufälligen Profilen (60 bis 159 Zellen), zwei Engpässen, festen Rändern und C zwischen 0,3 und 1 im Wechsel für beide Diagramme; je Lauf der Bilanzfehler und die Zahl der Zellen außerhalb [0, ρ_j]. Front: 200 zufällige Sprünge ρ_L < ρ_R je Diagramm (im Dreieck sind 165 davon Kontakte, keine Stöße), Steigung der Lage des halben Pegels über die zweite Hälfte der Zeit gegen Rankine-Hugoniot; Vergleichsmaß Δx/(T/2), eine Zelle je halbe Laufzeit (keine Grenze der Messgenauigkeit: die Lage wird zwischen den Zellmitten interpoliert).
* **Ordnung:** Ausgleichsgerade von log(Fehler) über log(Δx) für N = 200 bis 25 600, je Zellzahl Mittel über vier Lagen der Sprungstelle (zwei ab N = 12 800). Bänder vorab: Stoß 0,90 bis 1,10, Greenshields-Fächer 0,70 bis 0,95, lineare Welle im Dreieck 0,40 bis 0,60.
* **Fächer bei feinen Zellen:** eine Lage, N = 12 800 bis 204 800; Kriterium vorab: letzte zwei Ordnungen je Verdopplung im Mittel mindestens 0,92 „strebt gegen 1“, unter 0,88 „bleibt deutlich unter 1“, dazwischen „offen“.
* **Zeitschritt:** (a) 40 000 Zufallstripel, Dichten 0 und ρ_j je in 12 % der Ziehungen, kleinstes C im Raster (Schritt 0,01) mit einer Dichte außerhalb [0, ρ_j]; (b) vier Klassen von Zustandspaaren (frei–frei, gestaut–gestaut, Auflösung, Aufbau) mit je 30 Zufallspaaren, 20 bis 160 Schritte, Kriterium vorab: ab 90 % der Paare außerhalb „divergiert“, bis 10 % „bleibt zulässig“, dazwischen „gemischt“.
* **Regel 184:** Aufzählung aller 2^n Zustände (n = 3 bis 14), die Ergebnisse werden als Brüche (`fractions`) verglichen (die Werte des CTM sind Halbe, Viertel und so weiter und in doppelter Genauigkeit exakt); die App zählt für den gewählten Ring bis n = 10 live.
* **Zufalls-Seeds** sind getrennt von allen anderen Demos gewählt (`tools/ztm_make_tables.py`, Kopf der Datei); nichts wurde abgestimmt, N, C und Schrittzahlen sind Messreihen.

## Befunde (gemessen, keine Behauptungen)

Alle Tabellen sind aus `data/ztm_*.json` erzeugt (`tools/ztm_readme_tables.py`); `tests/test_claims.py` baut jede Zeile neu und sucht sie hier. Einheiten: Ordnung dimensionslos, Fehler in Fahrzeugen (Fz), Geschwindigkeit in km/h.

### 1. Erhaltung und Front

Mit einem Fundamentaldiagramm (Dreieck oder Greenshields) und C ≤ 1 blieb die Fahrzeugzahl erhalten: In 300 Läufen mit Zufallsprofilen (nicht Riemann-Anfangswerten), zwei Engpässen und festen Rändern war der relative Bilanzfehler höchstens 6,9e-15, und nach 300 Schritten lag keine Zelle außerhalb von [0, ρ_j] (C zwischen 0,3 und 1).

Die Front lief mit der Rankine-Hugoniot-Geschwindigkeit; die größte Abweichung liegt in jeder Zeile unter dem Vergleichsmaß Δx/(T/2) (200 zufällige Sprünge ρ_L < ρ_R je Diagramm, C = 0,9, 24 km, 0,08 h):

| Diagramm | N | größte Abweichung (km/h) | mittlere (km/h) | Vergleichsmaß dx/(T/2) (km/h) |
|---|---|---|---|---|
| Dreieck | 200 | 0,607 | 0,030 | 3,000 |
| Dreieck | 800 | 0,195 | 0,004 | 0,750 |
| Dreieck | 3200 | 0,070 | 0,001 | 0,188 |
| Greenshields | 200 | 0,499 | 0,039 | 3,000 |
| Greenshields | 800 | 0,145 | 0,007 | 0,750 |
| Greenshields | 3200 | 0,033 | 0,002 | 0,188 |

Am Engpass (Dreieck und Greenshields, je 100 zufällige Fälle mit Q_B zwischen 0,5 und 0,95 der Kapazität, Zufluss mindestens 3 % über Q_B) lief die Rückstaufront mit s = (Q_B − q_in)/(ρ_q − ρ_u). Der Abfluss war Q_B; das gibt die Kappung der Engpasszelle vor (größte relative Abweichung 0 in allen Fällen):

| Diagramm | N | größte Abweichung der Rückstaufront (km/h) | mittlere (km/h) | größte relative Abweichung des Abflusses von Q_B |
|---|---|---|---|---|
| Dreieck | 200 | 0,182 | 0,018 | 0 |
| Dreieck | 800 | 0,099 | 0,003 | 0 |
| Greenshields | 200 | 0,040 | 0,005 | 0 |
| Greenshields | 800 | 0,016 | 0,002 | 0 |

Im Dreieck liegt der Stau-Ast bei w = 20 km/h: Der Rückstau des Standardfalls 15 → 105 wächst mit −6,67 km/h gegen die Fahrtrichtung. Das ist eine Eigenschaft des Dreiecks mit diesem w, kein Messwert über echte Straßen.

### 2. Ordnung je Wellenart

Der Fehler fiel je nach Welle verschieden schnell (C = 0,9, N = 200 bis 25 600, Mittel über vier Lagen, zwei ab N = 12 800):

| Welle (C = 0,9, N = 200 bis 25 600) | Wellenart | Ordnung | Band | im Band? |
|---|---|---|---|---|
| Dreieck, Stoß (Rückstau-Aufbau) 15 → 105 | Stoß | 1,00 | 0,90 bis 1,10 | ja |
| Dreieck, lineare Welle im freien Verkehr 20 → 5 | lineare Welle (Kontakt) | 0,48 | 0,40 bis 0,60 | ja |
| Dreieck, lineare Welle im Stau 100 → 60 | lineare Welle (Kontakt) | 0,48 | 0,40 bis 0,60 | ja |
| Dreieck, Auflösung des Rückstaus 105 → 15 | Auflösung mit Plateau (zwei Kontakte) | 0,48 | 0,40 bis 0,60 | ja |
| Dreieck, lineare Welle (beide Zustände im Stau, aufsteigend) 60 → 120 | lineare Welle (Kontakt) | 0,48 | 0,40 bis 0,60 | ja |
| Greenshields, Stoß 60 → 130 | Stoß | 1,02 | 0,90 bis 1,10 | ja |
| Greenshields, Fächer im freien Verkehr 60 → 20 | Fächer | 0,82 | 0,70 bis 0,95 | ja |
| Greenshields, Fächer im Stau 130 → 90 | Fächer | 0,82 | 0,70 bis 0,95 | ja |
| Greenshields, Auflösung des Rückstaus 120 → 30 | Fächer | 0,81 | 0,70 bis 0,95 | ja |
| Greenshields, starke Auflösung 140 → 10 | Fächer | 0,84 | 0,70 bis 0,95 | ja |

Im Dreieck ist nur 15 → 105 ein Stoß; alle anderen gemessenen Wellen bestehen aus Kontakten (lineare Advektion, auch die Auflösung 105 → 15 mit Plateau) und haben gemessen die Ordnung 0,48 (theoretisch ½). „Ordnung 1“ gilt also für den Stoß, nicht für alle Wellen. Bei C = 0,5 (N = 200 bis 6 400) ändert sich die Ordnung kaum:

| Welle (N = 200 bis 6 400) | Ordnung bei C = 0,5 | Ordnung bei C = 0,9 (gleiches N-Fenster) |
|---|---|---|
| Dreieck, Stoß (Rückstau-Aufbau) 15 → 105 | 0,98 | 0,97 |
| Greenshields, Auflösung des Rückstaus 120 → 30 | 0,78 | 0,79 |
| Greenshields, Stoß 60 → 130 | 1,01 | 1,01 |

Ob die Ordnung des Greenshields-Fächers bei feinen Zellen gegen 1 strebt, bleibt nach dem vorab festgelegten Kriterium offen (eine Lage, C = 0,9):

| Fächer (Greenshields, C = 0,9, eine Lage) | N | Ordnung je Verdopplung | Mittel der letzten zwei | Urteil nach dem Kriterium |
|---|---|---|---|---|
| Auflösung 120 → 30 | 12 800 bis 204 800 | 0,91 / 0,83 / 0,92 / 0,86 | 0,89 | offen |
| Fächer im freien Verkehr 60 → 20 | 12 800 bis 102 400 | 0,86 / 0,89 / 0,88 | 0,89 | offen |

Die Ordnung je Verdopplung wechselt bei einer Lage zwischen größeren und kleineren Werten (Lage der Sprungstelle in der Zelle); darum zählt für die Aussage die Gerade und für den Fächer das Mittel der letzten zwei.

**Die Lage der Sprungstelle zählt.** Der L1-Fehler einer einzelnen Lage streut bei scharfen Stößen stark, deshalb wird über mehrere Lagen gemittelt (Stoß 15 → 105, Dreieck, C = 0,9):

| N | Fehler einer einzelnen Lage: Spannweite über 8 Lagen, relativ zum Mittel | Mittel über 4 Lagen weicht vom Mittel über 8 Lagen ab |
|---|---|---|
| 200 | 168 % | 3,0 % |
| 800 | 215 % | 1,6 % |
| 3200 | 219 % | 2,5 % |

### 3. Zeitschritt zu groß

**Schwelle.** Dichten blieben in [0, ρ_j] bis C* = v_f / max(v_f, w); das erste C mit einer Verletzung im Raster ist der nächste Rasterpunkt darüber (40 000 Zufallstripel je C, Dreieck mit den angegebenen v_f und w):

| v_f, w (km/h) | C* = v_f / max(v_f, w) | erstes C mit Verletzung (Raster 0,01) | Tripel mit Verletzung dort | Verletzungen bei C ≤ C* |
|---|---|---|---|---|
| 100, 100 | 1,00 | 1,01 | 2675 | 0 |
| 100, 20 | 1,00 | 1,01 | 352 | 0 |
| 60, 100 | 0,60 | 0,61 | 923 | 0 |
| 60, 150 | 0,40 | 0,41 | 670 | 0 |

Die Form mit min statt max, Δx/Δt ≥ min(v_f, w), genügt nicht: Sie erlaubte für (100, 20) ein C bis 5, gemessen wird ab 1,01 verletzt; für w > v_f ergibt max(v_f, w) die gemessene Schwelle. Dass C ≤ C* genügt, ergibt sich aus zwei Schranken: Aus einer Zelle fließt höchstens v_f ρ ab, und es fließt höchstens w (ρ_j − ρ) zu (Greenshields: w = v_f). Dass darüber der Bereich verlassen wird, zeigen zwei Tripel: leer, schwach belegt, leer für C > 1 und voll, fast voll, voll für C > v_f/w. Daganzo wählt in seinem Bericht von 1993 (Literatur unten) Zellenlänge = v_f · Δt, also C = 1, bei w ≤ v_f.

**Zwei Gesichter bei C > 1.** Dreieck, 400 Zellen auf 20 km, feste Endzeit 0,06 h (die Schrittzahl ergibt sich aus C):

| Welle (Dreieck, N = 400) | C | Front im CTM (km) | Front exakt (km) | Zellen außerhalb [0, ρ_j] | L1 (Fz) |
|---|---|---|---|---|---|
| Auflösung 105 → 7,5 (Dreieck) | 1,0 | 14,65 | 14,65 | 0 | 13,5 |
| Auflösung 105 → 7,5 (Dreieck) | 1,5 | 12,66 | 14,65 | 0 | 81,3 |
| freier Verkehr 20 → 5 | 1,0 | 14,65 | 14,65 | 0 | 2,74e-12 |
| freier Verkehr 20 → 5 | 1,5 | 11,89 | 14,65 | 63 | 7,09e+09 |
| freier Verkehr 5 → 20 | 1,0 | 14,65 | 14,65 | 0 | 2,15e-12 |
| freier Verkehr 5 → 20 | 1,5 | 8,04 | 14,65 | 91 | 1,54e+14 |
| gestaut 100 → 60 | 1,0 | 7,45 | 7,45 | 0 | 6,67 |
| gestaut 100 → 60 | 1,5 | 7,45 | 7,45 | 0 | 6,22 |
| Aufbau 15 → 105 | 1,0 | 8,24 | 8,25 | 0 | 0,622 |
| Aufbau 15 → 105 | 1,5 | 8,24 | 8,25 | 0 | 0,551 |

In der Auflösung 105 → 7,5 bleiben die Dichten bei C = 1,5 zulässig, aber die Front liegt rund 2 km zu weit hinten: still falsch, ohne Meldung. In den Fällen im freien Ast verlassen die Dichten den Bereich. Welche Fälle zulässig bleiben und welche nicht, ist an diesen fünf Wellen gemessen; die Ursache ist nicht untersucht. Je 30 Zufallspaare je Klasse, Anteil der Paare mit einer Zelle außerhalb [0, ρ_j] nach 160 Schritten:

| Klasse (30 Zufallspaare, 160 Schritte) | C = 1,000 | C = 1,053 | C = 1,250 | C = 1,500 |
|---|---|---|---|---|
| frei–frei | 0 % (bleibt zulässig) | 73 % (gemischt) | 83 % (gemischt) | 87 % (gemischt) |
| gestaut–gestaut | 0 % (bleibt zulässig) | 0 % (bleibt zulässig) | 0 % (bleibt zulässig) | 0 % (bleibt zulässig) |
| Auflösung (links gestaut, rechts frei) | 0 % (bleibt zulässig) | 0 % (bleibt zulässig) | 0 % (bleibt zulässig) | 0 % (bleibt zulässig) |
| Aufbau (links frei, rechts gestaut) | 0 % (bleibt zulässig) | 3 % (bleibt zulässig) | 10 % (bleibt zulässig) | 23 % (gemischt) |

**Das Ausmaß hat keine Einzelzahl:** es wächst mit der Schrittzahl um Größenordnungen (Dreieck, 30 frei–frei-Paare, C = 1,25, Median der kleinsten Dichte, Fz/km):

| Schritte | 20 | 40 | 80 | 160 |
|---|---|---|---|---|
| Median der kleinsten Dichte, frei–frei, C = 1,25 (Fz/km) | -53 | -4,9e+03 | -3,7e+07 | -2,1e+15 |

Die Fahrzeugzahl ist in diesen Läufen nicht mehr verlässlich (Bilanzfehler wachsen mit den Zahlen). Die Richtung zählt: bei C = 1,25 und 160 Schritten verlassen in 60 Paaren des freien Verkehrs, links kleiner als rechts, 100 % den Bereich, links größer als rechts 67 %; bei 30 Paaren sind es 100 % und 67 %. Warum, ist nicht untersucht.

**Falle „bei C = 1 exakt“.** Im Dreieck verschiebt das CTM bei C = 1 einen Sprung im freien Verkehr exakt (Fehler auf Rundung), aber nur wenn v_f·T/Δx ganzzahlig ist; sonst liegt die wirkliche CFL-Zahl wegen der ganzen Schrittzahl neben 1 und der Fehler ist spürbar (Kontakt 20 → 5):

| Zellen N | Schritte | wirkliche CFL-Zahl | L1 (Fz) | v_f T / Δx ganzzahlig? |
|---|---|---|---|---|
| 300 | 100 | 1,0000 | 2,5e-12 | ja |
| 400 | 133 | 1,0025 | 0,4 | nein |
| 600 | 200 | 1,0000 | 5,8e-12 | ja |
| 800 | 267 | 0,9988 | 0,13 | nein |
| 1200 | 400 | 1,0000 | 7,4e-12 | ja |
| 1600 | 533 | 1,0006 | 0,1 | nein |

### 4. Regel 184 und CTM

Regel 184 (gegen die Wolfram-Tabelle 10111000 geprüft) ist die **Daganzo-Form** y_i = min(n_i, Q, N − n_{i+1}), n_i' = n_i + y_{i−1} − y_i mit Fassungsvermögen N = 1 und Sendegrenze Q = 1: in allen 2^n Zuständen, n = 3 bis 14. Dieselbe Form mit Q = N/2 ist in allen gezählten Zuständen das Godunov-CTM zum Diagramm min(ρ, 1 − ρ); es weicht von Regel 184 ab, indem es Bruchwerte statt 0/1 liefert (ein einzelnes Fahrzeug wird zu (½, ½)), nur „leer“ und „voll“ stimmen überein. „Regel 184 ist das CTM“ gilt also nur als Daganzo-Form mit Q = N. Das ist eine Aufzählung dieser Demo. Die Verwandtschaft ist beschrieben (Daganzo, UCB-ITS-RR-2004-5): Sein Automat CA(L) (so weit wie möglich vorrücken, höchstens θ Felder; für θ = 1 ist das die Bewegungsregel von Regel 184) stimmt bis auf etwa einen Stauabstand mit dem Kinematic-Wave-Modell mit Dreiecksdiagramm überein.

| Ring n | Zustände 2^n | Godunov-CTM weicht von Regel 184 ab | Daganzo-Form Q = N weicht von Regel 184 ab | Daganzo-Form Q = N/2 weicht vom Godunov-CTM ab |
|---|---|---|---|---|
| 3 | 8 | 6 | 0 | 0 |
| 6 | 64 | 62 | 0 | 0 |
| 10 | 1024 | 1022 | 0 | 0 |
| 14 | 16384 | 16382 | 0 | 0 |

## Ehrliche Grenzen

* **Ein Fundamentaldiagramm je Lauf, zwei Diagramme, Riemann-Anfangswerte:** kein Trapez, keine Wechselwirkung mehrerer Wellen, keine Zufahrten, kein Spurwechsel, kein Kapazitätsabfall; der Engpass lässt immer genau Q_B durch.
* **Nicht gegen Messdaten geprüft.** Alle Zahlen sind Annahmen; „−20 km/h“ ist das w des Dreiecks, kein Messwert über echte Straßen.
* **Ordnungen** gelten für diese Strecke (24 km), Endzeit 0,08 h, C = 0,9 (und 0,5 in drei Fällen) und je Wellenart für die gemessenen Zustandspaare. Der Grenzwert der Fächerordnung jenseits N = 204 800 ist offen.
* **Die Klassentabelle** zum zu großen Zeitschritt beruht auf je 30 Zufallspaaren; die Anteile schwanken mit der Stichprobe, und das Urteil einer Klasse kann an einer Grenze (10 % oder 90 %) mit ihr kippen. Warum die Klassen gestaut–gestaut und Auflösung zulässig bleiben, frei–frei meist (73 bis 87 %) nicht und Aufbau teilweise (3 bis 23 %), ist nicht untersucht.
* **Die Zeitschrittbedingung** C ≤ v_f/max(v_f, w) sichert, dass die Dichten in [0, ρ_j] bleiben, nicht, dass die Rechnung genau ist.
* **Der Browser wurde für diese Demo nicht benutzt:** Die Tests laufen mit Streamlits AppTest; Darstellung und Bedienung im Browser sind nicht geprüft.

## Literatur

* C. F. Daganzo, „The Cell Transmission Model. Part I: A Simple Dynamic Representation of Highway Traffic“, PATH Research Report UCB-ITS-PRR-93-7, 1993 ([eScholarship](https://escholarship.org/uc/item/0b6612tk)); gelesen: Abschnitte 2, 3 und 6.
* C. F. Daganzo, „In Traffic Flow, Cellular Automata = Kinematic Waves“, Research Report UCB-ITS-RR-2004-5, 2004 ([eScholarship](https://escholarship.org/uc/item/8ht0z7mk)).
* D. Helbing, „Traffic and related self-driven many-particle systems“ ([arXiv cond-mat/0012229](https://arxiv.org/abs/cond-mat/0012229)); danach zitiert: Lighthill und Whitham (1955), Richards (1956), Lebacque (1995).

## Befunde und Korrekturen gegenüber dem Plan

Der Plan (Messungen eines Vorläufers mit anderen Zufalls-Seeds) wurde mit eigenem Generator und eigenen Zufalls-Seeds neu gemessen; wo sich etwas verschob, steht es hier.

* **Klasse „Aufbau“ bei C = 1,5:** mit den Zufalls-Seeds dieser Demo liegt der Anteil bei 23 % und damit über der 10-%-Grenze des Kriteriums („gemischt“), die frühere Messung lag darunter („bleibt zulässig“). Bei C = 1,053 und 1,25 gilt „bleibt zulässig“ wie vorher. Die Urteile der Klassen hängen an der Stichprobe; die Tabelle zeigt es.
* **Richtung:** aufsteigend 100 %, absteigend 67 % (60 Paare); die frühere Messung fand für absteigend einen größeren Anteil. Die 30 Paare sind die ersten 30 der 60 (gleicher Zufalls-Seed), also keine zweite Stichprobe; ob der Anteil mit der Stichprobe schwankt, zeigt die Messung nicht, und die Ursache der Richtung ist nicht untersucht.
* **Engpassfront:** die größte Abweichung von Rankine-Hugoniot ist bei N = 800 im Dreieck 0,099 km/h, mehr als in der früheren Messung; sie hängt an den gezogenen Fällen und liegt weit unter dem Rückstautempo (|s| zwischen 2 und 28 km/h bei den gezogenen Fällen).
* **Lagenstreuung:** die frühere Angabe zur Lage der Sprungstelle (Zehntel bis Prozent im L1) ließ sich mit der Messgröße dieser Demo nicht wiederfinden: das Mittel über vier Lagen weicht vom Mittel über acht Lagen um 1,6 bis 3,0 % ab, die Spannweite des Fehlers einer einzelnen Lage über acht Lagen beträgt 168 bis 219 % des Mittels. Gemittelt wird trotzdem über vier Lagen (zwei ab N = 12 800); die paarweisen Ordnungen des Stoßes 15 → 105 schwanken dadurch bei feinen Zellen stark (die letzten zwei Verdopplungen: 0,56 und 2,05), die Gerade über alle acht Zellzahlen nicht (1,00).
* **Bei C = 0,5** gilt die Ordnung nur für N = 200 bis 6 400 (drei Wellen), nicht bis 25 600.
* **Fall 60 → 120 im Dreieck** ist kein Stoß, sondern eine lineare Welle (beide Zustände im Stau): Ordnung 0,48.

## Tests

`python -m pytest tests -q` (Test-venv, `requirements-dev.txt`): **249 Tests**, davon 2 übersprungen, wenn die Nachbar-Demos mit Kopien des CTM-Kerns nicht im Ordner liegen. Laufzeit rund 1 Minute.

* **CTM-Kern** (`test_ctm.py`): Handrechnungen (Fluss und Update an Mini-Instanzen, Auflösung, Stoß, Engpass, Ring), ein eigenes Godunov-Verfahren in exakten Brüchen (`fractions`) als Orakel auf Zufallsprofilen, Erhaltung in 300 Läufen, Monotonie, die Schwelle C* durch Aufzählung von Tripeln, Randfälle.
* **Orakel** (`test_oracle_zelltransmission.py`): der Godunov-Fluss in der Min-Max-Form (ohne Senden und Empfangen) rechnet ganze Läufe, auch mit Kapazitätsgrenzen, festen Rändern und Ring, und stimmt mit dem Kern auf 1e-9 überein (beide Diagramme, 40 Zufallsprofile je Diagramm); die Front des Stoßes liegt bei Rankine-Hugoniot; der Fehler gegen die exakte Lösung fällt bei jeder Wellenart.
* **Eigenschaften** (`test_eigenschaften_ctm.py`): Maximumprinzip und Gesamtvariation, Teilchen-Loch-Symmetrie, Verschiebung auf dem Ring, Skalierung, Transport bei C = 1, Gleichgewichte.
* **Exakte Lösung** (`test_riemann.py`), **Regel 184** (`test_regel184.py`: Wolfram-Tabelle, Aufzählung aller Zustände für n = 3 bis 10, Handwerte), **Kopien** (`test_kopien.py`: Kern und Zufallszahlen sind byte-gleich mit ihren Vorlagen und Nachbarn), **Verdikte, Randfälle, Presets, Layout, Abbildungen** an von Hand gesetzten Werten.
* **Messreihen** (`test_tabellen.py`): jede Datei in `data/` ist vollständig und endlich; `tools/ztm_make_tables.py --check` rechnet eine Teilmenge neu und vergleicht, und eine veränderte Datei wird gefunden.
* **Aussagen** (`test_claims.py`): jede Tabelle dieser README wird aus `data/` neu gebildet und zeilenweise gesucht; die Sätze mit Zahlen und Bedingungen sind als Aussagen über ganze Reihen geprüft (zum Beispiel alle zehn Ordnungen im Band, alle Rasterpunkte bis C*, alle 2^n − 2 Abweichungen).
* **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler am Minimum und Maximum), alle fünf Experimente einzeln, Footer, Laufzeit-Importe, `modul_frisch.py`.

Unter Linux laufen die Tests in GitHub Actions (Python 3.12). Nicht geprüft: der Browser (Darstellung, Mausbedienung); die Tests nutzen AppTest und starten keinen Streamlit-Server.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: Ergebnis, drei Kernfragen, fünf Experimente, Grenzen, 📐-Expander |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update der Cloud neu (Kopie aus taktik-muster-demo) |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt): streamlit, numpy, plotly |
| `ztm_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `ztm_ctm.py` | **CTM-Kern** (Godunov, Senden/Empfangen, Zeitschritt, Lauf, Front); wörtlich kopierbar, geändert nur zusammen mit den Kopien |
| `ztm_evaluation.py` | Analysen, Verdikte als reine Funktionen, Kernantworten |
| `ztm_layout.py` | Fester Kopf (Stylesheet) |
| `ztm_measure.py` | Messungen: Ordnung, Front gegen Rankine-Hugoniot, Engpass, Zeitschrittverletzung, Dauertest |
| `ztm_presets.py` | Permalink (Begrenzen), Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben) |
| `ztm_regel184.py` | Regel 184, Daganzo-Form und Godunov-CTM im Ring, Aufzählung aller Zustände |
| `ztm_riemann.py` | exakte Lösung des Riemann-Problems für beide Diagramme |
| `ztm_rng.py` | Zufallszahlen (SplitMix64, byte-gleiche Kopie der Vorlage) |
| `ztm_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `data/ztm_*.json` | eingefrorene Messreihen (Ordnung, feine Zellen, Zeitschritt, Front, Regel 184) |
| `tools/ztm_make_tables.py` | erzeugt `data/` neu und prüft eine Teilmenge (`--check`) |
| `tools/ztm_readme_tables.py` | erzeugt die Tabellen dieser README aus `data/` |
| `tests/` | Kern (Handrechnung, Bruch-Orakel), Orakel, Kopien, Riemann, Regel 184, Verdikte, Randfälle, Presets, Layout, AppTest, Claims, Tabellen, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Kein Trapez-Diagramm** und keine Mischung mehrerer Diagramme entlang der Strecke.
* **Keine Wechselwirkung mehrerer Wellen** (nur Riemann-Anfangswerte), keine Zufahrten, kein Spurwechsel, kein Kapazitätsabfall.
* **Kein PDF-Export** der Ergebnisse.
* **Keine Messdaten:** nichts ist gegen reale Zähldaten geprüft.
* **Keine Aussage über andere Verfahren** (Lax-Friedrichs, höhere Ordnung): nicht gemessen.

## Lokal ausführen

```bash
pip install -r requirements-dev.txt
streamlit run app.py
pytest tests/ -v
```

Die eingefrorenen Reihen neu erzeugen: `python tools/ztm_make_tables.py --teil alle` (längere Laufzeit, der Teil „fein“ ist der größte); `python tools/ztm_make_tables.py --check` rechnet eine Teilmenge nach und vergleicht.

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
