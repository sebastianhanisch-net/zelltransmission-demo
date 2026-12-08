"""Exakte Lösung des Riemann-Problems (ein Sprung der Dichte bei x0 zur Zeit 0) für das Dreiecks- und das Greenshields-Diagramm.

Das ist die „Wahrheit“, gegen die das Zelltransmissionsmodell gemessen wird. Beide Diagramme sind konkav: ein Sprung mit rho_links < rho_rechts
bleibt ein Stoß (Rankine-Hugoniot-Geschwindigkeit s = (q_R - q_L) / (rho_R - rho_L)); ein Sprung mit rho_links > rho_rechts löst sich auf,
beim Dreieck in Kontakte und höchstens das Plateau rho_c, bei Greenshields in einen stetigen Fächer. Einheiten: km, h, Fz/km, Fz/h, km/h."""

import numpy as np

import ztm_ctm as K


def rh_geschwindigkeit(fd: K.Diagramm, rho_l: float, rho_r: float) -> float:
    """Rankine-Hugoniot-Geschwindigkeit s = (q(rho_r) - q(rho_l)) / (rho_r - rho_l) in km/h (negativ: gegen die Fahrtrichtung).

    Bei gleichen Zuständen gibt es keinen Sprung: dann die Kennlinie q'(rho) (beim Dreieck v_f im freien, -w im gestauten Ast)."""
    if rho_l == rho_r:
        if fd.art == "dreieck":
            return fd.vf if rho_l <= fd.rho_c else -fd.w
        return fd.vf * (1.0 - 2.0 * rho_l / fd.rho_j)
    return float((fd.q(rho_r) - fd.q(rho_l)) / (rho_r - rho_l))


def stuecke(fd: K.Diagramm, rho_l: float, rho_r: float):
    """Lösung rho(xi), xi = (x - x0) / t, als Liste (xi_von, xi_bis, a, b) mit rho = a + b xi auf dem Stück."""
    inf = float("inf")
    if rho_l == rho_r:
        return [(-inf, inf, rho_l, 0.0)]
    if rho_l < rho_r:  # Stoß
        s = rh_geschwindigkeit(fd, rho_l, rho_r)
        return [(-inf, s, rho_l, 0.0), (s, inf, rho_r, 0.0)]
    if fd.art == "greenshields":  # Fächer: q'(rho) = xi
        xi_l = fd.vf * (1.0 - 2.0 * rho_l / fd.rho_j)
        xi_r = fd.vf * (1.0 - 2.0 * rho_r / fd.rho_j)
        return [(-inf, xi_l, rho_l, 0.0), (xi_l, xi_r, 0.5 * fd.rho_j, -0.5 * fd.rho_j / fd.vf), (xi_r, inf, rho_r, 0.0)]
    rc = fd.rho_c
    if rho_l <= rc:  # beide Zustände im freien Ast: ein Kontakt mit v_f
        return [(-inf, fd.vf, rho_l, 0.0), (fd.vf, inf, rho_r, 0.0)]
    if rho_r >= rc:  # beide gestaut: ein Kontakt mit -w
        return [(-inf, -fd.w, rho_l, 0.0), (-fd.w, inf, rho_r, 0.0)]
    return [(-inf, -fd.w, rho_l, 0.0), (-fd.w, fd.vf, rc, 0.0), (fd.vf, inf, rho_r, 0.0)]  # Auflösung über rho_c: Plateau


def dichte(fd: K.Diagramm, rho_l: float, rho_r: float, x, x0: float, t: float):
    """Exakte Dichte an den Orten x (Feld) zur Zeit t > 0."""
    x = np.asarray(x, dtype=float)
    xi = (x - x0) / t
    out = np.empty_like(x)
    for xv, xb, a, b in stuecke(fd, rho_l, rho_r):
        m = (xi >= xv) & (xi < xb)
        out[m] = a + b * xi[m]
    return out


def zellmittel(fd: K.Diagramm, rho_l: float, rho_r: float, x0: float, laenge: float, n: int, t: float):
    """Exakte Zellmittel zur Zeit t (stückweise integriert, keine Abtastung) auf n Zellen der Strecke [0, laenge]."""
    dx = laenge / n
    unten = np.arange(n) * dx
    oben = unten + dx
    summe = np.zeros(n)
    for xv, xb, a, b in stuecke(fd, rho_l, rho_r):
        p = np.maximum(unten, x0 + xv * t)
        q = np.minimum(oben, x0 + xb * t)
        laenge_stueck = np.maximum(q - p, 0.0)
        mitte = 0.5 * (p + q)
        summe += laenge_stueck * (a + b * (mitte - x0) / t)
    return summe / dx


def fronten(fd: K.Diagramm, rho_l: float, rho_r: float):
    """Die Geschwindigkeiten der Wellen (Stücke trennen) in km/h, von links nach rechts."""
    return [xb for _, xb, _, _ in stuecke(fd, rho_l, rho_r)[:-1]]
