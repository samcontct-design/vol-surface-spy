"""Smile SVI (Gatheral, 2004).

k = ln(K / F), w = sigma^2 * T (variance totale implicite)
w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + s^2))
"""
import numpy as np
from scipy.optimize import least_squares


def variance_totale(k, a, b, rho, m, s):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s**2))


def vol(k, T, params):
    """Volatilité implicite donnée par le SVI pour la log-moneyness k."""
    return np.sqrt(np.maximum(variance_totale(k, *params), 1e-12) / T)


def calibrer(k, vol_obs, T):
    """
    Ajuste les 5 paramètres pour coller aux volatilités observées (moindres carrés).
    Le problème a plusieurs minima locaux : on part de plusieurs points de départ
    et on garde le meilleur ajustement.
    Renvoie (paramètres, résidus en volatilité).
    """
    w = vol_obs**2 * T
    residus = lambda p: vol(k, T, p) - vol_obs
    bas = [-2 * w.max(), 1e-4, -0.999, -0.5, 1e-3]
    haut = [2 * w.max(), 2.0, 0.999, 0.8, 2.0]
    meilleur = None
    for rho0 in (-0.7, -0.2, 0.4):
        for s0 in (0.05, 0.3):
            for m0 in (0.0, 0.2):
                depart = [0.5 * w.min(), 0.1, rho0, m0, s0]
                essai = least_squares(residus, depart, bounds=(bas, haut), max_nfev=3000)
                if meilleur is None or essai.cost < meilleur.cost:
                    meilleur = essai
    return meilleur.x, residus(meilleur.x)


def g(k, params):
    """
    Fonction g de Gatheral. Le smile est sans arbitrage "papillon" (la densité de
    probabilité implicite est positive) si et seulement si g(k) >= 0 partout.
    """
    a, b, rho, m, s = params
    w = variance_totale(k, *params)
    rac = np.sqrt((k - m) ** 2 + s**2)
    w1 = b * (rho + (k - m) / rac)          # dérivée première de w
    w2 = b * s**2 / rac**3                  # dérivée seconde de w
    return (1 - k * w1 / (2 * w)) ** 2 - (w1**2 / 4) * (1 / w + 0.25) + w2 / 2


def densite(k, params):
    """Densité de probabilité implicite (risque-neutre) de k = ln(S_T / F)."""
    w = variance_totale(k, *params)
    d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
    return g(k, params) / np.sqrt(2 * np.pi * w) * np.exp(-0.5 * d2**2)
