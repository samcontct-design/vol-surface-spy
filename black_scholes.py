"""Black-Scholes : prix, grecques et vol implicite d'une option européenne.

S : sous-jacent, K : strike, T : maturité en années, r : taux, q : dividende, sigma : vol.
Les fonctions "black" travaillent avec le forward F = S * exp((r - q) * T) et le facteur
d'actualisation DF = exp(-r * T), plus pratique quand on lit F dans les prix d'options.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


# --------------------------------------------------------------------------- prix

def prix_black(F, K, T, df, sigma, typ):
    """Prix d'une option européenne à partir du prix à terme F et du facteur d'actualisation df."""
    v = sigma * np.sqrt(T)                       # volatilité totale jusqu'à l'échéance
    d1 = (np.log(F / K) + 0.5 * v**2) / v
    d2 = d1 - v
    if typ == "call":
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def prix_bs(S, K, T, r, q, sigma, typ):
    """Prix Black-Scholes classique (sous-jacent S, taux r, dividende q)."""
    return prix_black(S * np.exp((r - q) * T), K, T, np.exp(-r * T), sigma, typ)


# ----------------------------------------------------------------------- grecques

def grecques(S, K, T, r, q, sigma, typ):
    """
    Grecques Black-Scholes, par unité d'option :
      delta : variation du prix pour +1 sur le sous-jacent
      gamma : variation du delta pour +1 sur le sous-jacent
      vega  : variation du prix pour +1,00 de volatilité (diviser par 100 pour 1 point)
      theta : variation du prix par an qui passe (diviser par 365 pour 1 jour)
      vanna : variation du delta pour +1,00 de volatilité
      volga : variation du vega pour +1,00 de volatilité
    """
    rac = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * rac)
    d2 = d1 - sigma * rac
    eq, er, pdf = np.exp(-q * T), np.exp(-r * T), norm.pdf(d1)
    if typ == "call":
        delta = eq * norm.cdf(d1)
        theta = -S * eq * pdf * sigma / (2 * rac) - r * K * er * norm.cdf(d2) + q * S * eq * norm.cdf(d1)
    else:
        delta = -eq * norm.cdf(-d1)
        theta = -S * eq * pdf * sigma / (2 * rac) + r * K * er * norm.cdf(-d2) - q * S * eq * norm.cdf(-d1)
    vega = S * eq * pdf * rac
    return {
        "delta": delta,
        "gamma": eq * pdf / (S * sigma * rac),
        "vega": vega,
        "theta": theta,
        "vanna": -eq * pdf * d2 / sigma,
        "volga": vega * d1 * d2 / sigma,
    }


def delta_forward(F, K, T, sigma, typ):
    """Delta par rapport au prix à terme, non actualisé (sert à repérer les options "25 delta")."""
    v = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v**2) / v
    return norm.cdf(d1) if typ == "call" else norm.cdf(d1) - 1


# ------------------------------------------------------------ volatilité implicite

def vol_implicite(prix, F, K, T, df, typ, vol_min=1e-4, vol_max=5.0):
    """
    Volatilité implicite : la volatilité qui, mise dans la formule de Black, redonne le prix observé.
    Renvoie nan si le prix est incompatible avec le modèle (sous la valeur intrinsèque, par exemple).
    """
    intrinseque = df * max(F - K, 0.0) if typ == "call" else df * max(K - F, 0.0)
    plafond = df * F if typ == "call" else df * K
    if not (intrinseque < prix < plafond) or T <= 0:
        return np.nan
    ecart = lambda s: prix_black(F, K, T, df, s, typ) - prix
    if ecart(vol_min) > 0 or ecart(vol_max) < 0:
        return np.nan
    return brentq(ecart, vol_min, vol_max, xtol=1e-10)
