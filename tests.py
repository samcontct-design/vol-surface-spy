"""Tests du pricer : python3 tests.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import black_scholes as bs

# 0. Valeurs de référence
# exemple du Hull : S = 42, K = 40, r = 10 %, sigma = 20 %, T = 6 mois -> call 4,76 et put 0,81
assert abs(bs.prix_bs(42, 40, 0.5, 0.10, 0.0, 0.20, "call") - 4.76) < 0.005
assert abs(bs.prix_bs(42, 40, 0.5, 0.10, 0.0, 0.20, "put") - 0.81) < 0.005
# S = K = 100, r = 5 %, sigma = 20 %, T = 1 an -> call 10,4506 et put 5,5735
assert abs(bs.prix_bs(100, 100, 1.0, 0.05, 0.0, 0.20, "call") - 10.4506) < 1e-4
assert abs(bs.prix_bs(100, 100, 1.0, 0.05, 0.0, 0.20, "put") - 5.5735) < 1e-4
print("0. Valeurs de référence retrouvées (exemple de Hull : call 4,76 et put 0,81)")

rng = np.random.default_rng(0)
N = 2000
S = rng.uniform(50, 500, N)
K = S * rng.uniform(0.7, 1.3, N)
T = rng.uniform(0.02, 2.0, N)
r = rng.uniform(0.0, 0.06, N)
q = rng.uniform(0.0, 0.03, N)
sigma = rng.uniform(0.08, 0.60, N)

# 1. Parité call-put
c = bs.prix_bs(S, K, T, r, q, sigma, "call")
p = bs.prix_bs(S, K, T, r, q, sigma, "put")
ecart_parite = np.max(np.abs(c - p - (S * np.exp(-q * T) - K * np.exp(-r * T))))
assert ecart_parite < 1e-9
print(f"1. Parité call-put vérifiée sur {N} cas (écart maximal {ecart_parite:.1e})")

# 2. Grecques contre différences finies
h = 1e-4
pire = 0.0
for typ in ("call", "put"):
    g = bs.grecques(S, K, T, r, q, sigma, typ)
    f = lambda S_=S, T_=T, s_=sigma: bs.prix_bs(S_, K, T_, r, q, s_, typ)
    num = {
        "delta": (f(S_=S + h) - f(S_=S - h)) / (2 * h),
        "gamma": (f(S_=S + 1e-2) - 2 * f() + f(S_=S - 1e-2)) / 1e-4,
        "vega": (f(s_=sigma + h) - f(s_=sigma - h)) / (2 * h),
        "theta": -(f(T_=T + h) - f(T_=T - h)) / (2 * h),
    }
    d = lambda S_, s_: bs.grecques(S_, K, T, r, q, s_, typ)
    num["vanna"] = (d(S, sigma + h)["delta"] - d(S, sigma - h)["delta"]) / (2 * h)
    num["volga"] = (d(S, sigma + h)["vega"] - d(S, sigma - h)["vega"]) / (2 * h)
    for nom, valeur in num.items():
        erreur = np.max(np.abs(g[nom] - valeur) / (1 + np.abs(valeur)))
        pire = max(pire, erreur)
        assert erreur < 1e-4, (typ, nom, erreur)
print(f"2. Six grecques vérifiées par différences finies sur {2 * N} options (écart relatif maximal {pire:.1e})")

# 3. Aller-retour sur la volatilité implicite
pire, n_ok = 0.0, 0
for i in range(N):
    for typ in ("call", "put"):
        F, df = S[i] * np.exp((r[i] - q[i]) * T[i]), np.exp(-r[i] * T[i])
        prix = bs.prix_black(F, K[i], T[i], df, sigma[i], typ)
        vega = bs.grecques(S[i], K[i], T[i], r[i], q[i], sigma[i], typ)["vega"]
        if vega < 1e-3:          # option presque insensible à la volatilité : inversion non significative
            continue
        vi = bs.vol_implicite(prix, F, K[i], T[i], df, typ)
        pire = max(pire, abs(vi - sigma[i]))
        n_ok += 1
assert pire < 1e-6
print(f"3. Volatilité implicite retrouvée sur {n_ok} options (écart maximal {pire:.1e})")
print("Tous les tests passent.")
