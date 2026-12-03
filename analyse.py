"""Ce que le smile change : skew par échéance, prix de puts avec/sans smile,
probabilités implicites, grecques d'un risk reversal 25 delta.

python3 analyse.py  ->  resultats/structure_par_terme.csv, figures/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import black_scholes as bs
import svi
from style import BLEU, ORANGE, ENCRE_2, plt

ECHEANCE_ETUDE = "2027-03-19"      # échéance trimestrielle à environ 3 mois


def parametres(ligne):
    return (ligne["a"], ligne["b"], ligne["rho"], ligne["m"], ligne["s"])


def vol_smile(K, F, T, p):
    return float(svi.vol(np.log(K / F), T, p))


def strike_delta(cible, typ, F, T, p):
    """Prix d'exercice dont le delta (par rapport au prix à terme) vaut la cible, avec la volatilité du smile."""
    f = lambda K: bs.delta_forward(F, K, T, vol_smile(K, F, T, p), typ) - cible
    return brentq(f, 0.5 * F, F) if typ == "put" else brentq(f, F, 1.5 * F)


def proba_sous(K, F, T, p):
    """Probabilité implicite que le sous-jacent finisse sous K : dérivée du prix du put par rapport à K."""
    h = 1e-3 * F
    put = lambda k_: bs.prix_black(F, k_, T, 1.0, vol_smile(k_, F, T, p), "put")
    return (put(K + h) - put(K - h)) / (2 * h)


def main():
    svi_par = pd.read_csv(BASE / "resultats" / "parametres_svi.csv")
    ech = pd.read_csv(BASE / "resultats" / "echeances.csv").set_index("echeance")

    # ---------------------------------------------------------------- 1. structure par terme
    lignes = []
    for _, r in svi_par.iterrows():
        F, T, p = ech.loc[r["echeance"], "F"], r["T"], parametres(r)
        atm = vol_smile(F, F, T, p)
        vol_put = vol_smile(strike_delta(-0.25, "put", F, T, p), F, T, p)
        vol_call = vol_smile(strike_delta(0.25, "call", F, T, p), F, T, p)
        lignes.append({"echeance": r["echeance"], "jours": r["jours"], "vol_monnaie": atm,
                       "vol_put_25d": vol_put, "vol_call_25d": vol_call, "skew_25d": vol_put - vol_call,
                       "vol_90": vol_smile(0.9 * F, F, T, p), "vol_110": vol_smile(1.1 * F, F, T, p)})
    terme = pd.DataFrame(lignes)
    terme.to_csv(BASE / "resultats" / "structure_par_terme.csv", index=False)
    print("Échéance      jours  vol monnaie  put 25d  call 25d  skew 25d   (en %)")
    for _, t in terme.iterrows():
        print(f"  {t['echeance']}  {int(t['jours']):5d}  {t['vol_monnaie'] * 100:11.1f}  {t['vol_put_25d'] * 100:7.1f}"
              f"  {t['vol_call_25d'] * 100:8.1f}  {t['skew_25d'] * 100:8.1f}")

    # ------------------------------------------------------------- 2 à 4. échéance d'étude
    r = svi_par[svi_par["echeance"] == ECHEANCE_ETUDE].iloc[0]
    e = ech.loc[ECHEANCE_ETUDE]
    F, T, DF, p = e["F"], r["T"], e["DF"], parametres(r)
    S, taux = e["sous_jacent"], e["taux"]
    q = taux - np.log(F / S) / T                     # dividende implicite, déduit du prix à terme
    atm = vol_smile(F, F, T, p)
    print(f"\nÉchéance d'étude : {ECHEANCE_ETUDE} ({int(r['jours'])} jours), prix à terme {F:.2f}, "
          f"volatilité à la monnaie {atm:.1%}, dividende implicite {q:.2%}")

    print("\nSmile : prix d'exercice en % du prix à terme -> volatilité implicite")
    print("  " + "   ".join(f"{m:.0%} : {vol_smile(m * F, F, T, p):.1%}" for m in (0.80, 0.90, 0.95, 1.00, 1.05, 1.10)))

    print("\nCoût d'une protection (put), avec le smile et avec la volatilité à la monnaie :")
    for m in (0.95, 0.90, 0.80):
        K = m * F
        smile = bs.prix_black(F, K, T, DF, vol_smile(K, F, T, p), "put")
        plat = bs.prix_black(F, K, T, DF, atm, "put")
        print(f"  put {m:.0%} : {smile:6.2f} avec le smile, {plat:6.2f} à volatilité constante  (x {smile / plat:.1f})")

    print("\nProbabilité implicite à l'échéance, smile contre log-normale (volatilité à la monnaie) :")
    for m in (0.95, 0.90, 0.80):
        K = m * F
        lognormale = norm.cdf(-(np.log(F / K) - 0.5 * atm**2 * T) / (atm * np.sqrt(T)))
        print(f"  baisse de plus de {1 - m:.0%} : {proba_sous(K, F, T, p):5.1%} selon le marché, {lognormale:5.1%} en log-normal")
    K = 1.10 * F
    lognormale = 1 - norm.cdf(-(np.log(F / K) - 0.5 * atm**2 * T) / (atm * np.sqrt(T)))
    print(f"  hausse de plus de 10 % : {1 - proba_sous(K, F, T, p):5.1%} selon le marché, {lognormale:5.1%} en log-normal")

    Kp, Kc = strike_delta(-0.25, "put", F, T, p), strike_delta(0.25, "call", F, T, p)
    vp, vc = vol_smile(Kp, F, T, p), vol_smile(Kc, F, T, p)
    cout_smile = bs.prix_black(F, Kp, T, DF, vp, "put") - bs.prix_black(F, Kc, T, DF, vc, "call")
    cout_plat = bs.prix_black(F, Kp, T, DF, atm, "put") - bs.prix_black(F, Kc, T, DF, atm, "call")
    gp, gc = bs.grecques(S, Kp, T, taux, q, vp, "put"), bs.grecques(S, Kc, T, taux, q, vc, "call")
    print(f"\nRisk reversal 25 delta : achat du put {Kp:.0f} (vol {vp:.1%}), vente du call {Kc:.0f} (vol {vc:.1%})")
    print(f"  coût avec le smile : {cout_smile:+.2f} ; à volatilité constante : {cout_plat:+.2f}")
    print(f"  delta {gp['delta'] - gc['delta']:+.2f}, gamma {gp['gamma'] - gc['gamma']:+.4f}, "
          f"vega {(gp['vega'] - gc['vega']) / 100:+.3f} par point de volatilité, "
          f"thêta {(gp['theta'] - gc['theta']) / 365:+.3f} par jour, vanna {(gp['vanna'] - gc['vanna']) / 100:+.4f} par point")

    graphique_terme(terme)
    graphique_densite(F, T, p, atm, r)
    print("\nFichiers écrits : resultats/structure_par_terme.csv, figures/structure_par_terme.png, figures/densite_implicite.png")


def graphique_terme(terme):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.plot(terme["jours"], terme["vol_monnaie"] * 100, "-o", color=BLEU, ms=5.5, markeredgecolor="white", markeredgewidth=0.8)
    ax1.set_title("Volatilité implicite à la monnaie")
    ax1.set_xlabel("Jours jusqu'à l'échéance"); ax1.set_ylabel("Volatilité (%)")
    ax2.plot(terme["jours"], terme["skew_25d"] * 100, "-o", color=ORANGE, ms=5.5, markeredgecolor="white", markeredgewidth=0.8)
    ax2.set_title("Skew 25 delta : vol du put moins vol du call")
    ax2.set_xlabel("Jours jusqu'à l'échéance"); ax2.set_ylabel("Écart (points de volatilité)")
    fig.tight_layout()
    fig.savefig(BASE / "figures" / "structure_par_terme.png")
    plt.close(fig)


def graphique_densite(F, T, p, atm, r):
    k = np.linspace(r["k_min"], r["k_max"], 400)
    marche = svi.densite(k, p)
    lognormale = norm.pdf(k, loc=-0.5 * atm**2 * T, scale=atm * np.sqrt(T))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.exp(k) * 100
    ax.plot(x, marche, color=BLEU, label="Implicite dans les prix d'options (smile)")
    ax.plot(x, lognormale, color=ORANGE, label="Log-normale de Black-Scholes (vol à la monnaie)")
    ax.fill_between(x, marche, lognormale, where=(marche > lognormale) & (x < 95), color=BLEU, alpha=0.15, linewidth=0)
    ax.set_title(f"Distribution implicite du SPY au {ECHEANCE_ETUDE} : marché contre Black-Scholes")
    ax.set_xlabel("Niveau du SPY à l'échéance, en % du prix à terme")
    ax.set_ylabel("Densité de probabilité")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(BASE / "figures" / "densite_implicite.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
