"""Calibration d'un smile SVI par échéance + contrôles d'arbitrage (papillon, calendaire).

python3 calibration.py  ->  resultats/parametres_svi.csv, figures/smiles.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import svi
from style import BLEU, ORANGE, ENCRE, plt

ECHEANCES_GRAPHIQUE = ["2026-12-31", "2027-03-19", "2027-06-17", "2027-12-17"]


def main():
    vols = pd.read_csv(BASE / "resultats" / "volatilites_implicites.csv")
    lignes, tous_residus = [], []
    for ech, groupe in vols.groupby("echeance", sort=False):
        k, v, T = groupe["k"].to_numpy(), groupe["vol"].to_numpy(), float(groupe["T"].iloc[0])
        params, residus = svi.calibrer(k, v, T)
        grille = np.linspace(k.min(), k.max(), 400)
        tous_residus.append(residus)
        lignes.append({
            "echeance": ech, "jours": int(groupe["jours_restants"].iloc[0]), "T": T, "n": len(groupe),
            "a": params[0], "b": params[1], "rho": params[2], "m": params[3], "s": params[4],
            "k_min": k.min(), "k_max": k.max(),
            "rmse_points": np.sqrt(np.mean(residus**2)) * 100,
            "erreur_max_points": np.abs(residus).max() * 100,
            "g_min": svi.g(grille, params).min(),
        })
    res = pd.DataFrame(lignes)
    tous = np.concatenate(tous_residus)

    print("Échéance      jours  options   RMSE   erreur max   (points de volatilité)")
    for _, r in res.iterrows():
        print(f"  {r['echeance']}  {int(r['jours']):5d}  {int(r['n']):7d}  {r['rmse_points']:5.2f}  {r['erreur_max_points']:11.2f}")
    print(f"\nEnsemble des {len(tous)} options : RMSE {np.sqrt(np.mean(tous**2)) * 100:.2f} point de volatilité, "
          f"erreur absolue moyenne {np.abs(tous).mean() * 100:.2f}, erreur maximale {np.abs(tous).max() * 100:.2f}")
    fourchette = (vols["vol_ask"] - vols["vol_bid"]).mean() * 100
    dans = np.mean(svi_dans_fourchette(vols, res))
    print(f"Fourchette acheteur-vendeur moyenne du marché : {fourchette:.2f} point de volatilité ; "
          f"{dans:.0%} des volatilités du modèle tombent dans cette fourchette")

    # arbitrage papillon
    n_papillon = int((res["g_min"] < 0).sum())
    print(f"\nArbitrage papillon   : {n_papillon} échéance(s) en violation sur {len(res)}, sur les strikes cotés (g minimal : {res['g_min'].min():.3f})")

    # arbitrage calendaire : variance totale croissante avec l'échéance, à k fixé
    violations, comparaisons = 0, 0
    for i in range(len(res) - 1):
        r1, r2 = res.iloc[i], res.iloc[i + 1]
        bas, haut = max(r1["k_min"], r2["k_min"]), min(r1["k_max"], r2["k_max"])
        grille = np.linspace(bas, haut, 200)
        w1 = svi.variance_totale(grille, r1["a"], r1["b"], r1["rho"], r1["m"], r1["s"])
        w2 = svi.variance_totale(grille, r2["a"], r2["b"], r2["rho"], r2["m"], r2["s"])
        violations += int(np.sum(w2 < w1 - 1e-6))
        comparaisons += len(grille)
    print(f"Arbitrage calendaire : {violations} violation(s) sur {comparaisons} points de contrôle")

    res.to_csv(BASE / "resultats" / "parametres_svi.csv", index=False)
    graphique(vols, res)
    print("\nFichiers écrits : resultats/parametres_svi.csv, figures/smiles.png")


def svi_dans_fourchette(vols, res):
    """Pour chaque option : la volatilité du modèle est-elle entre vol_bid et vol_ask ?"""
    p = res.set_index("echeance")
    dedans = []
    for ech, groupe in vols.groupby("echeance", sort=False):
        r = p.loc[ech]
        modele = svi.vol(groupe["k"].to_numpy(), r["T"], (r["a"], r["b"], r["rho"], r["m"], r["s"]))
        dedans.append((modele >= groupe["vol_bid"].to_numpy()) & (modele <= groupe["vol_ask"].to_numpy()))
    return np.concatenate(dedans)


def graphique(vols, res):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharey=False)
    for ax, ech in zip(axes.ravel(), ECHEANCES_GRAPHIQUE):
        groupe, r = vols[vols["echeance"] == ech], res[res["echeance"] == ech].iloc[0]
        for typ, couleur, nom in (("put", BLEU, "Puts cotés"), ("call", ORANGE, "Calls cotés")):
            g_ = groupe[groupe["type"] == typ]
            ax.plot(np.exp(g_["k"]) * 100, g_["vol"] * 100, "o", ms=5.5, color=couleur,
                    markeredgecolor="white", markeredgewidth=0.8, label=nom, zorder=3)
        grille = np.linspace(r["k_min"], r["k_max"], 300)
        ax.plot(np.exp(grille) * 100, svi.vol(grille, r["T"], (r["a"], r["b"], r["rho"], r["m"], r["s"])) * 100,
                color=ENCRE, lw=1.6, label="Smile SVI ajusté", zorder=4)
        ax.set_title(f"Échéance {ech} ({int(r['jours'])} jours)")
        ax.set_xlabel("Prix d'exercice, en % du prix à terme")
        ax.set_ylabel("Volatilité implicite (%)")
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("Smiles de volatilité du SPY au 3 décembre 2026 : cotations et ajustement SVI",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    (BASE / "figures").mkdir(exist_ok=True)
    fig.savefig(BASE / "figures" / "smiles.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
