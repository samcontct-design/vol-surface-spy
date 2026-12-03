"""Cotations brutes -> volatilités implicites.

Pour chaque échéance, le forward F vient de la parité call-put : C - P = DF * (F - K).
On garde ensuite les options hors de la monnaie et on inverse la formule de Black.

python3 vol_implicite.py [fichier.csv]  ->  resultats/volatilites_implicites.csv, resultats/echeances.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import black_scholes as bs

FICHIER = BASE / "data" / "cotations_spy_2026-12-03.csv"
AGE_MAX_JOURS = 7          # dernière transaction datant de moins d'une semaine
PRIX_MIN = 0.05            # prix milieu minimal, en dollars
ECART_VOL_MAX = 0.02       # fourchette acheteur-vendeur maximale, en volatilité (2 points)
DELTA_MIN = 0.02           # on écarte les options trop loin de la monnaie
N_STRIKES_FORWARD = 6      # nombre de strikes utilisés pour estimer le prix à terme
N_MIN_PAR_ECHEANCE = 15


def charger(fichier):
    df = pd.read_csv(fichier)
    t0 = pd.Timestamp(df["telecharge_le_utc"].iloc[0], tz="UTC")
    # les options expirent à la clôture de New York (16 h, heure locale)
    cloture = (pd.to_datetime(df["echeance"]) + pd.Timedelta(hours=16)).dt.tz_localize("America/New_York")
    df["T"] = (cloture - t0).dt.total_seconds() / (365 * 24 * 3600)
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["age_jours"] = (t0 - pd.to_datetime(df["lastTradeDate"], utc=True)).dt.total_seconds() / 86400
    return df


def prix_a_terme(groupe, df_act):
    """Prix à terme implicite : médiane de K + (C - P) / DF sur les strikes où C et P sont les plus proches."""
    calls = groupe[groupe["type"] == "call"].set_index("strike")["mid"]
    puts = groupe[groupe["type"] == "put"].set_index("strike")["mid"]
    ecart = (calls - puts).dropna()
    proches = ecart.abs().sort_values().index[:N_STRIKES_FORWARD]
    estimations = np.asarray(proches, dtype=float) + ecart.loc[proches].to_numpy() / df_act
    return float(np.median(estimations)), float(np.std(estimations))


def vols(table, colonne):
    return [bs.vol_implicite(p, F, K, T, d, t)
            for p, F, K, T, d, t in zip(table[colonne], table["F"], table["strike"], table["T"], table["DF"], table["type"])]


def main():
    fichier = Path(sys.argv[1]) if len(sys.argv) > 1 else FICHIER
    brut = charger(fichier)
    taux, spot = float(brut["taux_3_mois"].iloc[0]), float(brut["sous_jacent"].iloc[0])
    print(f"Cotations brutes                         : {len(brut)}")

    df = brut[(brut["bid"] > 0) & (brut["ask"] >= brut["bid"])]
    print(f"Avec prix acheteur et vendeur valides    : {len(df)}")
    df = df[df["age_jours"] <= AGE_MAX_JOURS].copy()
    print(f"Traitées depuis moins de {AGE_MAX_JOURS} jours          : {len(df)}")

    # prix à terme implicite par échéance
    echeances = []
    for ech, groupe in df.groupby("echeance"):
        T = float(groupe["T"].iloc[0])
        df_act = np.exp(-taux * T)
        F, dispersion = prix_a_terme(groupe, df_act)
        echeances.append({"echeance": ech, "jours": int(groupe["jours_restants"].iloc[0]), "T": T, "DF": df_act,
                          "F": F, "dispersion_F": dispersion, "dividende_implicite": taux - np.log(F / spot) / T})
    echeances = pd.DataFrame(echeances)
    df = df.merge(echeances[["echeance", "DF", "F"]], on="echeance")
    df["k"] = np.log(df["strike"] / df["F"])
    df["vol"] = vols(df, "mid")

    # contrôle : au même strike, un call et un put doivent donner la même volatilité implicite
    proche = df[df["k"].abs() < 0.03]
    paires = proche.pivot_table(index=["echeance", "strike"], columns="type", values=["vol", "impliedVolatility"]).dropna()
    ecart_calcul = (paires["vol"]["call"] - paires["vol"]["put"]).abs().mean()
    ecart_yahoo = (paires["impliedVolatility"]["call"] - paires["impliedVolatility"]["put"]).abs().mean()

    # options hors de la monnaie uniquement : puts sous le prix à terme, calls au-dessus
    otm = df[((df["type"] == "put") & (df["strike"] < df["F"])) | ((df["type"] == "call") & (df["strike"] >= df["F"]))].copy()
    print(f"Hors de la monnaie                       : {len(otm)}")
    otm["vol_bid"], otm["vol_ask"] = vols(otm, "bid"), vols(otm, "ask")
    otm["delta"] = [bs.delta_forward(F, K, T, s, t) for F, K, T, s, t in zip(otm["F"], otm["strike"], otm["T"], otm["vol"], otm["type"])]
    garde = (otm["mid"] >= PRIX_MIN) & ((otm["vol_ask"] - otm["vol_bid"]) <= ECART_VOL_MAX) & (otm["delta"].abs() >= DELTA_MIN) & otm["vol"].notna()
    otm = otm[garde]
    tailles = otm.groupby("echeance")["strike"].transform("size")
    otm = otm[tailles >= N_MIN_PAR_ECHEANCE]
    print(f"Après filtres de liquidité (jeu final)   : {len(otm)} options sur {otm['echeance'].nunique()} échéances")

    print(f"\nContrôle call/put sur {len(paires)} paires proches de la monnaie (écart moyen de volatilité implicite) :")
    print(f"  avec le prix à terme implicite : {ecart_calcul * 100:.2f} point de volatilité")
    print(f"  volatilités fournies par Yahoo : {ecart_yahoo * 100:.2f} points")

    echeances = echeances[echeances["echeance"].isin(otm["echeance"].unique())].copy()
    echeances["n_options"] = echeances["echeance"].map(otm.groupby("echeance").size())
    echeances["sous_jacent"], echeances["taux"] = spot, taux
    print("\nÉchéance      jours  prix à terme  options")
    for _, e in echeances.iterrows():
        print(f"  {e['echeance']}  {int(e['jours']):5d}  {e['F']:12.2f}  {int(e['n_options']):7d}")

    (BASE / "resultats").mkdir(exist_ok=True)
    colonnes = ["echeance", "jours_restants", "T", "type", "strike", "bid", "ask", "mid", "F", "DF", "k",
                "vol", "vol_bid", "vol_ask", "delta", "volume", "openInterest"]
    otm[colonnes].sort_values(["T", "strike"]).to_csv(BASE / "resultats" / "volatilites_implicites.csv", index=False)
    echeances.to_csv(BASE / "resultats" / "echeances.csv", index=False)
    print("\nFichiers écrits dans resultats/")


if __name__ == "__main__":
    main()
