"""Télécharge la chaîne d'options du SPY sur Yahoo Finance (yfinance).
A lancer quand le marché US est ouvert (15h30 - 22h à Paris), sinon les bid/ask sont vides.

python3 telecharger.py  ->  data/cotations_spy_AAAA-MM-JJ.csv
"""
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

TICKER = "SPY"
JOURS_MIN, JOURS_MAX = 7, 400      # on garde les échéances entre 1 semaine et ~13 mois
COLONNES = ["contractSymbol", "strike", "bid", "ask", "lastPrice", "volume",
            "openInterest", "impliedVolatility", "lastTradeDate"]


def prix_du_sous_jacent(ticker):
    """Dernier cours du SPY."""
    try:
        prix = float(ticker.fast_info["last_price"])
        if prix > 0:
            return prix
    except Exception:
        pass
    return float(ticker.history(period="5d")["Close"].iloc[-1])


def taux_sans_risque():
    """Taux des bons du Trésor américain à 3 mois (^IRX), en décimal. None si indisponible."""
    try:
        return float(yf.Ticker("^IRX").history(period="5d")["Close"].iloc[-1]) / 100
    except Exception:
        return None


def main():
    ticker = yf.Ticker(TICKER)
    maintenant = datetime.now(timezone.utc)
    spot = prix_du_sous_jacent(ticker)
    taux = taux_sans_risque()
    print(f"{TICKER} : cours {spot:.2f}" + (f", taux 3 mois {taux:.2%}" if taux else ""))

    morceaux = []
    for echeance in ticker.options:
        jours = (datetime.strptime(echeance, "%Y-%m-%d").date() - maintenant.date()).days
        if not JOURS_MIN <= jours <= JOURS_MAX:
            continue
        try:
            chaine = ticker.option_chain(echeance)
        except Exception as erreur:
            print(f"  {echeance} : échec ({erreur}), on passe à la suivante")
            continue
        for nom, table in (("call", chaine.calls), ("put", chaine.puts)):
            t = table[[c for c in COLONNES if c in table.columns]].copy()
            t.insert(1, "type", nom)
            t.insert(2, "echeance", echeance)
            t.insert(3, "jours_restants", jours)
            morceaux.append(t)
        print(f"  {echeance} ({jours:3d} jours) : {len(chaine.calls)} calls, {len(chaine.puts)} puts")
        time.sleep(0.4)   # pour ne pas surcharger Yahoo

    if not morceaux:
        raise SystemExit("Aucune cotation reçue. Réessaie dans quelques minutes.")

    df = pd.concat(morceaux, ignore_index=True)
    df["sous_jacent"] = spot
    df["taux_3_mois"] = taux
    df["telecharge_le_utc"] = maintenant.strftime("%Y-%m-%d %H:%M")
    dossier = Path(__file__).resolve().parent / "data"
    dossier.mkdir(exist_ok=True)
    fichier = dossier / f"cotations_spy_{maintenant:%Y-%m-%d}.csv"
    df.to_csv(fichier, index=False)

    cotees = int(((df["bid"] > 0) & (df["ask"] > 0)).sum())
    print(f"\n{len(df)} options sur {df['echeance'].nunique()} échéances, dont {cotees} avec un prix acheteur et vendeur.")
    print(f"Fichier enregistré : {fichier}")
    if cotees < 0.5 * len(df):
        print("Attention : beaucoup de prix vides. Relance le script quand la bourse américaine est ouverte.")


if __name__ == "__main__":
    main()
