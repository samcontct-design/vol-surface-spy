# Smile de volatilité sur les options SPY

Projet perso fait pendant mon M2 (IFMA, Sorbonne Université).

Black-Scholes suppose une volatilité constante. Je voulais mesurer sur de vraies cotations à
quel point c'est faux, et ce que ça change sur le prix d'une protection.

Données : chaîne d'options du SPY (ETF S&P 500) récupérée sur Yahoo Finance le 3 décembre 2026
à 18 h 39 heure de Paris, marché ouvert. 6 364 cotations, 19 échéances entre 7 jours et 1 an.

## Ce que fait le code

- `black_scholes.py` : prix, grecques (delta, gamma, vega, thêta, vanna, volga) et vol
  implicite par la méthode de Brent. `tests.py` vérifie tout ça : valeurs du Hull, parité
  call-put, grecques par différences finies.
- `vol_implicite.py` : nettoie les cotations et calcule la vol implicite des options hors de
  la monnaie. Le forward de chaque échéance est tiré de la parité call-put, ce qui évite
  d'avoir à estimer les dividendes.
- `calibration.py` : ajuste un smile SVI (Gatheral) par échéance, puis contrôle l'arbitrage
  papillon et calendaire.
- `analyse.py` : skew par échéance, prix de puts avec et sans smile, probabilités implicites,
  grecques d'un risk reversal.

## Résultats

Après nettoyage il reste 1 956 options sur les 6 364. Le SVI colle aux vols de marché avec une
RMSE de 0,14 point de vol (erreur max 0,57).

Smile à 3 mois (échéance 19 mars 2027), strike en % du forward :

| Strike | 80 % | 90 % | 95 % | 100 % | 105 % | 110 % |
| --- | --- | --- | --- | --- | --- | --- |
| Vol implicite | 29,0 % | 21,9 % | 18,7 % | 15,8 % | 13,5 % | 12,2 % |

![smiles](figures/smiles.png)

Ce que j'en retiens, toujours à 3 mois :

- Un put 90 % vaut 8,43 avec le smile, contre 3,07 si on prend la vol à la monnaie pour tous
  les strikes. Soit 2,7 fois plus.
- Le marché donne 3,8 % de chances à une baisse de plus de 20 %, contre 0,5 % dans le modèle
  log-normal.
- Un risk reversal 25 delta (achat du put 699, vente du call 786) coûte 4,53, alors qu'il
  rapporterait 3,08 à vol constante. La position est neutre en vega, donc c'est le skew qu'on
  paie (delta −0,50, vanna −0,027 par point de vol).
- La vol à la monnaie monte avec la maturité : 14,6 % à 1 mois, 17,8 % à 1 an. Le skew 25
  delta passe de 4,8 à 6,6 points.

![densité](figures/densite_implicite.png)

![structure par terme](figures/structure_par_terme.png)

Un contrôle qui m'a servi : au même strike, un call et un put doivent donner la même vol
implicite. J'obtiens 0,41 point d'écart en moyenne, contre presque 3 points avec les vols
affichées par Yahoo.

## Nettoyage des données

| Filtre | Options restantes |
| --- | --- |
| Cotations brutes | 6 364 |
| Bid et ask valides | 5 965 |
| Dernière transaction < 7 jours | 4 356 |
| Hors de la monnaie | 2 860 |
| Fourchette < 2 points de vol, delta > 0,02, prix > 0,05 | 1 956 |

Le filtre sur la date de dernière transaction est important : Yahoo garde des bid/ask
périmés sur les options peu traitées, et quelques-unes sortaient à plus de 10 points de vol
de leurs voisines.

## Lancer

```
python3 -m pip install -r requirements.txt
python3 tests.py
python3 vol_implicite.py
python3 calibration.py
python3 analyse.py
```

`telecharger.py` récupère une nouvelle chaîne d'options (à lancer quand le marché US est
ouvert), puis `python3 vol_implicite.py data/cotations_spy_AAAA-MM-JJ.csv`.

## Limites

- Une seule date, donc pas d'historique.
- Les options SPY sont américaines et je les traite comme européennes. L'erreur est faible
  hors de la monnaie, mais elle existe.
- Cotations Yahoo différées, pas de carnet d'ordres.
- Un seul taux pour toutes les échéances (T-bill 3 mois, 4,21 %).
- Le SVI n'est pas assez précis pour ce marché : son erreur moyenne (0,12 point) est du même
  ordre que la fourchette bid-ask (0,10 point), et seulement 21 % des vols du modèle tombent
  dans la fourchette.
- Les paramètres SVI sont mal identifiés un par un (plusieurs jeux donnent presque la même
  courbe, et un paramètre est en butée sur une échéance). Je n'interprète que la courbe.
- L'arbitrage n'est contrôlé que sur les strikes cotés. Là, aucune violation papillon et une
  violation calendaire négligeable (1 point sur 3 600). Plus loin, l'extrapolation viole la
  condition papillon sur trois échéances courtes.

## Références

- Gatheral, *A parsimonious arbitrage-free implied volatility parameterization*, 2004
- Gatheral et Jacquier, *Arbitrage-free SVI volatility surfaces*, Quantitative Finance, 2014
- Breeden et Litzenberger, *Prices of state-contingent claims implicit in option prices*, 1978
