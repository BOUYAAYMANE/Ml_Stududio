"""
Réutiliser un modèle exporté SANS Django.

    python utiliser_modele.py modele.joblib nouvelles_donnees.csv  [sortie.csv]

Le fichier .joblib contient tout : préparation des données + modèle entraîné.
(N'ouvrez que des fichiers .joblib que vous avez créés vous-même : le format est basé sur pickle.)
"""
import sys

import joblib
import pandas as pd

if len(sys.argv) < 3:
    sys.exit(__doc__)

bundle = joblib.load(sys.argv[1])
df = pd.read_csv(sys.argv[2], sep=None, engine='python')
df.columns = [c.strip() for c in df.columns]

missing = [c for c in bundle['features'] if c not in df.columns]
if missing:
    sys.exit("Colonnes manquantes : " + ", ".join(missing))

X = df[bundle['features']].copy()
for c in X.columns:                      # même préparation que pendant l'entraînement
    if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]):
        X[c] = X[c].where(X[c].isna(), X[c].astype(str))

df[f"prediction_{bundle['target']}"] = bundle['pipeline'].predict(X)
sortie = sys.argv[3] if len(sys.argv) > 3 else "predictions.csv"
df.to_csv(sortie, index=False)
print(f"Modèle : {bundle['algo']} ({bundle['task']}) – cible : {bundle['target']}")
print(df.head())
print(f"\n{len(df)} prédictions enregistrées dans {sortie}")
