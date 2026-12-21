# ML Studio — plateforme AutoML (Django + scikit-learn)

Importer un fichier → analyser → préparer → comparer des modèles → exporter → prédire.

## Lancement
    pip install -r requirements.txt
    python manage.py migrate
    python manage.py runserver        # http://127.0.0.1:8000/

SQLite par défaut. MySQL : voir la section DATABASES de mlstudio/settings.py.

## Migration depuis l'ancienne interface (sans toucher à la base)
Aucun modèle n'a changé : pas de nouvelle migration.
Remplacer uniquement le dossier `automl/` (templates, static, views, services, urls, tests).
Vos datasets existants sont complétés automatiquement (distributions, corrélations, qualité) à leur première ouverture.

## Interface
- Espace de travail : import par glisser-déposer (progression réelle), activité, datasets, expériences, modèles
- Dataset : 01 Analyse (qualité, distributions, corrélations) · 02 Préparation (protocole en direct, sélection de variables)
  · 03 Expérience (cible, type de problème, algorithmes, hyperparamètres) + barre d'exécution
- Résultats : classement, ROC/AUC, matrice de confusion, MAE/MSE/RMSE/R², importance des variables, traçabilité des données
- Registre des modèles (/modeles/) : recherche, filtre, export .joblib
- Prédiction : choix du modèle, contrôle des colonnes avant envoi, résultat et CSV

## Design system
automl/static/automl/app.css   (variables en tête de fichier : couleurs, polices, espacements)
automl/static/automl/charts.js (graphiques SVG sans dépendance)
automl/static/automl/app.js    (comportements)
Polices : Fraunces, IBM Plex Sans / Mono (Google Fonts, avec polices de secours système).

## Réutiliser un modèle sans Django
    python utiliser_modele.py modele.joblib nouvelles_donnees.csv

## Tests
    python manage.py test
