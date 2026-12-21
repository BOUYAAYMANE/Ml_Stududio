"""
Toute la logique Machine Learning du projet (indépendante des vues Django) :
  1. read_table      : lecture CSV / Excel
  2. analyze         : analyse automatique des données
  3. drop_useless    : nettoyage (colonnes inutiles)
  4. train_run       : préparation + entraînement + évaluation + sauvegarde .joblib
  5. predict_df      : prédiction sur des données sans label
"""
import io
import time
import csv

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from django.core.files.base import ContentFile
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, auc as auc_fn, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .models import TrainingRun, TrainedModel

# ---------------------------------------------------------------- catalogue des algorithmes
ALGOS = {
    'linear':   {'classification': 'Régression logistique', 'regression': 'Régression linéaire',
                 'desc': 'Une frontière linéaire. Simple, rapide, point de départ idéal.',
                 'vitesse': 4, 'lisibilite': 4, 'puissance': 2},
    'tree':     {'classification': 'Arbre de décision', 'regression': 'Arbre de décision',
                 'desc': 'Des règles « si… alors… » qu\'on peut lire et expliquer.',
                 'vitesse': 4, 'lisibilite': 4, 'puissance': 2},
    'forest':   {'classification': 'Random Forest', 'regression': 'Random Forest',
                 'desc': 'Une forêt d\'arbres qui votent. Robuste, peu de réglages.',
                 'vitesse': 3, 'lisibilite': 2, 'puissance': 4},
    'boosting': {'classification': 'Gradient Boosting', 'regression': 'Gradient Boosting',
                 'desc': 'Des arbres successifs qui corrigent les erreurs des précédents.',
                 'vitesse': 2, 'lisibilite': 2, 'puissance': 4},
    'knn':      {'classification': 'KNN (k plus proches voisins)', 'regression': 'KNN (k plus proches voisins)',
                 'desc': 'Décide en comparant avec les exemples les plus proches.',
                 'vitesse': 3, 'lisibilite': 3, 'puissance': 3},
    'svm':      {'classification': 'SVM (SVC)', 'regression': 'SVM (SVR)',
                 'desc': 'Séparateur à marge maximale. Lent au-delà de 20 000 lignes.',
                 'vitesse': 1, 'lisibilite': 1, 'puissance': 3},
}

# Hyperparamètres exposés dans l'interface (None = valeur par défaut de scikit-learn)
HYPERPARAMS = {
    'linear': [dict(name='C', label='C · régularisation inverse', kind='float', min=0.001, max=1000, default=1.0,
                    tasks=['classification'])],
    'tree': [dict(name='max_depth', label='Profondeur max', kind='int', min=1, max=50, default=None)],
    'forest': [dict(name='n_estimators', label='Nombre d\'arbres', kind='int', min=10, max=500, default=150),
               dict(name='max_depth', label='Profondeur max', kind='int', min=1, max=50, default=None)],
    'boosting': [dict(name='n_estimators', label='Nombre d\'étapes', kind='int', min=10, max=500, default=100),
                 dict(name='learning_rate', label='Taux d\'apprentissage', kind='float', min=0.01, max=1, default=0.1)],
    'knn': [dict(name='n_neighbors', label='Voisins (k)', kind='int', min=1, max=50, default=5)],
    'svm': [dict(name='C', label='C · régularisation', kind='float', min=0.01, max=1000, default=1.0)],
}


def parse_params(post):
    """Lit les champs hp_<algo>_<param> du formulaire (valeurs bornées) -> {algo: {param: valeur}}."""
    out = {}
    for algo, plist in HYPERPARAMS.items():
        for p in plist:
            raw = (post.get(f"hp_{algo}_{p['name']}") or '').strip().replace(',', '.')
            if not raw:
                continue
            try:
                v = float(raw) if p['kind'] == 'float' else int(float(raw))
            except ValueError:
                continue
            out.setdefault(algo, {})[p['name']] = min(max(v, p['min']), p['max'])
    return out


def make_estimator(key, task, params=None):
    p = params or {}
    cls = task == 'classification'
    if key == 'linear':
        return LogisticRegression(max_iter=1000, C=p.get('C', 1.0)) if cls else LinearRegression()
    if key == 'tree':
        md = p.get('max_depth')
        return (DecisionTreeClassifier(max_depth=md, random_state=42) if cls
                else DecisionTreeRegressor(max_depth=md, random_state=42))
    if key == 'forest':
        kw = dict(n_estimators=p.get('n_estimators', 150), max_depth=p.get('max_depth'), random_state=42, n_jobs=-1)
        return RandomForestClassifier(**kw) if cls else RandomForestRegressor(**kw)
    if key == 'boosting':
        kw = dict(n_estimators=p.get('n_estimators', 100), learning_rate=p.get('learning_rate', 0.1), random_state=42)
        return GradientBoostingClassifier(**kw) if cls else GradientBoostingRegressor(**kw)
    if key == 'knn':
        k = p.get('n_neighbors', 5)
        return KNeighborsClassifier(n_neighbors=k) if cls else KNeighborsRegressor(n_neighbors=k)
    if key == 'svm':
        return SVC(C=p.get('C', 1.0)) if cls else SVR(C=p.get('C', 1.0))
    raise ValueError(f"Algorithme inconnu : {key}")


# ---------------------------------------------------------------- utilitaires
def py(v):
    """Convertit les types numpy en types Python compatibles JSON (NaN -> None)."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if (np.isnan(v) or np.isinf(v)) else round(float(v), 4)
    return v


def is_num(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def read_table(source, name=None):
    """Lit un CSV (séparateur et encodage détectés) ou un fichier Excel.
    `source` : chemin (str) ou fichier envoyé (UploadedFile)."""
    name = (name or str(source)).lower()
    if hasattr(source, 'read'):
        if hasattr(source, 'seek'):
            source.seek(0)
        raw = source.read()
    else:
        with open(source, 'rb') as fh:
            raw = fh.read()

    if name.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(io.BytesIO(raw))
    else:
        df, last = None, None
        for enc in ('utf-8-sig', 'latin-1'):
            try:
                text = raw.decode(enc)
            except UnicodeDecodeError as e:
                last = e
                continue
            for sep in (None, ','):            # None = détection automatique (; , tabulation…)
                try:
                    df = pd.read_csv(io.StringIO(text), sep=sep, engine='python')
                    break
                except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
                    last = e
            if df is not None:
                break
        if df is None:
            raise ValueError(f"Impossible de lire le fichier : {last}")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def normalize_cats(X):
    """Les colonnes texte/booléennes sont converties en str (les NaN restent des NaN)."""
    X = X.copy()
    for c in X.columns:
        if not is_num(X[c]):
            X[c] = X[c].where(X[c].isna(), X[c].astype(str))
    return X


# ---------------------------------------------------------------- 1. analyse
def drop_useless(X):
    """Retourne (X nettoyé, liste [(colonne, raison)])."""
    dropped, keep, n = [], [], len(X)
    for c in X.columns:
        s = X[c]
        low = c.lower()
        if low in ('id', 'index', 'unnamed: 0') or low.endswith('_id'):
            dropped.append((c, "identifiant (n'apporte pas d'information)"))
        elif s.isna().mean() > 0.6:
            dropped.append((c, "plus de 60 % de valeurs manquantes"))
        elif s.nunique() <= 1:
            dropped.append((c, "colonne constante"))
        elif not is_num(s) and n and s.nunique() / n > 0.9 and s.nunique() > 20:
            dropped.append((c, "texte unique par ligne (nom, identifiant…)"))
        else:
            keep.append(c)
    return X[keep], dropped


def histogram(s, bins=12):
    s = pd.to_numeric(s, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return None
    counts, edges = np.histogram(s, bins=min(bins, max(1, int(s.nunique()))))
    return {'edges': [py(e) for e in edges], 'counts': [int(c) for c in counts]}


def analyze(df):
    cols = []
    for c in df.columns:
        s = df[c]
        num = is_num(s)
        info = {'nom': c, 'type': 'numérique' if num else 'catégorielle', 'dtype': str(s.dtype),
                'manquants': int(s.isna().sum()), 'pct_manquants': round(float(s.isna().mean()) * 100, 1),
                'uniques': int(s.nunique())}
        if num and s.notna().any():
            info.update(min=py(s.min()), max=py(s.max()), moyenne=py(s.mean()), ecart=py(s.std()),
                        mediane=py(s.median()), hist=histogram(s))
        else:
            mode = s.mode()
            info['top'] = str(mode.iloc[0]) if len(mode) else ''
        if not num or info['uniques'] <= 30:      # valeurs les plus fréquentes (aussi utile pour une cible)
            info['top_valeurs'] = [[str(k), int(v)] for k, v in s.value_counts().head(12).items()]
        cols.append(info)

    _, dropped = drop_useless(df)
    n_num = sum(1 for c in cols if c['type'] == 'numérique')
    n_rows = int(len(df))
    n_dup = int(df.duplicated().sum())
    pct_na = round(float(df.isna().mean().mean()) * 100, 2)

    # corrélations (variables numériques, 12 max)
    corr = None
    numc = [c['nom'] for c in cols if c['type'] == 'numérique' and c['uniques'] > 1][:12]
    if len(numc) >= 2:
        cm = df[numc].corr()
        pairs = sorted(((numc[i], numc[j], cm.iloc[i, j]) for i in range(len(numc)) for j in range(i + 1, len(numc))
                        if pd.notna(cm.iloc[i, j])), key=lambda t: -abs(t[2]))[:6]
        corr = {'colonnes': numc, 'matrice': [[py(v) for v in row] for row in cm.values],
                'paires': [[a, b, py(r)] for a, b, r in pairs]}

    completude = round(100 - pct_na, 1)
    unicite = round(100 - (n_dup / n_rows * 100 if n_rows else 0), 1)
    exploitables = round((len(cols) - len(dropped)) / len(cols) * 100, 1) if cols else 0
    head = df.head(10)
    return {
        'n_lignes': n_rows, 'n_colonnes': int(df.shape[1]),
        'n_doublons': n_dup, 'pct_manquants': pct_na,
        'n_numeriques': n_num, 'n_categorielles': len(cols) - n_num,
        'colonnes': cols,
        'alertes': [f"« {c} » sera ignorée : {r}" for c, r in dropped],
        'ignorees': [c for c, _ in dropped],
        'qualite': {'completude': completude, 'unicite': unicite, 'exploitables': exploitables,
                    'score': round((completude + unicite + exploitables) / 3)},
        'correlation': corr or {'colonnes': [], 'matrice': [], 'paires': []},
        'apercu': {'colonnes': list(head.columns),
                   'lignes': [['' if pd.isna(v) else str(v) for v in r] for r in head.itertuples(index=False)]},
    }


def detect_task(y):
    """Cible numérique avec beaucoup de valeurs distinctes -> régression, sinon classification."""
    return 'regression' if is_num(y) and y.nunique() > 15 else 'classification'


# ---------------------------------------------------------------- 2. entraînement
def build_preprocessor(X, opts):
    num_cols = [c for c in X.columns if is_num(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    steps = [('imputer', SimpleImputer(strategy=opts['num_impute']))]
    if opts['scaling'] == 'standard':
        steps.append(('scaler', StandardScaler()))
    elif opts['scaling'] == 'minmax':
        steps.append(('scaler', MinMaxScaler()))

    if opts.get('encodage') == 'ordinal':
        encoder = ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    else:
        encoder = ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', max_categories=20,
                                           sparse_output=False))
    cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), encoder])
    transformers = []
    if num_cols:
        transformers.append(('num', Pipeline(steps), num_cols))
    if cat_cols:
        transformers.append(('cat', cat_pipe, cat_cols))
    return ColumnTransformer(transformers, remainder='drop'), num_cols, cat_cols


def top_importances(pipe):
    """Les 10 variables les plus influentes (si le modèle le permet)."""
    try:
        names = pipe.named_steps['prep'].get_feature_names_out()
        m = pipe.named_steps['model']
        if hasattr(m, 'feature_importances_'):
            imp = m.feature_importances_
        elif hasattr(m, 'coef_'):
            imp = np.abs(np.atleast_2d(m.coef_)).mean(axis=0)
        else:
            return []
        idx = np.argsort(imp)[::-1][:10]
        mx = float(imp[idx[0]]) or 1.0
        return [[str(names[i]).split('__', 1)[-1], round(float(imp[i]), 4), round(float(imp[i]) / mx * 100)]
                for i in idx]
    except Exception:
        return []


def roc_data(pipe, X_te, y_te):
    """Courbes ROC (une par classe en multi-classes, one-vs-rest) + AUC. None si indisponible."""
    try:
        m = pipe.named_steps['model']
        classes = list(m.classes_)
        if len(classes) > 8:
            return None
        Xt = pipe.named_steps['prep'].transform(X_te)
        if hasattr(m, 'predict_proba'):
            S = m.predict_proba(Xt)
        elif hasattr(m, 'decision_function'):
            S = m.decision_function(Xt)
            if S.ndim == 1:
                S = np.column_stack([-S, S])
        else:
            return None
        y = np.asarray(y_te)
        curves, aucs = [], []
        for k in ([1] if len(classes) == 2 else range(len(classes))):
            yk = (y == classes[k]).astype(int)
            if yk.sum() == 0 or yk.sum() == len(yk):
                continue
            fpr, tpr, _ = roc_curve(yk, S[:, k])
            a = float(auc_fn(fpr, tpr))
            idx = np.linspace(0, len(fpr) - 1, min(len(fpr), 60)).astype(int)
            curves.append({'label': str(classes[k]), 'auc': round(a, 4),
                           'fpr': [round(float(v), 4) for v in fpr[idx]], 'tpr': [round(float(v), 4) for v in tpr[idx]]})
            aucs.append(a)
        if not curves:
            return None
        return {'curves': curves, 'auc': round(float(np.mean(aucs)), 4), 'binaire': len(classes) == 2}
    except Exception:
        return None


def evaluate(pipe, task, X_tr, y_tr, X_te, y_te):
    pred, pred_tr = pipe.predict(X_te), pipe.predict(X_tr)
    if task == 'classification':
        m = {
            'accuracy': accuracy_score(y_te, pred),
            'precision': precision_score(y_te, pred, average='weighted', zero_division=0),
            'recall': recall_score(y_te, pred, average='weighted', zero_division=0),
            'f1': f1_score(y_te, pred, average='weighted', zero_division=0),
            'train_score': f1_score(y_tr, pred_tr, average='weighted', zero_division=0),
        }
        labels = list(pipe.named_steps['model'].classes_)
        if len(labels) <= 15:
            cm = confusion_matrix(y_te, pred, labels=labels)
            mx = cm.max() or 1
            m['confusion'] = [{'label': str(l), 'cells': [{'v': int(v), 'a': round(v / mx, 2)} for v in row]}
                              for l, row in zip(labels, cm)]
            m['confusion_labels'] = [str(l) for l in labels]
        roc = roc_data(pipe, X_te, y_te)
        if roc:
            m['roc'] = roc
            m['auc'] = roc['auc']
        main = m['f1']
    else:
        mse = float(mean_squared_error(y_te, pred))
        m = {'r2': r2_score(y_te, pred), 'mae': mean_absolute_error(y_te, pred), 'mse': mse,
             'rmse': float(np.sqrt(mse)), 'train_score': r2_score(y_tr, pred_tr)}
        yt, pr = np.asarray(y_te), np.asarray(pred)
        idx = np.linspace(0, len(yt) - 1, min(150, len(yt))).astype(int)
        m['scatter'] = [[py(yt[i]), py(pr[i])] for i in idx]
        main = m['r2']
    m = {k: (py(v) if not isinstance(v, (list, dict)) else v) for k, v in m.items()}
    m['importances'] = top_importances(pipe)
    return m, float(main)


def train_run(dataset, opts):
    df = read_table(dataset.fichier.path)
    target = opts['cible']
    if target not in df.columns:
        raise ValueError("La colonne cible n'existe pas.")
    n_initial, n_cols_initial = len(df), df.shape[1]

    # --- nettoyage des lignes
    df = df.dropna(subset=[target])
    n_sans_cible = n_initial - len(df)
    n_avant_dedup = len(df)
    if opts['dedup']:
        df = df.drop_duplicates()
    n_doublons = n_avant_dedup - len(df)
    y, X = df[target], df.drop(columns=[target])

    task = opts['tache'] if opts['tache'] != 'auto' else detect_task(y)
    n_avant_classes = len(X)
    if task == 'regression':
        y = pd.to_numeric(y, errors='coerce')
        ok = y.notna()
        X, y = X[ok], y[ok]
    else:
        if y.nunique() > 50:
            raise ValueError("Trop de classes (> 50) pour une classification : la cible est sûrement numérique continue. "
                             "Choisissez « Régression ».")
        if not is_num(y):
            y = y.astype(str)
        vc = y.value_counts()
        rares = vc[vc < 2].index
        if len(rares):
            ok = ~y.isin(rares)
            X, y = X[ok], y[ok]
        if y.nunique() < 2:
            raise ValueError("La cible doit contenir au moins 2 classes.")
    n_rares = n_avant_classes - len(X)
    if len(X) < 20:
        raise ValueError("Pas assez de lignes exploitables (minimum 20).")

    # --- nettoyage des colonnes (automatique + sélection de l'utilisateur)
    exclues = [c for c in opts.get('exclure', []) if c in X.columns]
    X = X.drop(columns=exclues)
    X, dropped = drop_useless(X)
    if X.shape[1] == 0:
        raise ValueError("Aucune colonne exploitable pour prédire la cible.")
    X = normalize_cats(X)

    # --- découpage train / test
    test_size = opts['test_size']
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y if task == 'classification' else None)
    except ValueError:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)

    prep, num_cols, cat_cols = build_preprocessor(X, opts)
    na_num = int(X[num_cols].isna().sum().sum()) if num_cols else 0
    na_cat = int(X[cat_cols].isna().sum().sum()) if cat_cols else 0
    scal = {'standard': 'StandardScaler (moyenne 0, écart-type 1)', 'minmax': 'MinMaxScaler (0 à 1)',
            'none': 'aucune'}[opts['scaling']]
    imp = {'median': 'médiane', 'mean': 'moyenne', 'most_frequent': 'valeur la plus fréquente'}[opts['num_impute']]

    skipped, n_features = [], None
    run = TrainingRun.objects.create(dataset=dataset, cible=target, tache=task, options=opts)
    results = []
    for key in opts['algos']:
        if key == 'svm' and len(X_tr) > 20000:
            skipped.append("SVM ignoré : trop de lignes (> 20 000), entraînement trop long.")
            continue
        name = ALGOS[key][task]
        params = opts.get('params', {}).get(key, {})
        pipe = Pipeline([('prep', clone(prep)), ('model', make_estimator(key, task, params))])
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        duree = round(time.perf_counter() - t0, 2)
        if n_features is None:
            n_features = len(pipe.named_steps['prep'].get_feature_names_out())
        metrics, score = evaluate(pipe, task, X_tr, y_tr, X_te, y_te)
        metrics['params'] = params

        bundle = {'pipeline': pipe, 'features': list(X.columns), 'target': target, 'task': task,
                  'algo': name, 'classes': [str(c) for c in getattr(pipe.named_steps['model'], 'classes_', [])],
                  'sklearn_version': sklearn.__version__}
        buf = io.BytesIO()
        joblib.dump(bundle, buf)
        tm = TrainedModel(run=run, nom_algo=name, score=score, metriques=metrics, temps=duree)
        tm.fichier.save(f"{key}_{run.id}.joblib", ContentFile(buf.getvalue()), save=False)
        tm.save()
        results.append(tm)

    if not results:
        run.delete()
        raise ValueError("Aucun modèle n'a pu être entraîné.")
    best = max(results, key=lambda m: m.score)
    best.meilleur = True
    best.save(update_fields=['meilleur'])

    def step(etape, detail, impact, actif=True):
        return {'etape': etape, 'detail': detail, 'impact': impact, 'actif': actif}

    trace = [
        step('Chargement', f"{n_initial} lignes · {n_cols_initial} colonnes", ''),
        step('Valeur cible', f"Lignes sans « {target} » retirées",
             f"−{n_sans_cible} lignes" if n_sans_cible else 'aucune', bool(n_sans_cible)),
        step('Doublons', 'Lignes identiques retirées' if opts['dedup'] else 'Conservés',
             f"−{n_doublons} lignes" if n_doublons else ('aucun' if opts['dedup'] else '—'), bool(n_doublons)),
    ]
    if n_rares:
        trace.append(step('Classes rares', 'Classes à 1 seul exemple retirées', f"−{n_rares} lignes"))
    ecartees = len(dropped) + len(exclues)
    trace += [
        step('Sélection de variables',
             f"{len(exclues)} exclue(s) par vous · {len(dropped)} ignorée(s) automatiquement",
             f"{X.shape[1]} variables retenues", bool(ecartees)),
        step('Valeurs manquantes numériques', f"Remplacées par la {imp}", f"{na_num} cellules", na_num > 0),
        step('Valeurs manquantes catégorielles', 'Remplacées par la valeur la plus fréquente',
             f"{na_cat} cellules", na_cat > 0),
        step('Encodage', 'Ordinal (une valeur entière par modalité)' if opts.get('encodage') == 'ordinal'
             else 'One-Hot (colonnes 0/1, 20 modalités max)',
             f"{len(cat_cols)} variable(s)", bool(cat_cols)),
        step('Normalisation', scal, f"{len(num_cols)} variable(s)", opts['scaling'] != 'none' and bool(num_cols)),
        step('Découpage', f"{round((1 - test_size) * 100)} % entraînement / {round(test_size * 100)} % test",
             f"{len(X_tr)} / {len(X_te)} lignes"),
    ]
    if n_features:
        trace.append(step('Matrice finale', 'Variables après transformation', f"{n_features} colonnes"))

    run.rapport = {
        'n_initial': n_initial, 'n_utilisees': int(len(X)), 'n_train': int(len(X_tr)), 'n_test': int(len(X_te)),
        'colonnes_utilisees': list(X.columns), 'n_num': len(num_cols), 'n_cat': len(cat_cols),
        'n_features': n_features, 'exclues': exclues,
        'supprimees': [[c, r] for c, r in dropped], 'ignores': skipped,
        'classes': sorted(map(str, y.unique())) if task == 'classification' else [],
        'trace': trace,
        'etapes': [
            f"Lignes sans valeur cible supprimées{' + doublons supprimés' if opts['dedup'] else ''}",
            f"Colonnes inutiles supprimées : {len(dropped)}",
            f"Valeurs manquantes numériques remplacées par la {imp}",
            "Valeurs manquantes catégorielles remplacées par la valeur la plus fréquente",
            f"Normalisation des variables numériques : {scal}",
            "Variables catégorielles encodées",
            f"Découpage : {round((1 - test_size) * 100)} % entraînement / {round(test_size * 100)} % test",
        ],
    }
    run.save(update_fields=['rapport'])
    return run


# ---------------------------------------------------------------- 3. prédiction
def predict_df(bundle, df):
    """Ajoute la colonne de prédiction (et la confiance) à un DataFrame sans label."""
    feats, target = bundle['features'], bundle['target']
    missing = [c for c in feats if c not in df.columns]
    if missing:
        raise ValueError("Colonnes manquantes dans le fichier : " + ", ".join(missing))
    X = normalize_cats(df[feats])
    pipe = bundle['pipeline']
    out = df.copy()
    out[f'prediction_{target}'] = pipe.predict(X)
    if bundle['task'] == 'classification' and hasattr(pipe, 'predict_proba'):
        try:
            out['confiance'] = np.round(pipe.predict_proba(X).max(axis=1), 4)
        except Exception:
            pass
    return out
