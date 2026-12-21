import io
import tempfile

import numpy as np
import pandas as pd
from django.test import TestCase, override_settings

from .models import Dataset, TrainingRun, Prediction

TMP = tempfile.mkdtemp()


def csv_file(df, name):
    f = io.BytesIO(df.to_csv(index=False).encode())
    f.name = name
    return f


def make_classif(n=300, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        'id': range(n),
        'age': r.integers(1, 80, n).astype(float),
        'sexe': r.choice(['homme', 'femme'], n),
        'prix': r.normal(50, 20, n),
        'nom': [f'Personne {i}' for i in range(n)],
    })
    df['survie'] = np.where((df.sexe == 'femme') | (df.age < 12), 'oui', 'non')
    df.loc[r.choice(n, 30, replace=False), 'age'] = np.nan      # valeurs manquantes
    df.loc[r.choice(n, 20, replace=False), 'sexe'] = np.nan
    return df


@override_settings(MEDIA_ROOT=TMP)
class PipelineTest(TestCase):
    def upload(self, df, name='data.csv'):
        r = self.client.post('/', {'fichier': csv_file(df, name)})
        self.assertEqual(r.status_code, 302)
        return Dataset.objects.latest('id')

    def train(self, ds, cible, **extra):
        data = {'cible': cible, 'tache': 'auto', 'num_impute': 'median', 'scaling': 'standard',
                'dedup': 'on', 'test_size': 20, 'algos': ['linear', 'forest', 'tree']}
        data.update(extra)
        r = self.client.post(f'/datasets/{ds.id}/', data)
        self.assertEqual(r.status_code, 302, r.content[:300])
        return TrainingRun.objects.latest('id')

    def test_classification_complete(self):
        df = make_classif()
        ds = self.upload(df)
        self.assertEqual(ds.analyse['n_lignes'], 300)
        self.assertTrue(any('id' in a for a in ds.analyse['alertes']))
        self.assertEqual(self.client.get(f'/datasets/{ds.id}/').status_code, 200)

        run = self.train(ds, 'survie')
        self.assertEqual(run.tache, 'classification')
        self.assertEqual(run.modeles.count(), 3)
        best = run.modeles.get(meilleur=True)
        self.assertGreater(best.metriques['accuracy'], 0.9)
        self.assertEqual(self.client.get(f'/entrainements/{run.id}/').status_code, 200)
        self.assertEqual(self.client.get(f'/modeles/{best.id}/telecharger/').status_code, 200)

        # prédiction sur données SANS cible
        nouveau = df.drop(columns=['survie']).head(40)
        self.assertEqual(self.client.get(f'/modeles/{best.id}/predire/').status_code, 200)
        r = self.client.post(f'/modeles/{best.id}/predire/', {'fichier': csv_file(nouveau, 'new.csv')})
        self.assertEqual(r.status_code, 200)
        p = Prediction.objects.latest('id')
        out = pd.read_csv(p.fichier_sortie.path)
        self.assertEqual(len(out), 40)
        self.assertIn('prediction_survie', out.columns)
        acc = (out['prediction_survie'] == df['survie'].head(40).values).mean()
        self.assertGreater(acc, 0.9)
        self.assertEqual(self.client.get(f'/predictions/{p.id}/telecharger/').status_code, 200)

    def test_regression(self):
        r = np.random.default_rng(1)
        n = 250
        df = pd.DataFrame({'surface': r.uniform(20, 200, n), 'pieces': r.integers(1, 6, n),
                           'ville': r.choice(['Rabat', 'Fès', 'Casa'], n)})
        df['prix'] = df.surface * 1000 + df.pieces * 5000 + r.normal(0, 3000, n)
        ds = self.upload(df)
        run = self.train(ds, 'prix', algos=['linear', 'forest', 'knn', 'boosting'])
        self.assertEqual(run.tache, 'regression')
        self.assertGreater(run.modeles.get(meilleur=True).metriques['r2'], 0.9)
        self.assertEqual(self.client.get(f'/entrainements/{run.id}/').status_code, 200)
        best = run.modeles.get(meilleur=True)
        r = self.client.post(f'/modeles/{best.id}/predire/', {'fichier': csv_file(df.drop(columns=['prix']).head(10), 'n.csv')})
        self.assertEqual(r.status_code, 200)

    def test_erreurs(self):
        ds = self.upload(make_classif())
        # colonnes manquantes dans le fichier à prédire
        run = self.train(ds, 'survie', algos=['linear'])
        m = run.modeles.first()
        r = self.client.post(f'/modeles/{m.id}/predire/', {'fichier': csv_file(pd.DataFrame({'x': [1]}), 'bad.csv')}, follow=True)
        self.assertContains(r, 'Colonnes manquantes')
        # mauvais format
        r = self.client.post('/', {'fichier': csv_file(pd.DataFrame({'x': [1]}), 'a.pdf')}, follow=True)
        self.assertContains(r, 'Format non supporté')


@override_settings(MEDIA_ROOT=TMP)
class RedesignTest(TestCase):
    """Nouvelles fonctions de l'interface : analyse enrichie, ROC, hyperparamètres, registre…"""

    def setUp(self):
        self.df = make_classif()
        self.client.post('/', {'fichier': csv_file(self.df, 'data.csv')})
        self.ds = Dataset.objects.latest('id')

    def train(self, **extra):
        data = {'cible': 'survie', 'tache': 'auto', 'num_impute': 'median', 'scaling': 'standard',
                'encodage': 'onehot', 'dedup': 'on', 'test_size': 20, 'algos': ['linear', 'forest', 'svm'],
                'inclure_marker': '1', 'inclure': ['age', 'sexe', 'prix', 'nom', 'id']}
        data.update(extra)
        r = self.client.post(f'/datasets/{self.ds.id}/', data)
        self.assertEqual(r.status_code, 302, r.content[:300])
        return TrainingRun.objects.latest('id')

    def test_analyse_enrichie(self):
        a = self.ds.analyse
        self.assertIn('score', a['qualite'])
        self.assertIn('id', a['ignorees'])
        self.assertTrue(a['correlation']['colonnes'])
        age = next(c for c in a['colonnes'] if c['nom'] == 'age')
        self.assertEqual(len(age['hist']['counts']) + 1, len(age['hist']['edges']))
        self.assertIn('top_valeurs', next(c for c in a['colonnes'] if c['nom'] == 'sexe'))

    def test_pages_ok(self):
        for url in ('/', f'/datasets/{self.ds.id}/', '/modeles/'):
            self.assertEqual(self.client.get(url).status_code, 200, url)

    def test_roc_params_trace_exclusion(self):
        run = self.train(**{'hp_forest_n_estimators': '40', 'hp_forest_max_depth': '3'})
        # exclusion : 'prix' décoché dans la sélection de variables
        run2 = self.train(inclure=['age', 'sexe'])
        self.assertNotIn('prix', run2.rapport['colonnes_utilisees'])
        self.assertIn('prix', run2.rapport['exclues'])

        forest = run.modeles.get(nom_algo='Random Forest')
        self.assertEqual(forest.metriques['params'], {'n_estimators': 40, 'max_depth': 3})
        self.assertGreater(forest.metriques['auc'], 0.9)
        roc = forest.metriques['roc']
        self.assertTrue(roc['binaire'])
        self.assertEqual(len(roc['curves'][0]['fpr']), len(roc['curves'][0]['tpr']))
        svm = run.modeles.get(nom_algo='SVM (SVC)')
        self.assertIn('roc', svm.metriques)            # via decision_function
        self.assertTrue(any(t['etape'] == 'Doublons' for t in run.rapport['trace']))
        r = self.client.get(f'/entrainements/{run.id}/')
        self.assertContains(r, 'Traçabilité des données')
        self.assertContains(r, 'models-data')

    def test_regression_metriques(self):
        r = np.random.default_rng(3)
        df = pd.DataFrame({'x': r.uniform(0, 10, 200), 'z': r.normal(0, 1, 200)})
        df['y'] = df.x * 3 + r.normal(0, .5, 200)
        self.client.post('/', {'fichier': csv_file(df, 'reg.csv')})
        ds = Dataset.objects.latest('id')
        self.client.post(f'/datasets/{ds.id}/', {'cible': 'y', 'tache': 'auto', 'num_impute': 'mean', 'scaling': 'minmax',
                                                 'encodage': 'ordinal', 'test_size': 25, 'algos': ['linear', 'tree']})
        run = TrainingRun.objects.latest('id')
        m = run.modeles.first()
        self.assertEqual(run.tache, 'regression')
        for k in ('r2', 'mae', 'mse', 'rmse', 'scatter'):
            self.assertIn(k, m.metriques)

    def test_registre_et_raccourci_prediction(self):
        resp = self.client.get('/predire/')
        self.assertRedirects(resp, '/modeles/')          # aucun modèle : retour au registre
        run = self.train()
        self.assertContains(self.client.get('/modeles/'), 'Exporter')
        best = run.modeles.get(meilleur=True)
        self.assertRedirects(self.client.get('/predire/'), f'/modeles/{TrainedModel_latest()}/predire/')
        self.assertEqual(self.client.get(f'/modeles/{best.id}/predire/').status_code, 200)

    def test_ancien_dataset_complete(self):
        self.ds.analyse = {k: v for k, v in self.ds.analyse.items() if k not in ('correlation', 'qualite')}
        self.ds.save()
        r = self.client.get(f'/datasets/{self.ds.id}/')
        self.assertEqual(r.status_code, 200)
        self.ds.refresh_from_db()
        self.assertIn('correlation', self.ds.analyse)


def TrainedModel_latest():
    from .models import TrainedModel
    return TrainedModel.objects.order_by('-cree_le').first().id
