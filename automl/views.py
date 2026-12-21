import os

import joblib
import pandas as pd
from django.contrib import messages
from django.core.files.base import ContentFile
from django.http import FileResponse
from django.shortcuts import render, redirect, get_object_or_404
from django.template.defaultfilters import filesizeformat
from django.urls import reverse

from . import services
from .models import Dataset, TrainingRun, TrainedModel, Prediction

EXTENSIONS = ('.csv', '.tsv', '.txt', '.xlsx', '.xls')
MAX_MO = 50


def _taille(f):
    try:
        return filesizeformat(f.size)
    except Exception:
        return '—'


def _main_metric(tache):
    return ('F1', 'f1') if tache == 'classification' else ('R²', 'r2')


# ------------------------------------------------------------------ A + B : espace de travail et import
def home(request):
    if request.method == 'POST' and request.FILES.get('fichier'):
        f = request.FILES['fichier']
        if not f.name.lower().endswith(EXTENSIONS):
            messages.error(request, "Format non supporté (CSV ou Excel uniquement).")
            return redirect('home')
        if f.size > MAX_MO * 1024 * 1024:
            messages.error(request, f"Fichier trop volumineux (max {MAX_MO} Mo).")
            return redirect('home')
        ds = Dataset(nom=f.name, fichier=f)
        ds.save()
        try:
            ds.analyse = services.analyze(services.read_table(ds.fichier.path))
            ds.save()
        except Exception as e:
            ds.fichier.delete(save=False)
            ds.delete()
            messages.error(request, f"Lecture impossible : {e}")
            return redirect('home')
        return redirect('dataset', id=ds.id)

    datasets = list(Dataset.objects.all()[:10])
    runs = list(TrainingRun.objects.select_related('dataset').prefetch_related('modeles')[:10])
    for r in runs:
        r.best = max(r.modeles.all(), key=lambda m: m.score, default=None)
        r.metrique = _main_metric(r.tache)[0]
    recents = list(TrainedModel.objects.select_related('run__dataset').order_by('-cree_le')[:6])
    for m in recents:
        m.metrique = _main_metric(m.run.tache)[0]

    activite = [{'date': d.cree_le, 'type': 'Dataset', 'titre': d.nom, 'url': reverse('dataset', args=[d.id]),
                 'detail': f"{d.analyse.get('n_lignes', '?')} × {d.analyse.get('n_colonnes', '?')}"} for d in datasets[:6]]
    activite += [{'date': r.cree_le, 'type': 'Expérience', 'titre': f"{r.dataset.nom} → {r.cible}",
                  'url': reverse('run', args=[r.id]),
                  'detail': f"{r.best.nom_algo} · {r.metrique} {r.best.score:.3f}" if r.best else r.tache} for r in runs[:6]]
    activite += [{'date': p.cree_le, 'type': 'Prédiction', 'titre': p.nom_entree,
                  'url': reverse('predict', args=[p.modele_id]),
                  'detail': f"{p.nb_lignes} lignes"} for p in Prediction.objects.all()[:6]]
    activite.sort(key=lambda a: a['date'], reverse=True)

    return render(request, 'automl/home.html', {
        'datasets': datasets, 'runs': runs, 'recents': recents, 'activite': activite[:8],
        'stats': {'datasets': Dataset.objects.count(), 'runs': TrainingRun.objects.count(),
                  'modeles': TrainedModel.objects.count(), 'predictions': Prediction.objects.count()},
        'dernier': datasets[0] if datasets else None,
    })


# ------------------------------------------------------------------ C + D + E : analyse, préparation, expérience
def dataset_detail(request, id):
    ds = get_object_or_404(Dataset, id=id)
    if 'correlation' not in ds.analyse:       # datasets importés avec l'ancienne version : on complète l'analyse
        try:
            ds.analyse = services.analyze(services.read_table(ds.fichier.path))
            ds.save(update_fields=['analyse'])
        except Exception:
            pass
    cols = [c['nom'] for c in ds.analyse['colonnes']]

    if request.method == 'POST':
        algos = [a for a in request.POST.getlist('algos') if a in services.ALGOS]
        try:
            if not algos:
                raise ValueError("Choisissez au moins un algorithme.")
            opts = {
                'cible': request.POST.get('cible'),
                'tache': request.POST.get('tache', 'auto'),
                'num_impute': request.POST.get('num_impute', 'median'),
                'scaling': request.POST.get('scaling', 'standard'),
                'encodage': request.POST.get('encodage', 'onehot'),
                'dedup': request.POST.get('dedup') == 'on',
                'test_size': min(max(int(request.POST.get('test_size', 20)), 10), 40) / 100,
                'algos': algos,
                'params': services.parse_params(request.POST),
            }
            if opts['tache'] not in ('auto', 'classification', 'regression'):
                opts['tache'] = 'auto'
            if opts['num_impute'] not in ('median', 'mean', 'most_frequent'):
                opts['num_impute'] = 'median'
            if opts['scaling'] not in ('standard', 'minmax', 'none'):
                opts['scaling'] = 'standard'
            if opts['encodage'] not in ('onehot', 'ordinal'):
                opts['encodage'] = 'onehot'
            if request.POST.get('inclure_marker'):     # sélection de variables faite dans l'interface
                inclus = set(request.POST.getlist('inclure'))
                opts['exclure'] = [c for c in cols if c != opts['cible'] and c not in inclus]
            run = services.train_run(ds, opts)
            return redirect('run', id=run.id)
        except ValueError as e:
            messages.error(request, str(e))
            return redirect('dataset', id=ds.id)

    algos = []
    for k, v in services.ALGOS.items():
        algos.append({'key': k, 'nom_c': v['classification'], 'nom_r': v['regression'], 'desc': v['desc'],
                      'vitesse': v['vitesse'], 'lisibilite': v['lisibilite'], 'puissance': v['puissance'],
                      'params': services.HYPERPARAMS.get(k, [])})
    return render(request, 'automl/dataset.html', {
        'ds': ds, 'a': ds.analyse, 'cols': cols, 'default_target': cols[-1], 'algos': algos,
        'taille': _taille(ds.fichier), 'runs': ds.runs.all(),
    })


def dataset_delete(request, id):
    ds = get_object_or_404(Dataset, id=id)
    if request.method == 'POST':
        for run in ds.runs.all():
            for m in run.modeles.all():
                m.fichier.delete(save=False)
        ds.fichier.delete(save=False)
        ds.delete()
        messages.success(request, "Dataset supprimé.")
    return redirect('home')


# ------------------------------------------------------------------ F : évaluation et comparaison
def run_detail(request, id):
    run = get_object_or_404(TrainingRun, id=id)
    modeles = list(run.modeles.all())
    best = next((m for m in modeles if m.meilleur), modeles[0])
    label, main = _main_metric(run.tache)
    payload = []
    for m in modeles:   # écart train/test > 0.1 => signe de surapprentissage
        m.surapprentissage = (m.metriques.get('train_score') or 0) - (m.metriques.get(main) or 0) > 0.1
        payload.append({
            'id': m.id, 'nom': m.nom_algo, 'score': m.score, 'temps': m.temps, 'meilleur': m.meilleur,
            'm': m.metriques, 'surapprentissage': m.surapprentissage,
            'download': reverse('model_download', args=[m.id]), 'predict': reverse('predict', args=[m.id]),
            'fichier': os.path.basename(m.fichier.name), 'taille': _taille(m.fichier),
            'date': m.cree_le.strftime('%d/%m/%Y %H:%M'),
        })
    return render(request, 'automl/run.html', {
        'run': run, 'modeles': modeles, 'best': best, 'rapport': run.rapport,
        'payload': {'task': run.tache, 'cible': run.cible, 'label': label, 'main': main, 'modeles': payload},
        'metrique': label, 'main': main,
    })


# ------------------------------------------------------------------ G : registre des modèles
def models_list(request):
    items = []
    for m in TrainedModel.objects.select_related('run__dataset').order_by('-cree_le'):
        label, main = _main_metric(m.run.tache)
        items.append({'m': m, 'label': label, 'secondaire': m.metriques.get('accuracy') if main == 'f1'
                      else m.metriques.get('rmse'), 'sec_label': 'Accuracy' if main == 'f1' else 'RMSE',
                      'taille': _taille(m.fichier), 'fichier': os.path.basename(m.fichier.name)})
    return render(request, 'automl/models.html', {'items': items})


def model_download(request, id):
    m = get_object_or_404(TrainedModel, id=id)
    nom = f"modele_{m.nom_algo.split(' ')[0].lower()}_{m.run.cible}.joblib".replace(' ', '_')
    return FileResponse(m.fichier.open('rb'), as_attachment=True, filename=nom)


# ------------------------------------------------------------------ H : inférence
def predict_index(request):
    m = TrainedModel.objects.order_by('-cree_le').first()
    if m is None:
        messages.info(request, "Entraînez d'abord un modèle : il apparaîtra ici pour faire des prédictions.")
        return redirect('models')
    return redirect('predict', id=m.id)


def predict(request, id):
    modele = get_object_or_404(TrainedModel.objects.select_related('run__dataset'), id=id)
    bundle = joblib.load(modele.fichier.path)
    ctx = {
        'modele': modele, 'features': bundle['features'], 'target': bundle['target'], 'task': bundle['task'],
        'metrique': _main_metric(modele.run.tache)[0],
        'tous': TrainedModel.objects.select_related('run__dataset').order_by('-cree_le'),
        'historique': modele.predictions.all()[:6],
        'taille': _taille(modele.fichier),
    }

    if request.method == 'POST' and request.FILES.get('fichier'):
        f = request.FILES['fichier']
        try:
            df = services.read_table(f, f.name)
            out = services.predict_df(bundle, df)
        except ValueError as e:
            messages.error(request, str(e))
            return redirect('predict', id=modele.id)
        except Exception as e:
            messages.error(request, f"Erreur pendant la prédiction : {e}")
            return redirect('predict', id=modele.id)

        pred = Prediction(modele=modele, nom_entree=f.name, nb_lignes=len(out))
        pred.fichier_sortie.save(f"predictions_{modele.id}.csv",
                                 ContentFile(out.to_csv(index=False).encode('utf-8-sig')), save=False)
        pred.save()

        col = f"prediction_{bundle['target']}"
        if bundle['task'] == 'classification':
            total = len(out) or 1
            repartition = [[str(k), int(v), round(v / total * 100)] for k, v in out[col].value_counts().items()]
        else:
            repartition = [['Minimum', round(float(out[col].min()), 3), 0], ['Moyenne', round(float(out[col].mean()), 3), 0],
                           ['Maximum', round(float(out[col].max()), 3), 0]]
        head = out.head(15)
        cols_out = list(head.columns)
        hl = [i for i, c in enumerate(cols_out) if c in (col, 'confiance')]   # colonnes à surligner
        ctx.update(pred=pred, repartition=repartition, col=col,
                   colonnes=cols_out, hl=hl,
                   lignes=[['' if pd.isna(v) else str(v) for v in r] for r in head.itertuples(index=False)])
    return render(request, 'automl/predict.html', ctx)


def prediction_download(request, id):
    p = get_object_or_404(Prediction, id=id)
    return FileResponse(p.fichier_sortie.open('rb'), as_attachment=True, filename=f"predictions_{p.id}.csv")
