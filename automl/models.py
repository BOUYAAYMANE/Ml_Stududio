from django.db import models


class Dataset(models.Model):
    """Fichier de données importé par l'utilisateur (CSV / Excel)."""
    nom = models.CharField(max_length=200)
    fichier = models.FileField(upload_to='datasets/')
    analyse = models.JSONField(default=dict)          # résultat de l'analyse automatique
    cree_le = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-cree_le']

    def __str__(self):
        return self.nom


class TrainingRun(models.Model):
    """Un lancement d'entraînement : une cible, des options, plusieurs modèles comparés."""
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE, related_name='runs')
    cible = models.CharField(max_length=200)
    tache = models.CharField(max_length=20)            # classification / regression
    options = models.JSONField(default=dict)
    rapport = models.JSONField(default=dict)           # rapport de préparation des données
    cree_le = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-cree_le']

    def __str__(self):
        return f"{self.dataset.nom} → {self.cible}"


class TrainedModel(models.Model):
    """Un modèle entraîné + son fichier .joblib réutilisable."""
    run = models.ForeignKey(TrainingRun, on_delete=models.CASCADE, related_name='modeles')
    nom_algo = models.CharField(max_length=100)
    score = models.FloatField(default=0)               # score principal (F1 ou R²)
    metriques = models.JSONField(default=dict)
    temps = models.FloatField(default=0)               # durée d'entraînement en secondes
    fichier = models.FileField(upload_to='models/')
    meilleur = models.BooleanField(default=False)
    cree_le = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-score']

    def __str__(self):
        return f"{self.nom_algo} ({self.run})"


class Prediction(models.Model):
    """Résultat d'une prédiction sur un fichier sans label."""
    modele = models.ForeignKey(TrainedModel, on_delete=models.CASCADE, related_name='predictions')
    nom_entree = models.CharField(max_length=200)
    fichier_sortie = models.FileField(upload_to='predictions/')
    nb_lignes = models.PositiveIntegerField(default=0)
    cree_le = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-cree_le']
