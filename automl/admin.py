from django.contrib import admin
from .models import Dataset, TrainingRun, TrainedModel, Prediction

admin.site.register(Dataset)
admin.site.register(TrainingRun)
admin.site.register(TrainedModel)
admin.site.register(Prediction)
