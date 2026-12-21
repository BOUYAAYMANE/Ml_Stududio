from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('datasets/<int:id>/', views.dataset_detail, name='dataset'),
    path('datasets/<int:id>/supprimer/', views.dataset_delete, name='dataset_delete'),
    path('entrainements/<int:id>/', views.run_detail, name='run'),
    path('modeles/', views.models_list, name='models'),                      # nouveau : registre
    path('modeles/<int:id>/telecharger/', views.model_download, name='model_download'),
    path('modeles/<int:id>/predire/', views.predict, name='predict'),
    path('predire/', views.predict_index, name='predict_index'),             # nouveau : raccourci
    path('predictions/<int:id>/telecharger/', views.prediction_download, name='prediction_download'),
]
