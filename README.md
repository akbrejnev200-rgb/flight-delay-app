# Flight Delay Intelligence Platform

Application Streamlit d'analyse et de prédiction des retards aériens aux États-Unis.

**[Voir la démo en ligne](https://flight-delay-app-xrr9auhhzwalgp66xvwabt.streamlit.app/)**

## Ce que fait l'application

- **Accueil** : indicateurs clés, carte des aéroports, évolution 2019-2023.
- **Exploration** : carte des routes, retards par compagnie, par heure et par jour.
- **Analyse approfondie** : corrélations, heatmaps, enseignements.
- **Prédiction** : estimation du risque qu'un vol arrive avec plus de 15 minutes de retard.

## Données

- Source : US Bureau of Transportation Statistics, échantillon de 50 000 vols (18 compagnies, 2019-2023).
- Nettoyage : vols annulés retirés, colonnes connues seulement après le vol retirées (causes de retard, heures de décollage et d'atterrissage), valeurs aberrantes filtrées. 48 536 vols conservés.
- Cible : retard à l'arrivée supérieur à 15 minutes (17,7 % des vols).

## Modèle et résultats

Random Forest (100 arbres, profondeur 10), 13 variables : retard au départ, compagnie, aéroports, distance, durée prévue, heure, jour, mois, saison. Découpage stratifié 80 / 20 (9 708 vols en test).

| Métrique | Modèle (jeu de test) | Règle simple : « retard au départ > 15 min » |
|---|---|---|
| Accuracy | 93,4 % | 92,7 % |
| Précision (classe « retardé ») | 92 % | 80 % |
| Rappel (classe « retardé ») | 69 % | 78 % |
| AUC-ROC | 0,913 | 0,922 (retard au départ seul) |

La règle simple est calculée sur l'ensemble des vols nettoyés, à titre de comparaison.

## Lecture des résultats

Le retard au départ explique à lui seul l'essentiel du retard à l'arrivée : la règle simple fait presque aussi bien que le modèle. Le modèle apporte surtout de la **précision** (moins de fausses alertes) au prix d'un rappel plus faible.

Le modèle est donc pertinent **une fois l'avion parti**, pour anticiper l'arrivée. Pour prédire un retard **avant le départ**, il faut le réentraîner sans la variable de retard au départ : c'est la prochaine étape du projet.

## Stack technique

Python, pandas, scikit-learn, Plotly, Streamlit

## Lancer le projet en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Le notebook `Retard_vol.ipynb` contient le nettoyage, l'analyse exploratoire et l'entraînement du modèle.
