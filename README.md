# Flight Delay Intelligence Platform

Application Streamlit d'analyse et de prédiction des retards aériens aux États-Unis.

**[Voir la démo en ligne](https://flight-delay-app-xrr9auhhzwalgp66xvwabt.streamlit.app/)**

## Ce que fait l'application

- **Accueil** : indicateurs clés, carte des aéroports, évolution 2019-2023.
- **Exploration** : carte des routes, retards par compagnie, par heure et par jour.
- **Analyse approfondie** : corrélations, heatmaps, enseignements.
- **Prédiction** : risque qu'un vol arrive avec plus de 15 minutes de retard, avant le départ ou une fois l'avion parti.

## Données

- Source : US Bureau of Transportation Statistics, échantillon de 50 000 vols (18 compagnies, 2019-2023).
- Nettoyage : vols annulés retirés, colonnes connues seulement après le vol retirées (causes de retard, heures de décollage et d'atterrissage), valeurs aberrantes filtrées. 48 536 vols conservés.
- Cible : retard à l'arrivée supérieur à 15 minutes (17,7 % des vols).

## Deux modèles, deux usages

Le retard au départ explique l'essentiel du retard à l'arrivée, mais il n'est connu qu'une fois l'avion parti. L'application propose donc deux modèles Random Forest, choisis selon que le vol est parti ou non.

| Métrique (jeu de test, 9 708 vols, 17,7 % de retards) | Vol parti (avec retard au départ) | Avant le départ |
|---|---|---|
| AUC-ROC | 0,913 | 0,633 |
| Retards détectés (rappel) | 69 % | 44 % |
| Précision quand le modèle annonce un retard | 92 % | 27 % |
| F1 (classe « retardé ») | 0,79 | 0,33 |

- **Vol parti** : 13 variables, dont le retard au départ. Il sert à anticiper l'heure d'arrivée.
- **Avant le départ** : mêmes variables sans le retard au départ, plus les taux de retard historiques de la compagnie, des aéroports, de la ligne et de l'heure. Ces taux sont calculés uniquement sur les données d'entraînement, pour éviter toute fuite. Les classes sont rééquilibrées pour que le modèle ne réponde pas « à l'heure » à chaque fois.

Découpage stratifié 80 / 20. Un découpage temporel (entraînement 2019-2022, test 2023) donne des résultats du même ordre.

## Ce que montre la comparaison

- **L'accuracy est trompeuse ici.** Un modèle qui répond toujours « à l'heure » obtient 82 % d'accuracy sans détecter un seul retard. C'est pourquoi l'application affiche l'AUC, le rappel et la précision.
- **Mettre le retard au départ à 0 ne remplace pas un modèle dédié.** Pour le modèle « vol parti », 0 signifie « parti à l'heure » : il prédit alors « à l'heure » pour tous les vols du jeu de test. D'où le second modèle.
- **Avant le départ, la prédiction reste difficile** avec ces seules variables (AUC 0,63). Les pistes d'amélioration sont la météo, le retard du vol précédent du même avion et le trafic des aéroports, absents de cet échantillon.

## Reproduire les modèles

```bash
python train_models.py
```

Le script entraîne les deux modèles, sauvegarde les fichiers de `models/` et leurs métriques dans `models/model_info.json`. Le notebook `Retard_vol.ipynb` contient le nettoyage et l'analyse exploratoire.

## Stack technique

Python, pandas, scikit-learn, Plotly, Streamlit

## Lancer le projet en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

