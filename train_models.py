"""Entraîne les deux modèles de l'application et sauvegarde leurs métriques.

- Modèle "en vol" : utilise le retard au départ (DEP_DELAY), connu une fois
  l'avion parti. Mêmes variables et hyperparamètres que le notebook Retard_vol.ipynb.
- Modèle "avant le départ" : sans DEP_DELAY. Il s'appuie sur des taux de retard
  historiques (compagnie, aéroports, ligne, heure) calculés uniquement sur les
  données d'entraînement, et rééquilibre les classes.

Usage : python train_models.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

SEED = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
LISSAGE = 20  # nombre de vols "fictifs" au taux moyen, pour lisser les petites catégories

# --- Préparation (identique au notebook) ---
df = pd.read_csv(os.path.join(BASE_DIR, "vols_sample.csv"))
df = df.dropna(subset=["ARR_DELAY", "DEP_DELAY"])
df = df[df.ARR_DELAY.between(-60, 600) & df.DEP_DELAY.between(-40, 600)].copy()
df["RETARDE"] = (df["ARR_DELAY"] > 15).astype(int)
df["FL_DATE"] = pd.to_datetime(df["FL_DATE"])
df["MONTH"] = df["FL_DATE"].dt.month
df["DAY_OF_WEEK"] = df["FL_DATE"].dt.day_of_week
df["HOUR_DEP"] = (df["CRS_DEP_TIME"] // 100).astype(int)

le_airline, le_origin, le_dest = LabelEncoder(), LabelEncoder(), LabelEncoder()
df["AIRLINE_ENC"] = le_airline.fit_transform(df["AIRLINE"])
df["ORIGIN_ENC"] = le_origin.fit_transform(df["ORIGIN"])
df["DEST_ENC"] = le_dest.fit_transform(df["DEST"])
df["TRANCHE_HORAIRE"] = pd.cut(df["HOUR_DEP"], [-1, 5, 11, 17, 24], labels=False)
df["IS_WEEKEND"] = (df["DAY_OF_WEEK"] >= 5).astype(int)
df["SAISON"] = df["MONTH"].map({12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2}).fillna(3).astype(int)
df["LONG_COURRIER"] = (df["DISTANCE"] > 1500).astype(int)
df["ROUTE"] = df["ORIGIN"] + "-" + df["DEST"]

STRUCTURELLES = ["AIRLINE_ENC", "ORIGIN_ENC", "DEST_ENC", "DISTANCE", "CRS_ELAPSED_TIME",
                 "HOUR_DEP", "TRANCHE_HORAIRE", "DAY_OF_WEEK", "IS_WEEKEND", "MONTH",
                 "SAISON", "LONG_COURRIER"]
FEATURES_EN_VOL = ["DEP_DELAY"] + STRUCTURELLES
COLONNES_TAUX = ["AIRLINE", "ORIGIN", "DEST", "ROUTE", "HOUR_DEP"]
FEATURES_AVANT_DEPART = STRUCTURELLES + [f"TAUX_{c}" for c in COLONNES_TAUX]

train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["RETARDE"])
prior = float(train["RETARDE"].mean())


def table_taux(data, col):
    g = data.groupby(col)["RETARDE"].agg(["sum", "count"])
    return (g["sum"] + LISSAGE * prior) / (g["count"] + LISSAGE)


# Taux historiques : hors-pli sur le train (pas de fuite de la cible), table complète pour le test et l'app
train = train.copy()
test = test.copy()
for col in COLONNES_TAUX:
    nom = f"TAUX_{col}"
    train[nom] = np.nan
    for idx_a, idx_b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(train, train["RETARDE"]):
        taux = table_taux(train.iloc[idx_a], col)
        train.iloc[idx_b, train.columns.get_loc(nom)] = train.iloc[idx_b][col].map(taux).fillna(prior).values
    test[nom] = test[col].map(table_taux(train, col)).fillna(prior)


def metriques(y, proba, seuil=0.5):
    pred = (proba >= seuil).astype(int)
    return {"auc": round(float(roc_auc_score(y, proba)), 4),
            "accuracy": round(float(accuracy_score(y, pred)), 4),
            "precision": round(float(precision_score(y, pred)), 4),
            "recall": round(float(recall_score(y, pred)), 4),
            "f1": round(float(f1_score(y, pred)), 4)}


params = dict(n_estimators=100, max_depth=10, min_samples_split=10, random_state=SEED, n_jobs=-1)
rf_en_vol = RandomForestClassifier(**params).fit(train[FEATURES_EN_VOL], train["RETARDE"])
rf_avant = RandomForestClassifier(class_weight="balanced", **params).fit(
    train[FEATURES_AVANT_DEPART], train["RETARDE"])

m_en_vol = metriques(test["RETARDE"], rf_en_vol.predict_proba(test[FEATURES_EN_VOL])[:, 1])
m_avant = metriques(test["RETARDE"], rf_avant.predict_proba(test[FEATURES_AVANT_DEPART])[:, 1])

# --- Sauvegarde ---
os.makedirs(MODELS_DIR, exist_ok=True)
joblib.dump(rf_en_vol, os.path.join(MODELS_DIR, "random_forest.pkl"))
joblib.dump(rf_avant, os.path.join(MODELS_DIR, "random_forest_avant_depart.pkl"))
joblib.dump(le_airline, os.path.join(MODELS_DIR, "le_airline.pkl"))
joblib.dump(le_origin, os.path.join(MODELS_DIR, "le_origin.pkl"))
joblib.dump(le_dest, os.path.join(MODELS_DIR, "le_dest.pkl"))

taux_historiques = {"prior": prior}
for col in COLONNES_TAUX:
    taux_historiques[col] = {str(k): round(float(v), 5) for k, v in table_taux(train, col).items()}
with open(os.path.join(MODELS_DIR, "taux_historiques.json"), "w", encoding="utf-8") as f:
    json.dump(taux_historiques, f)

model_info = {
    "features": FEATURES_EN_VOL,
    "features_avant_depart": FEATURES_AVANT_DEPART,
    "airlines": le_airline.classes_.tolist(),
    "origins": le_origin.classes_.tolist(),
    "dests": le_dest.classes_.tolist(),
    "taux_retard_test": round(float(test["RETARDE"].mean()), 4),
    "en_vol": m_en_vol,
    "avant_depart": m_avant,
    # compatibilité avec l'ancienne structure
    "accuracy": m_en_vol["accuracy"],
    "auc": m_en_vol["auc"],
}
with open(os.path.join(MODELS_DIR, "model_info.json"), "w", encoding="utf-8") as f:
    json.dump(model_info, f, ensure_ascii=False)

print(f"{len(df)} vols, {df['RETARDE'].mean():.1%} retardés")
print("Modèle en vol        :", m_en_vol)
print("Modèle avant départ  :", m_avant)
