# Prédiction des maladies cardiaques

Projet de Machine Learning (Master Data Science – ISI Mahdia) suivant la méthodologie CRISP-DM.
Sept modèles de classification sont comparés dans les mêmes conditions ; le modèle retenu est la
régression logistique (ROC-AUC en validation croisée : 0,916 ; sur le jeu de test : 0,892).

## Contenu
- `notebook/` : chargement, contrôle qualité, analyse exploratoire, pipeline, réglage, évaluation
- `app/` : application web Gradio
- `data/` : jeu de données (3 985 patients, 11 variables cliniques)

## Application en ligne
https://nadabelaid-risque-coronarien.hf.space/

## Lancer l'application en local
```bash
cd app
pip install -r requirements.txt
python app.py
```
Le fichier du modèle (`modele_final.joblib`) doit être placé dans le dossier `app/`.

## Auteures
Nada Belaid, Yosr Najar
# prediction-maladies-cardiaques
