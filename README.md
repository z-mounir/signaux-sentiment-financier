# Signaux de sentiment financier pour prédire les rendements

Projet du module Techniques de Machine Learning (Pr Youssef Lamrani), EMI, 2026-2027.

**Équipe :** Mounir Zarrouk, Anouar Outaleb, Zakaria Boushaba.

## Question

Les titres de presse financière améliorent-ils la prédiction du sens du rendement à J+1, par rapport aux seules variables de marché ?

## Données

- 24 actions, de 2021 à 2023
- 79 678 titres de presse
- 18 024 lignes après assemblage

Les données brutes sont disponibles sur Google Drive (dossier `data` : `full_history.zip`, `nasdaq_exteral_data.csv`, `phrasebank.csv`) :
https://drive.google.com/drive/folders/1nTMzAi3r_kW5KpCUrlgtCIa1VZe4Pyge?usp=sharing

## Résultats principaux

- AUC avec les variables de marché seules : 0,512
- AUC avec le texte seul : entre 0,487 et 0,509
- AUC après fine-tuning de DistilBERT : 0,508
- Backtest quotidien : +30,7 % avant frais, -35,7 % après frais

**Conclusion :** les titres de presse n'améliorent pas la prédiction. Ce résultat est cohérent avec l'hypothèse d'efficience des marchés.

## Contenu du dépôt

- `notebooks/` : `Projet_signaux_sentiment_financier.ipynb` (étude complète) et `Extension_finetuning_transformer.ipynb` (fine-tuning)
- `app_streamlit/` : application de démonstration (`app.py`, `requirements.txt`, dossier `donnees/`)
- `rapport/` : rapport du projet (PDF)
- `presentation/` : présentation de la soutenance (PDF)

## Lancer l'application

Le modèle final (256 Mo) est trop lourd pour GitHub. Il est disponible ici :
https://drive.google.com/drive/folders/1FmL7Fb7LwGwqw1QjXuBULNmWVsUub2rO?usp=sharing

1. Télécharger le dossier `modele_final` et le placer dans `app_streamlit/`.
2. Ouvrir un terminal dans `app_streamlit/`, puis :

```
pip install -r requirements.txt
streamlit run app.py
```
