# 🩺 Classification du diabète avec Random Forest

Projet de Machine Learning qui prédit si une personne est **diabétique** à partir de 8 informations médicales simples, avec un modèle **Random Forest** (scikit-learn), réalisé dans **Google Colab**.

> ⚠️ Projet d'apprentissage : ce modèle ne remplace pas un diagnostic médical.

## 📊 Données

- Source : [Diabetes Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset)
- 100 000 patients, 9 colonnes :

| Colonne | Description |
|---|---|
| `gender` | Sexe (Female / Male / Other) |
| `age` | Âge |
| `hypertension` | Hypertension (0 = non, 1 = oui) |
| `heart_disease` | Maladie cardiaque (0 = non, 1 = oui) |
| `smoking_history` | Tabac (never, former, current, not current, ever, No Info) |
| `bmi` | Indice de masse corporelle (IMC) |
| `HbA1c_level` | Hémoglobine glyquée (taux moyen de sucre sur 3 mois) |
| `blood_glucose_level` | Glycémie |
| `diabetes` | **Cible** : 0 = non diabétique, 1 = diabétique |

Le fichier CSV n'est pas inclus dans ce dépôt : téléchargez-le depuis Kaggle.

## 🔍 Étapes du projet

1. **Exploration** : `head()`, `info()`, `describe()` et rapport automatique avec **ydata-profiling**
2. **Nettoyage** :
   - suppression des 3 085 lignes en double
   - suppression des 18 lignes `gender = "Other"`
   - encodage de `gender` et `smoking_history` avec `pd.get_dummies`
3. **Séparation** : 80 % entraînement / 20 % test, avec `stratify` (la cible est déséquilibrée : environ 8,5 % de diabétiques)
4. **Modèle** : `RandomForestClassifier(n_estimators=100, class_weight="balanced")`
5. **Évaluation** : accuracy, precision, recall, F1-score, matrice de confusion, importance des variables
6. **Choix du seuil** : comparaison des seuils 0,5 / 0,4 / 0,3 / 0,2 pour détecter plus de malades (meilleur recall)
7. **Prédiction** pour un nouveau patient
8. **Sauvegarde** du modèle avec `joblib`

## 💡 Ce qu'on retient

- `HbA1c_level` et `blood_glucose_level` sont les variables les plus importantes.
- Avec des données déséquilibrées, l'accuracy seule est trompeuse : on regarde surtout le **recall** de la classe 1 (les diabétiques).

## 🚀 Lancer le projet

1. Ouvrez le notebook dans [Google Colab](https://colab.research.google.com) (gratuit).
2. Importez le fichier CSV de Kaggle dans Colab (icône dossier à gauche).
3. Exécutez les cellules dans l'ordre avec **Shift + Entrée**.

## 🛠️ Outils

Python · pandas · matplotlib · scikit-learn · ydata-profiling · joblib · Google Colab
