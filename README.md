# Employee Attrition Prediction – End-to-End MLOps Project

Solution MLOps complète qui prédit le **risque de départ des employés** à partir du dataset public
[IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
(1 470 employés, 35 variables, cible `Attrition` = `Yes` / `No`).

Le projet couvre tout le cycle de vie d'un modèle : données → exploration → prétraitement → entraînement et comparaison
→ suivi des expériences → versionnement → API → tests → conteneurisation → CI/CD → monitoring.

| Étape | Outils |
|---|---|
| Exploration & visualisation | Pandas, NumPy, Matplotlib, Seaborn |
| Prétraitement & modèles | Scikit-learn (Logistic Regression, Random Forest) |
| Suivi des expériences & registre de modèles | MLflow |
| Versionnement des données, modèles et pipeline | DVC |
| Exposition du modèle | FastAPI (+ Pydantic) |
| Tests | Pytest |
| Conteneurisation & publication | Docker, Docker Hub |
| CI/CD | GitHub Actions |
| Dérive des données | Evidently AI |
| Métriques d'exploitation | Prometheus, Grafana |

---

## Architecture

```mermaid
flowchart LR
    subgraph DVC["Pipeline DVC (dvc repro)"]
        A[ingest<br/>Kaggle / GitHub IBM] --> B[prepare<br/>nettoyage + split stratifié]
        A --> E[eda<br/>figures]
        B --> C[train<br/>GridSearchCV LR + RF]
        C --> D[evaluate<br/>métriques + quality gate]
        B --> F[drift<br/>Evidently]
    end
    C -- params, métriques, modèles --> M[(MLflow<br/>tracking + registry)]
    C -- model.joblib --> API[FastAPI<br/>/predict]
    API -- image --> H[(Docker Hub)]
    API -- /metrics --> P[Prometheus] --> G[Grafana]
    F -- drift_summary.json --> API
    API -- requêtes journalisées --> F
    GH[GitHub Actions] -. test → train → build → push → deploy .-> H
```

## Structure du projet

```
employee-attrition-mlops/
├── .github/workflows/ci-cd.yml    # pipeline CI/CD GitHub Actions
├── api/
│   ├── main.py                    # API FastAPI + métriques Prometheus
│   └── schemas.py                 # validation Pydantic des 30 variables
├── data/
│   ├── raw/                       # dataset brut (versionné par DVC)
│   └── processed/                 # train.csv / test.csv (versionnés par DVC)
├── models/                        # model.joblib (DVC) + model_metadata.json
├── monitoring/
│   ├── prometheus/                # configuration + règles d'alerte
│   └── grafana/                   # datasource + dashboard provisionnés
├── notebooks/01_eda.ipynb         # analyse exploratoire commentée
├── reports/                       # métriques, figures, rapport de dérive Evidently
├── scripts/
│   ├── smoke_test.py              # vérification d'une API déployée
│   └── simulate_traffic.py        # génération de trafic (démo Grafana / dérive)
├── src/
│   ├── config.py                  # chemins, variables, chargement de params.yaml
│   ├── ingest.py                  # étape 1 : récupération + validation des données
│   ├── prepare.py                 # étape 2 : nettoyage, encodage cible, split
│   ├── eda.py                     # étape 3 : visualisations
│   ├── features.py                # feature engineering + ColumnTransformer
│   ├── train.py                   # étape 4 : entraînement, comparaison, MLflow
│   ├── evaluate.py                # étape 5 : évaluation + quality gate
│   ├── metrics.py                 # métriques et graphiques communs
│   └── monitoring/drift.py        # étape 6 : dérive des données (Evidently)
├── tests/                         # tests Pytest (données, features, modèle, API, dérive)
├── dvc.yaml / dvc.lock            # définition et état du pipeline
├── params.yaml                    # tous les hyperparamètres et seuils
├── Dockerfile / docker-compose.yml
├── Makefile
└── requirements*.txt
```

## Démarrage rapide

```bash
# 1. Environnement (Python 3.13 recommandé, comme la CI et l'image Docker)
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt

# 2. Initialiser Git + DVC (si le dossier ne vient pas d'un clone)
git init && dvc init            # (dvc init est déjà fait si le dossier .dvc/ existe)

# 3. Exécuter tout le pipeline : téléchargement, préparation, EDA, entraînement, évaluation, dérive
dvc repro          # -f pour tout relancer (et remplir MLflow) même si les sorties sont à jour

# 4. Résultats
dvc metrics show                # métriques du modèle sélectionné
dvc plots show                  # courbes ROC / Precision-Recall / matrice de confusion (HTML)
make mlflow-ui                  # interface MLflow -> http://localhost:5000

# 5. Tests
pytest

# 6. API
make api                        # -> http://localhost:8000/docs
```

> Le dataset est téléchargé automatiquement : via l'API Kaggle si `~/.kaggle/kaggle.json` est configuré
> (`pip install kaggle`), sinon depuis le dépôt GitHub public d'IBM (même fichier, sans authentification),
> ce qui permet à la CI de fonctionner sans secret. On peut aussi déposer le CSV Kaggle dans `data/raw/`.

## 1. Exploration des données (EDA)

`notebooks/01_eda.ipynb` (interactif) et l'étape DVC `eda` (`src/eda.py` → `reports/figures/eda/`).

Principaux constats :
- **Déséquilibre de classes** : 16,1 % d'attrition → métriques Precision / Recall / F1 / ROC-AUC, split stratifié, `class_weight="balanced"`.
- **Heures supplémentaires** : 30,5 % d'attrition avec `OverTime = Yes` contre 10,4 % sans.
- Risque plus élevé pour les **célibataires** (25,5 %), les **Sales Representatives** (39,8 %), les **déplacements fréquents** (24,9 %), les profils **juniors** (âge, revenu, niveau et ancienneté plus faibles) et les **faibles niveaux de satisfaction**.
- Aucune valeur manquante ni doublon ; 4 colonnes inutiles supprimées (`EmployeeCount`, `Over18`, `StandardHours` constantes, `EmployeeNumber` identifiant).

## 2. Prétraitement (Scikit-learn)

`src/features.py` construit un `Pipeline` unique **préprocesseur + classifieur** :
1. `FeatureEngineer` : variables dérivées (`IncomePerJobLevel`, `YearsPerCompany`, `PromotionGapRatio`, `SatisfactionMean`) ;
2. `ColumnTransformer` : `StandardScaler` sur 27 variables numériques, `OneHotEncoder` (catégories fixées, `handle_unknown="ignore"`) sur 7 variables catégorielles.

Le modèle sauvegardé prend donc en entrée les **données brutes** : aucune divergence possible entre entraînement et API.

## 3. Entraînement, comparaison et suivi MLflow

`src/train.py` : pour chaque modèle de `params.yaml`, `GridSearchCV` (validation croisée stratifiée 5 plis, optimisation du ROC-AUC),
puis évaluation sur le jeu de test. Chaque modèle est un **run MLflow imbriqué** contenant hyperparamètres, score CV,
métriques de test, matrice de confusion, courbe ROC et modèle (avec signature et exemple d'entrée).
Le meilleur modèle (critère `train.selection_metric`, F1 par défaut) est enregistré dans le **Model Registry**
sous `employee-attrition-model` avec l'alias **`champion`**, puis exporté dans `models/` pour l'API.

Résultats obtenus (jeu de test, 294 employés, seuil 0,5) :

| Modèle | ROC-AUC CV | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** (C = 0,1, balanced) ✅ | 0,834 | 0,765 | 0,366 | **0,638** | **0,465** | **0,804** | **0,579** |
| Random Forest (400 arbres, profondeur 10) | 0,817 | 0,830 | 0,444 | 0,255 | 0,324 | 0,779 | 0,434 |

La régression logistique est retenue : elle détecte près des **2/3 des départs** (recall 0,64) contre 1/4 pour la forêt aléatoire.
Pour un usage RH, rater un départ coûte plus cher qu'une fausse alerte : le seuil (`train.threshold`) peut être ajusté selon ce compromis.

Variables les plus influentes (permutation importance) : `OverTime`, `MonthlyIncome`, `NumCompaniesWorked`, `BusinessTravel`, `YearsSinceLastPromotion`.

```bash
make mlflow-ui                                   # base locale sqlite:///mlflow.db
# ou avec le serveur MLflow de docker-compose :
MLFLOW_TRACKING_URI=http://localhost:5000 dvc repro -f train
```

## 4. Versionnement avec DVC

- `dvc.yaml` décrit 6 étapes (`ingest → prepare → eda → train → evaluate`, et `drift`) ; `dvc dag` affiche le graphe.
- `dvc.lock` enregistre le hash exact des données, du code, des paramètres et des modèles de chaque version.
- Les données (`data/`) et le modèle (`models/model.joblib`) sont stockés dans le cache DVC, pas dans Git.
- Expérimenter : modifier `params.yaml` puis `dvc repro` (seules les étapes impactées sont relancées) et `dvc metrics diff` / `dvc params diff`.
- Remote : un stockage local de démonstration est configuré (`dvc_storage/`). Pour partager les artefacts, remplacer par un remote distant :

```bash
dvc remote add -d -f storage s3://mon-bucket/attrition      # ou gdrive://<id>, DagsHub, Azure…
dvc push                                                    # envoi des données / modèles
dvc pull                                                    # récupération sur une autre machine
```

## 5. API REST (FastAPI)

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/health` | état de l'API et du modèle |
| GET | `/model-info` | nom, version, seuil et métriques du modèle |
| POST | `/predict` | prédiction pour un employé |
| POST | `/predict/batch` | prédictions pour 1 à 1 000 employés |
| GET | `/metrics` | métriques Prometheus |
| GET | `/docs` | documentation Swagger interactive |

Les 30 variables sont validées par Pydantic (types, bornes, catégories autorisées, champs inconnus refusés → HTTP 422).

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "Age": 29, "BusinessTravel": "Travel_Frequently", "DailyRate": 350, "Department": "Sales",
  "DistanceFromHome": 22, "Education": 2, "EducationField": "Marketing", "EnvironmentSatisfaction": 1,
  "Gender": "Male", "HourlyRate": 45, "JobInvolvement": 2, "JobLevel": 1, "JobRole": "Sales Representative",
  "JobSatisfaction": 1, "MaritalStatus": "Single", "MonthlyIncome": 2100, "MonthlyRate": 9000,
  "NumCompaniesWorked": 5, "OverTime": "Yes", "PercentSalaryHike": 11, "PerformanceRating": 3,
  "RelationshipSatisfaction": 2, "StockOptionLevel": 0, "TotalWorkingYears": 4, "TrainingTimesLastYear": 2,
  "WorkLifeBalance": 1, "YearsAtCompany": 1, "YearsInCurrentRole": 0, "YearsSinceLastPromotion": 0,
  "YearsWithCurrManager": 0}'
# -> {"attrition":"Yes","attrition_probability":0.9989,"risk_level":"high"}
```

## 6. Tests (Pytest)

36 tests répartis en 5 fichiers : qualité des données, prétraitement, modèle (métriques, quality gate, non-régression du modèle exporté),
API (réponses, validation 422, batch, 503 sans modèle, métriques Prometheus, journalisation) et dérive Evidently.
Ils utilisent un échantillon de 300 lignes versionné (`tests/fixtures/`) : rapides et indépendants de l'entraînement.

```bash
pytest --cov=src --cov=api
```

## 7. Docker & Docker Hub

Image multi-stage `python:3.13-slim`, dépendances d'inférence uniquement (`requirements-api.txt`), utilisateur non-root, `HEALTHCHECK`.

```bash
dvc repro                                            # le modèle doit exister dans models/
docker build -t <user_dockerhub>/employee-attrition-api:latest .
docker run -p 8000:8000 <user_dockerhub>/employee-attrition-api:latest
docker login && docker push <user_dockerhub>/employee-attrition-api:latest
```

Stack complète (API + MLflow + Prometheus + Grafana) :

```bash
docker compose up -d --build
```

| Service | URL |
|---|---|
| API | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (admin / admin) → dossier *MLOps* |

## 8. CI/CD (GitHub Actions)

`.github/workflows/ci-cd.yml` se déclenche à chaque push / pull request sur `main`, manuellement, et chaque lundi (ré-entraînement + dérive) :

1. **test** — récupération du code, installation des dépendances, lint `ruff`, `pytest` avec couverture ;
2. **train** — `dvc repro` (téléchargement, préparation, entraînement, évaluation, dérive), **quality gate** (ROC-AUC ≥ 0,75, Recall ≥ 0,50 : sinon la pipeline échoue), résumé des métriques, artefacts (modèle, rapports, suivi MLflow) ;
3. **docker** — construction de l'image avec le modèle entraîné, smoke test du conteneur, publication sur Docker Hub (`latest` + SHA du commit) ;
4. **deploy** — récupération de l'image publiée, smoke test, puis déploiement continu via un *deploy hook* Render si configuré.

Secrets à créer dans *Settings → Secrets and variables → Actions* :

| Secret | Rôle |
|---|---|
| `DOCKERHUB_USERNAME` | utilisateur Docker Hub |
| `DOCKERHUB_TOKEN` | jeton d'accès Docker Hub (*Account settings → Personal access tokens*) |
| `RENDER_DEPLOY_HOOK_URL` | optionnel : URL du *deploy hook* d'un service Render basé sur l'image Docker Hub |
| `MLFLOW_TRACKING_URI` (+ `_USERNAME`, `_PASSWORD`) | optionnel : serveur MLflow distant (ex. DagsHub) |

```bash
git add . && git commit -m "Employee attrition MLOps project"
git branch -M main
git remote add origin https://github.com/<user>/employee-attrition-mlops.git
git push -u origin main
```

## 9. Monitoring

**Dérive des données — Evidently AI** (`src/monitoring/drift.py`) : compare les données d'entraînement (référence) aux données courantes
avec `DataDriftPreset` (Wasserstein pour les variables numériques, Jensen-Shannon pour les catégorielles) et produit
`reports/drift/drift_report.html` (rapport interactif) et `drift_summary.json`. Une dérive du dataset est signalée si plus de 25 %
des variables dérivent (`monitoring.drift_share_threshold`).

```bash
python -m src.monitoring.drift                      # jeu de test : pas de dérive (3/30 variables)
python -m src.monitoring.drift --simulate-drift     # population modifiée : dérive détectée
# données réelles : l'API journalise chaque requête si PREDICTION_LOG_PATH est défini (c'est le cas dans docker-compose)
python scripts/simulate_traffic.py --n 300 --drift
python -m src.monitoring.drift --current monitoring/production/production_data.csv --fail-on-drift
```

**Exploitation — Prometheus / Grafana** : l'API expose `api_requests_total`, `api_request_latency_seconds`,
`attrition_predictions_total`, `attrition_probability`, `attrition_model_loaded` ainsi que les résultats Evidently
(`attrition_data_drift_share`, `attrition_data_drift_detected`, `attrition_feature_drift_score{feature=…}`).
Le dashboard Grafana provisionné affiche trafic, latence p50/p95/p99, taux d'erreurs, répartition des prédictions,
distribution des probabilités et dérive par variable. Des règles d'alerte Prometheus couvrent API indisponible, modèle non chargé,
latence élevée, erreurs 5xx et dérive détectée.

## Boucle MLOps complète

```
données → dvc repro → MLflow (comparaison, registry "champion") → quality gate
→ image Docker → Docker Hub → déploiement → Prometheus/Grafana + Evidently
→ dérive détectée → modification des données/params → dvc repro → nouvelle version
```
