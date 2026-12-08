.PHONY: help install pipeline train test lint api mlflow-ui drift drift-demo traffic docker-build docker-run up down smoke

DOCKERHUB_USERNAME ?= local
IMAGE ?= $(DOCKERHUB_USERNAME)/employee-attrition-api:latest

help:            ## Affiche cette aide
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:         ## Installe les dépendances (dev incluses)
	pip install -r requirements-dev.txt

pipeline:        ## Exécute tout le pipeline DVC (ingest -> ... -> drift)
	dvc repro

train:           ## Ré-entraîne (force les étapes train + evaluate)
	dvc repro -f train evaluate

test:            ## Lance les tests Pytest
	pytest --cov=src --cov=api

lint:            ## Analyse statique (ruff)
	ruff check src api tests scripts

api:             ## Lance l'API en local (http://localhost:8000/docs)
	PREDICTION_LOG_PATH=monitoring/production/production_data.csv uvicorn api.main:app --reload --port 8000

mlflow-ui:       ## Interface MLflow sur la base locale (http://localhost:5000)
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

drift:           ## Rapport Evidently sur les requêtes journalisées par l'API
	python -m src.monitoring.drift --current monitoring/production/production_data.csv

drift-demo:      ## Rapport Evidently sur un jeu de test volontairement dérivé
	python -m src.monitoring.drift --simulate-drift

traffic:         ## Envoie 300 requêtes à l'API (alimente Grafana)
	python scripts/simulate_traffic.py --n 300

smoke:           ## Smoke test de l'API
	python scripts/smoke_test.py --url http://localhost:8000

docker-build:    ## Construit l'image Docker
	docker build -t $(IMAGE) .

docker-run:      ## Lance le conteneur de l'API
	docker run --rm -p 8000:8000 $(IMAGE)

up:              ## Démarre API + MLflow + Prometheus + Grafana
	docker compose up -d --build

down:            ## Arrête la stack
	docker compose down
