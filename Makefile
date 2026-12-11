.PHONY: clean clean-mlflow clean-models clean-all

# Удалить только артефакты MLflow и модели (самый частый сценарий)
clean: clean-mlflow clean-models

# Очистить базу и логи запусков MLflow
clean-mlflow:
	rm -rf notebooks/mlruns notebooks/mlflow.db notebooks/artifacts

# Очистить сохраненные модели
clean-models:
	rm -rf notebooks/models

# Полная очистка: всё вышеперечисленное + кэш Jupyter и Python
clean-all: clean
	find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} +
	find . -type d -name "__pycache__" -exec rm -rf {} +
