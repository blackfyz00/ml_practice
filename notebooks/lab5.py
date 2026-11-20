# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.4
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Лабораторная работа 5: Работа с большими данными и AutoML
# ## Santander Customer Satisfaction

# %%
import os
import sys
import time
import warnings
import json
import subprocess
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# %%
# 1. Подготовка окружения и фиксация зависимостей
REQUIRED = [
    "pyspark==3.5.1",
    "autogluon.tabular==1.1.1",
    "mlflow==2.14.1",
    "pandas==2.2.2",
    "numpy==1.26.4",
    "scikit-learn==1.5.1",
    "pyarrow==16.1.0",
    "fastparquet==2024.5.0",
]


def install_packages():
    for pkg in REQUIRED:
        try:
            name = pkg.split("==")[0].replace("-", "_").split(".")[0]
            __import__(name if name != "scikit_learn" else "sklearn")
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


install_packages()

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml import Pipeline
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    classification_report,
)
from sklearn.model_selection import train_test_split

# %%
# Создание директорий
ROOT_PATH = Path("..")
Path("data/raw").mkdir(parents=True, exist_ok=True)
Path("data/processed").mkdir(parents=True, exist_ok=True)
Path("mlruns").mkdir(parents=True, exist_ok=True)
Path("models").mkdir(parents=True, exist_ok=True)
Path("artifacts").mkdir(parents=True, exist_ok=True)

# Фиксация зависимостей
with open("requirements.txt", "w") as f:
    f.write("\n".join(REQUIRED) + "\n")

print("Окружение подготовлено. Зависимости зафиксированы в requirements.txt")

# %%
# 2. Получение и увеличение данных
RAW_PATH = ROOT_PATH / "data" / "raw" / "train.csv"

if not Path(RAW_PATH).exists():
    # Попытка загрузки (в реальной среде файл уже должен быть)
    import urllib.request

    url = "https://raw.githubusercontent.com/poindextrose/Kaggle-Santander-Customer-Satisfaction/master/train.csv"
    urllib.request.urlretrieve(url, RAW_PATH)

df_orig = pd.read_csv(RAW_PATH)
print(f"Исходный размер: {df_orig.shape}")

# Увеличение до ~2 млн строк путём дублирования с шумом
TARGET_ROWS = 2_000_000
n_repeats = max(1, TARGET_ROWS // len(df_orig))
print(f"Количество повторов: {n_repeats}")

dfs = [df_orig.copy()]
for i in range(1, n_repeats):
    df_noise = df_orig.copy()
    # Добавление небольшого гауссова шума к числовым признакам (кроме ID и TARGET)
    num_cols = [
        c
        for c in df_noise.columns
        if c not in ["ID", "TARGET"] and pd.api.types.is_numeric_dtype(df_noise[c])
    ]
    noise = np.random.normal(0, 0.01, size=(len(df_noise), len(num_cols)))
    df_noise[num_cols] = df_noise[num_cols].values + noise
    # Новые ID
    df_noise["ID"] = df_noise["ID"] + i * 1000000
    dfs.append(df_noise)

df_large = pd.concat(dfs, ignore_index=True)
# Обрезка до целевого размера
df_large = df_large.iloc[:TARGET_ROWS].reset_index(drop=True)

# Сохранение в raw
df_large.to_parquet("data/raw/santander_large.parquet", index=False)
df_large.to_csv("data/raw/santander_large.csv", index=False)
print(f"Увеличенный датасет сохранён: {df_large.shape}")
print(f"Распределение TARGET:\n{df_large['TARGET'].value_counts(normalize=True)}")

# %%
# 3. Обработка в PySpark
spark = (
    SparkSession.builder.appName("Lab5_Santander_AutoML")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.default.parallelism", "8")
    .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

sdf = spark.read.parquet("data/raw/santander_large.parquet")
print(f"Spark DataFrame загружен: {sdf.count()} строк, {len(sdf.columns)} столбцов")

# Очистка
# Удаление дубликатов
sdf = sdf.dropDuplicates()
print(f"После удаления дубликатов: {sdf.count()}")

# Обработка пропусков (заполнение медианой для числовых)
numeric_cols = [
    f.name
    for f in sdf.schema.fields
    if isinstance(f.dataType, (DoubleType, IntegerType, FloatType, LongType))
]
for col in numeric_cols:
    if col not in ["ID", "TARGET"]:
        median_val = sdf.approxQuantile(col, [0.5], 0.01)[0]
        sdf = sdf.fillna({col: median_val})

# Приведение типов
sdf = sdf.withColumn("TARGET", F.col("TARGET").cast(IntegerType()))
sdf = sdf.withColumn("ID", F.col("ID").cast(LongType()))

# Создание дополнительных признаков (не менее 3)
# 1. Сумма всех imp_ (важные транзакционные признаки)
imp_cols = [c for c in sdf.columns if c.startswith("imp_")]
if imp_cols:
    sdf = sdf.withColumn(
        "sum_imp", sum([F.col(c) for c in imp_cols[:20]])
    )  # ограничиваем для производительности
else:
    sdf = sdf.withColumn("sum_imp", F.lit(0.0))

# 2. Количество ненулевых ind_ признаков
ind_cols = [c for c in sdf.columns if c.startswith("ind_")]
if ind_cols:
    sdf = sdf.withColumn(
        "count_ind_nonzero",
        sum([F.when(F.col(c) != 0, 1).otherwise(0) for c in ind_cols[:30]]),
    )
else:
    sdf = sdf.withColumn("count_ind_nonzero", F.lit(0))

# 3. Отношение var15 (возраст) к среднему
mean_var15 = sdf.select(F.mean("var15")).collect()[0][0]
sdf = sdf.withColumn("var15_ratio", F.col("var15") / F.lit(mean_var15 + 1e-6))

# 4. Логарифм суммы некоторых признаков
sdf = sdf.withColumn("log_sum_imp", F.log1p(F.col("sum_imp")))

# 5. Бинарный признак высокого var15
sdf = sdf.withColumn("high_var15", F.when(F.col("var15") > 40, 1).otherwise(0))

print(
    "Созданы новые признаки: sum_imp, count_ind_nonzero, var15_ratio, log_sum_imp, high_var15"
)

# Фиксация схемы
print("\nСхема данных:")
sdf.printSchema()

# Пример обработанного датасета
print("\nПервые 10 строк обработанного датасета:")
sdf.select(
    "ID",
    "var15",
    "sum_imp",
    "count_ind_nonzero",
    "var15_ratio",
    "log_sum_imp",
    "high_var15",
    "TARGET",
).show(10)

# Разбиение на train/test (80/20)
train_sdf, test_sdf = sdf.randomSplit([0.8, 0.2], seed=42)
print(f"Train: {train_sdf.count()}, Test: {test_sdf.count()}")

# Сохранение обработанных данных
train_sdf.write.mode("overwrite").parquet("data/processed/train.parquet")
test_sdf.write.mode("overwrite").parquet("data/processed/test.parquet")

# Выгрузка в pandas для AutoML (сэмпл для скорости, но достаточно большой)
# Для AutoML берём подвыборку, чтобы уложиться во время
train_pd = train_sdf.sample(fraction=0.15, seed=42).toPandas()  # ~240k строк
test_pd = test_sdf.sample(fraction=0.3, seed=42).toPandas()  # ~120k строк

print(f"Pandas train sample: {train_pd.shape}, test sample: {test_pd.shape}")

# Удаление ID
if "ID" in train_pd.columns:
    train_pd = train_pd.drop(columns=["ID"])
if "ID" in test_pd.columns:
    test_pd = test_pd.drop(columns=["ID"])

# Сохранение сэмплов
train_pd.to_parquet("data/processed/train_sample.parquet", index=False)
test_pd.to_parquet("data/processed/test_sample.parquet", index=False)

# %%
# 4. AutoML с AutoGluon
from autogluon.tabular import TabularPredictor

TIME_LIMIT = 600  # 10 минут
METRIC = "roc_auc"
LABEL = "TARGET"

# Первый запуск - medium quality
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Santander_Customer_Satisfaction_Lab5")

with mlflow.start_run(run_name="AutoGluon_medium_quality") as run1:
    mlflow.log_param("library", "autogluon")
    mlflow.log_param("preset", "medium_quality")
    mlflow.log_param("time_limit", TIME_LIMIT)
    mlflow.log_param("metric", METRIC)
    mlflow.log_param("dataset_rows_train", len(train_pd))
    mlflow.log_param("dataset_rows_test", len(test_pd))
    mlflow.log_param("n_features", train_pd.shape[1] - 1)
    mlflow.log_param("python_version", sys.version)
    mlflow.log_param("numpy", np.__version__)
    mlflow.log_param("pandas", pd.__version__)

    predictor1 = TabularPredictor(
        label=LABEL, eval_metric=METRIC, path="models/ag_medium", verbosity=1
    ).fit(
        train_pd,
        time_limit=TIME_LIMIT,
        presets="medium_quality",
        num_bag_folds=0,
        num_stack_levels=0,
    )

    leaderboard1 = predictor1.leaderboard(silent=True)
    print("\nLeaderboard (medium_quality):")
    print(leaderboard1.head(10))

    # Метрики на валидации
    best_score = leaderboard1.iloc[0]["score_val"]
    mlflow.log_metric("best_val_roc_auc", best_score)
    mlflow.log_metric("n_models", len(leaderboard1))

    # Логирование leaderboard
    leaderboard1.to_csv("artifacts/leaderboard_medium.csv", index=False)
    mlflow.log_artifact("artifacts/leaderboard_medium.csv")

    # Сохранение модели
    mlflow.log_artifacts("models/ag_medium", artifact_path="autogluon_model")

    run1_id = run1.info.run_id

# Второй запуск - best quality (короче по времени)
with mlflow.start_run(run_name="AutoGluon_best_quality") as run2:
    mlflow.log_param("library", "autogluon")
    mlflow.log_param("preset", "best_quality")
    mlflow.log_param("time_limit", 300)
    mlflow.log_param("metric", METRIC)
    mlflow.log_param("dataset_rows_train", len(train_pd))
    mlflow.log_param("dataset_rows_test", len(test_pd))
    mlflow.log_param("n_features", train_pd.shape[1] - 1)

    predictor2 = TabularPredictor(
        label=LABEL, eval_metric=METRIC, path="models/ag_best", verbosity=1
    ).fit(
        train_pd,
        time_limit=300,
        presets="best_quality",
        num_bag_folds=2,
        num_stack_levels=1,
    )

    leaderboard2 = predictor2.leaderboard(silent=True)
    print("\nLeaderboard (best_quality):")
    print(leaderboard2.head(10))

    best_score2 = leaderboard2.iloc[0]["score_val"]
    mlflow.log_metric("best_val_roc_auc", best_score2)
    mlflow.log_metric("n_models", len(leaderboard2))

    leaderboard2.to_csv("artifacts/leaderboard_best.csv", index=False)
    mlflow.log_artifact("artifacts/leaderboard_best.csv")
    mlflow.log_artifacts("models/ag_best", artifact_path="autogluon_model")

    run2_id = run2.info.run_id

# Выбор лучшей модели
if best_score >= best_score2:
    best_predictor = predictor1
    best_preset = "medium_quality"
    best_val_score = best_score
else:
    best_predictor = predictor2
    best_preset = "best_quality"
    best_val_score = best_score2

print(f"\nЛучший preset: {best_preset}, val ROC-AUC: {best_val_score:.5f}")

# %%
# 5. Логирование в MLflow (уже выполнено выше) + финальный запуск с полной информацией
with mlflow.start_run(run_name="Final_Best_Model") as run_final:
    mlflow.log_param("library", "autogluon")
    mlflow.log_param("best_preset", best_preset)
    mlflow.log_param("time_limit_total", TIME_LIMIT + 300)
    mlflow.log_param("metric", METRIC)
    mlflow.log_param("dataset_original_rows", len(df_orig))
    mlflow.log_param("dataset_enlarged_rows", len(df_large))
    mlflow.log_param("train_sample_rows", len(train_pd))
    mlflow.log_param("test_sample_rows", len(test_pd))
    mlflow.log_param("n_features", train_pd.shape[1] - 1)
    mlflow.log_param("spark_version", spark.version)
    mlflow.log_param("autogluon_version", "1.1.1")
    mlflow.log_param("mlflow_version", mlflow.__version__)

    # Предсказания на тесте
    y_true = test_pd[LABEL].values
    y_pred_proba = best_predictor.predict_proba(test_pd.drop(columns=[LABEL]))
    if isinstance(y_pred_proba, pd.DataFrame):
        y_pred_proba = y_pred_proba.iloc[:, 1].values  # вероятность класса 1
    y_pred = (y_pred_proba >= 0.5).astype(int)

    # Метрики
    roc = roc_auc_score(y_true, y_pred_proba)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    mlflow.log_metric("test_roc_auc", roc)
    mlflow.log_metric("test_accuracy", acc)
    mlflow.log_metric("test_f1", f1)
    mlflow.log_metric("val_roc_auc", best_val_score)

    print("\n=== Финальная оценка на тестовой выборке ===")
    print(f"ROC-AUC : {roc:.5f}")
    print(f"Accuracy: {acc:.5f}")
    print(f"F1-score: {f1:.5f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, digits=4))

    # Сохранение метрик
    metrics = {
        "test_roc_auc": float(roc),
        "test_accuracy": float(acc),
        "test_f1": float(f1),
        "val_roc_auc": float(best_val_score),
        "best_preset": best_preset,
    }
    with open("artifacts/final_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    mlflow.log_artifact("artifacts/final_metrics.json")

    # Feature importance
    try:
        fi = best_predictor.feature_importance(test_pd)
        fi.to_csv("artifacts/feature_importance.csv")
        mlflow.log_artifact("artifacts/feature_importance.csv")
        print("\nТоп-10 важных признаков:")
        print(fi.head(10))
    except Exception as e:
        print(f"Feature importance недоступна: {e}")

    final_run_id = run_final.info.run_id

# %%
# 6. Запуск MLflow UI (информация)
print("\n" + "=" * 60)
print("MLflow UI можно запустить командой:")
print("  mlflow ui --backend-store-uri file:./mlruns --port 5000")
print("=" * 60)
print(f"\nRun IDs:")
print(f"  medium_quality : {run1_id}")
print(f"  best_quality   : {run2_id}")
print(f"  final          : {final_run_id}")

# Сохранение информации о запусках для скриншота
runs_info = {
    "experiment": "Santander_Customer_Satisfaction_Lab5",
    "runs": [
        {
            "name": "AutoGluon_medium_quality",
            "run_id": run1_id,
            "val_roc_auc": float(best_score),
        },
        {
            "name": "AutoGluon_best_quality",
            "run_id": run2_id,
            "val_roc_auc": float(best_score2),
        },
        {
            "name": "Final_Best_Model",
            "run_id": final_run_id,
            "test_roc_auc": float(roc),
        },
    ],
}
with open("artifacts/mlflow_runs_info.json", "w") as f:
    json.dump(runs_info, f, indent=2)

print("\nИнформация о запусках сохранена в artifacts/mlflow_runs_info.json")
print("Для сравнения запусков откройте MLflow UI и выберите эксперимент.")

# %%
# Дополнительно: сохранение схемы и примера
schema_info = {
    "columns": list(train_pd.columns),
    "dtypes": {c: str(train_pd[c].dtype) for c in train_pd.columns},
    "n_rows_train_sample": len(train_pd),
    "n_rows_test_sample": len(test_pd),
    "new_features": [
        "sum_imp",
        "count_ind_nonzero",
        "var15_ratio",
        "log_sum_imp",
        "high_var15",
    ],
}
with open("artifacts/schema_and_features.json", "w") as f:
    json.dump(schema_info, f, indent=2)

print("\nСхема и новые признаки зафиксированы в artifacts/schema_and_features.json")

# Остановка Spark
spark.stop()
print("\nЛабораторная работа выполнена успешно.")
