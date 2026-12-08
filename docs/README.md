# Churn ML Production

Проект по построению ML-системы для прогнозирования оттока клиентов (Customer Churn Prediction). Включает полный цикл работы с моделью: подготовку данных, обучение, развёртывание API, AutoML, регистрацию моделей, A/B-маршрутизацию, сбор обратной связи и мониторинг.

## Содержание

- [Возможности проекта](#возможности-проекта)
- [Архитектура](#архитектура)
- [Технологический стек](#технологический-стек)
- [Структура проекта](#структура-проекта)
- [Быстрый запуск](#быстрый-запуск)
- [Production API](#production-api)
- [AutoML и MLflow](#automl-и-mlflow)
- [A/B-тестирование](#ab-тестирование)
- [Мониторинг и переобучение](#мониторинг-и-переобучение)
- [Тестирование и контроль качества](#тестирование-и-контроль-качества)
- [Документация](#документация)
- [Ограничения и дальнейшее развитие](#ограничения-и-дальнейшее-развитие)

## Возможности проекта

### ML-пайплайн
- Загрузка и предварительная обработка данных.
- Feature engineering.
- Обучение и оценка моделей классификации.
- Разделение данных на обучающую и тестовую выборки.
- Оценка качества моделей с использованием метрик классификации.

### Production API
- REST API на FastAPI для получения предсказаний.
- Загрузка обученной модели из файла.
- Эндпоинты для проверки доступности и готовности сервиса.
- Prometheus-метрики.

### AutoML и реестр моделей
- Автоматизированный подбор моделей с использованием PyCaret.
- Логирование экспериментов и метрик в MLflow.
- Регистрация модели в MLflow Model Registry.
- Загрузка зарегистрированной модели по имени и версии.

### A/B-тестирование
- Маршрутизация запросов между production-моделью и AutoML-кандидатом.
- Настраиваемое распределение трафика между вариантами A и B.
- Сохранение результатов предсказаний в SQLite.
- Сбор фактических меток с задержкой через feedback endpoint.
- Расчёт метрик качества и статистических показателей по вариантам.

### Мониторинг и переобучение
- Проверка изменения распределений признаков с помощью PSI.
- Анализ data drift с использованием Evidently.
- Проверка fairness-метрик.
- Экспорт метрик в Prometheus.
- Подготовка DAG для ежедневной проверки данных и запуска процесса переобучения.

## Архитектура

В проекте выделены несколько логических компонентов.

| Компонент | Назначение | Технологии |
|---|---|---|
| ML pipeline | Подготовка данных и обучение базовой модели | Python, Pandas, Scikit-learn |
| Production API | Получение предсказаний базовой моделью | FastAPI |
| AutoML | Подбор и обучение модели-кандидата | PyCaret |
| Experiment Tracking | Логирование экспериментов и метрик | MLflow |
| Model Registry | Хранение версий зарегистрированных моделей | MLflow Model Registry |
| A/B Router | Распределение запросов между моделями | Flask |
| Feedback Storage | Хранение предсказаний и фактических меток | SQLite |
| Monitoring | Мониторинг качества и дрейфа данных | Evidently, Prometheus |
| Retraining workflow | Планирование процесса проверки и переобучения | Apache Airflow |

Основной сценарий работы A/B-маршрутизатора:

1. Клиент отправляет запрос с данными пользователя.
2. Маршрутизатор определяет вариант эксперимента.
3. Вариант A направляет запрос в Production API.
4. Вариант B использует зарегистрированную в MLflow AutoML-модель.
5. Результат предсказания сохраняется в SQLite.
6. После появления фактической метки она передаётся через feedback endpoint.
7. На основе накопленных данных рассчитываются метрики качества моделей.

## Технологический стек

| Категория | Инструменты |
|---|---|
| Язык программирования | Python |
| Обработка данных | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| AutoML | PyCaret |
| Experiment Tracking | MLflow |
| API | FastAPI, Flask |
| Валидация данных | Pydantic |
| Статистический анализ | SciPy |
| Мониторинг дрейфа | Evidently |
| Метрики и алертинг | Prometheus |
| Оркестрация | Apache Airflow |
| Хранение данных | SQLite |
| Контейнеризация | Docker, Docker Compose |
| Оркестрация контейнеров | Kubernetes |
| Тестирование | Pytest |
| Контроль качества кода | Ruff, Mypy |
| Управление зависимостями | Poetry, pip |

## Структура проекта

```text
churn_ml_production/
│
├── .github/                     # GitHub Actions
├── airflow/
│   └── dags/
│       └── churn_daily_retraining.py
│
├── data/
│   ├── current/                 # Текущие данные для мониторинга
│   ├── processed/               # Обработанные данные
│   └── raw/                     # Исходные данные
│
├── docs/
│   ├── ab_testing.md            # Документация A/B-тестирования
│   ├── DELIVERY_VALIDATION.md   # Отчёт о проверке проекта
│   ├── model_card.md            # Model Card
│   ├── practical_assignment_submission.md
│   ├── Model_BPMN.md
│   ├── Model_retrain_BPMN.md
│   └── bpmn/                    # BPMN-диаграммы
│
├── k8s/
│   ├── deployment.yaml
│   ├── service.yaml
│   ├── servicemonitor.yaml
│   └── kustomization.yaml
│
├── models/
│   ├── candidates/              # Модели-кандидаты
│   └── churn_random_forest.joblib
│
├── monitoring/
│   ├── prometheus.yml
│   ├── prometheus_rules.yml
│   └── prometheus_rule_tests.yml
│
├── notebooks/
│   └── main_notebook_original.ipynb
│
├── reports/
│   ├── automl/                  # Отчёты AutoML
│   ├── data_drift/              # Результаты проверки drift
│   └── practical_assignment/    # Результаты практического задания
│
├── scripts/
│   ├── check_data_drift.py
│   ├── integration_smoke_test.py
│   ├── practical_assignment.py
│   ├── retrain_candidate.py
│   └── setup_dev.ps1
│
├── src/
│   └── churn_ml/
│       ├── ab_testing/
│       │   └── app.py           # A/B-маршрутизатор
│       ├── api/
│       │   └── main.py          # Production API
│       ├── config.py
│       ├── data.py
│       ├── features.py
│       ├── modeling.py
│       ├── monitoring.py
│       └── train.py
│
├── tests/
│   ├── test_ab_testing.py
│   ├── test_data.py
│   ├── test_evidently_integration.py
│   ├── test_features.py
│   ├── test_monitoring.py
│   └── test_practical_assignment.py
│
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── requirements-automl.txt
└── README.md
```

Локальные базы MLflow, каталоги с экспериментами, временные файлы и результаты выполнения не включены в дерево исходного кода.

## Быстрый запуск

### 1. Клонирование репозитория

```powershell
git clone https://github.com/bignnwp/churn_ml_production.git
cd churn_ml_production
```

### 2. Установка основного окружения

Для основного ML-пайплайна и Production API используется Poetry.

```powershell
poetry install
```

### 3. Запуск Production API

```powershell
poetry run python -m uvicorn churn_ml.api.main:app --host 127.0.0.1 --port 8000
```

Проверка доступности:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Для работы API должна быть доступна обученная модель в каталоге `models/`.

### 4. Запуск через Docker

В корне проекта находится `Dockerfile` и конфигурация `docker-compose.yml`.

```powershell
docker compose up --build
```

Остановка:

```powershell
docker compose down
```

Набор сервисов и параметры запуска определяются конфигурацией Docker Compose.

### 5. Развёртывание в Kubernetes

В каталоге `k8s/` находятся манифесты Deployment, Service, ServiceMonitor и конфигурация Kustomize.

При наличии настроенного Kubernetes-кластера:

```powershell
kubectl apply -k k8s/
```

Проверка ресурсов:

```powershell
kubectl get deployments
kubectl get services
```

## Production API

Production API реализован на FastAPI и использует базовую модель Random Forest.

**Адрес локального сервиса:**

```text
http://127.0.0.1:8000
```

Основные эндпоинты:

| Endpoint | Метод | Назначение |
|---|---|---|
| `/live` | GET | Проверка доступности приложения |
| `/ready` | GET | Проверка готовности модели |
| `/health` | GET | Состояние API и загруженной модели |
| `/metrics` | GET | Метрики для Prometheus |
| `/predict` | POST | Получение предсказания |

Пример запроса:

```powershell
$body = @{
    Age = 42
    NumOfProducts = 2
    Balance = 50000
    EstimatedSalary = 75000
    IsActiveMember = 1
    Geography = "Germany"
    Gender = "Female"
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/predict" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

API возвращает результат классификации и вероятность оттока.

## AutoML и MLflow

Для автоматизированного обучения и регистрации моделей используется отдельное окружение Conda.

Это связано с тем, что AutoML-компонент использует PyCaret и MLflow, а основной проект управляется через Poetry.

### Установка окружения

```powershell
conda create -n churn-automl python=3.11 -y
conda activate churn-automl

pip install -r requirements-automl.txt
```

### Запуск обучения

Сценарий AutoML находится в:

```text
scripts/retrain_candidate.py
```

Для просмотра доступных параметров:

```powershell
python scripts/retrain_candidate.py --help
```

Сценарий использует PyCaret для сравнения моделей, логирует результаты в MLflow и регистрирует модель-кандидат в Model Registry.

В проекте используется зарегистрированная модель:

```text
ChurnAutoMLCandidate
```

Пример URI модели:

```text
models:/ChurnAutoMLCandidate/1
```

Параметры MLflow для локального запуска:

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow_automl_216.db"
$env:MLFLOW_MODEL_URI = "models:/ChurnAutoMLCandidate/1"
```

**Важно:** база `mlflow_automl_216.db` и каталог `mlruns/` содержат локальное состояние MLflow. Они не являются автоматически переносимым реестром моделей. Для воспроизведения работы A/B-маршрутизатора необходимо сначала обучить и зарегистрировать модель либо восстановить соответствующую базу и связанные с ней артефакты.

## A/B-тестирование

A/B-маршрутизатор реализован на Flask:

```text
src/churn_ml/ab_testing/app.py
```

Он сравнивает две модели:

| Вариант | Модель | Источник |
|---|---|---|
| A | ChurnProductionRandomForest | Production API |
| B | ChurnAutoMLCandidate | MLflow Model Registry |

По умолчанию используется распределение трафика 70% / 30%.

### Запуск A/B-маршрутизатора

Сначала необходимо запустить Production API на порту 8000.

Затем в отдельном терминале активировать Conda-окружение:

```powershell
conda activate churn-automl
```

Перейти в корень проекта и задать переменные окружения:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:FLASK_APP = "churn_ml.ab_testing.app:create_app"

$env:PRODUCTION_API_URL = "http://localhost:8000/predict"
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow_automl_216.db"
$env:MLFLOW_MODEL_URI = "models:/ChurnAutoMLCandidate/1"

$env:AB_TESTING_DB = "data/ab_testing.sqlite"
```

Запуск:

```powershell
python -m flask run --host 127.0.0.1 --port 5001
```

Локальный адрес:

```text
http://127.0.0.1:5001
```

Flask development server предназначен для локальной разработки и проверки, а не для production-развёртывания.

### Эндпоинты A/B-маршрутизатора

| Endpoint | Метод | Назначение |
|---|---|---|
| `/health` | GET | Проверка состояния маршрутизатора и AutoML-модели |
| `/config` | GET | Просмотр текущей конфигурации трафика |
| `/predict` | POST | Маршрутизация запроса и получение предсказания |
| `/feedback` | POST | Передача фактической метки |
| `/report` | GET | Расчёт метрик по накопленным результатам |
| `/admin/traffic` | POST | Изменение распределения трафика |
| `/admin/reload` | POST | Повторная загрузка AutoML-модели |

### Логика распределения трафика

Для назначения варианта используется детерминированное хеширование `user_id`.

Это позволяет повторно определять вариант для одного и того же идентификатора при неизменной конфигурации распределения трафика.

При изменении долей A и B пользователь может перейти в другой вариант.

### Сохранение результатов

Результаты предсказаний и обратная связь сохраняются в SQLite:

```text
data/ab_testing.sqlite
```

Для передачи фактической метки используется `/feedback`.

Пример тела запроса:

```json
{
    "request_id": "prediction-request-id",
    "actual": 0
}
```

Где `actual` — фактический класс:

- `0` — клиент не ушёл;
- `1` — клиент ушёл.

Повторная отправка обратной связи для одного запроса отклоняется.

### Отчёт по A/B-тестированию

Эндпоинт `/report` рассчитывает показатели качества по вариантам:

- Accuracy;
- Precision;
- Recall;
- F1-score;
- ROC-AUC, если для расчёта достаточно данных.

Дополнительно предусмотрены статистические проверки на основе накопленных результатов.

**Ограничение интерпретации:** рассчитанные метрики и статистические тесты зависят от объёма и состава накопленной выборки. Небольшое число размеченных наблюдений не позволяет делать надёжные выводы о превосходстве одной модели над другой. Само наличие A/B-маршрутизации также не доказывает причинный эффект.

Подробнее: [docs/ab_testing.md](docs/ab_testing.md).

## Мониторинг и переобучение

В проекте предусмотрены инструменты для контроля качества данных и моделей.

### Data Drift

Для проверки изменения распределения признаков используется Population Stability Index (PSI).

Скрипт:

```text
scripts/check_data_drift.py
```

В DAG предусмотрен порог PSI, задаваемый через переменную окружения:

```powershell
$env:CHURN_PSI_THRESHOLD = "0.2"
```

Значение по умолчанию — `0.2`.

### Evidently

Для анализа дрейфа данных используется Evidently.

В практическом задании реализован сценарий, включающий:

- получение набора данных OpenML `credit-g`;
- подготовку данных;
- обучение модели;
- моделирование drift;
- формирование отчёта Data Drift;
- расчёт fairness-метрик;
- экспорт результатов.

Основной скрипт:

```text
scripts/practical_assignment.py
```

Доступные параметры запуска:

```powershell
python scripts/practical_assignment.py --help
```

### Fairness

В проекте предусмотрена проверка различий в качестве и распределении предсказаний между группами.

Рассматриваются показатели:

- Demographic Parity;
- Disparate Impact;
- Equalized Odds.

### Prometheus

Конфигурация Prometheus находится в:

```text
monitoring/prometheus.yml
monitoring/prometheus_rules.yml
monitoring/prometheus_rule_tests.yml
```

Предусмотрены метрики для наблюдения за состоянием модели и выявления потенциальных проблем.

### Airflow

DAG ежедневной проверки и переобучения:

```text
airflow/dags/churn_daily_retraining.py
```

В нём предусмотрена логика проверки дрейфа и запуска процесса переобучения при превышении установленного порога.

Наличие DAG в репозитории означает, что сценарий оркестрации подготовлен; фактический запуск расписания требует отдельно настроенного Airflow.

## Тестирование и контроль качества

Для проверки проекта используются Pytest, Ruff и Mypy.

Запуск тестов:

```powershell
poetry run python -m pytest -v
```

Проверка A/B-маршрутизатора:

```powershell
poetry run python -m pytest tests/test_ab_testing.py -v
```

Проверка стиля:

```powershell
poetry run python -m ruff check src tests
```

Проверка форматирования:

```powershell
poetry run python -m ruff format --check src tests
```

Статическая проверка типов:

```powershell
poetry run python -m mypy src
```

Для проверки интеграционных сценариев предусмотрен скрипт:

```text
scripts/integration_smoke_test.py
```

### Результаты проверок

По результатам последних проверок:

| Проверка | Результат |
|---|---|
| Полный набор Pytest | 25 passed |
| Тесты A/B-маршрутизатора | 4 passed |
| Ruff | Без замечаний |
| Ruff Format | Форматирование соответствует требованиям |
| Mypy | Ошибок типов не обнаружено |
| Ручная проверка Production API | Успешно |
| Ручная проверка A/B-маршрутизации | Успешно |
| Загрузка AutoML-модели из MLflow Registry | Успешно |
| Сохранение feedback | Проверено |
| Отклонение повторного feedback | Проверено |
| Изменение распределения трафика | Проверено |
| Перезагрузка AutoML-модели | Проверено |

Полные результаты, включая ограничения и детали отдельных прогонов, приведены в [отчёте о проверке](docs/DELIVERY_VALIDATION.md).

**Важно:** успешная проверка отдельных эндпоинтов и модулей не равнозначна полной проверке всей инфраструктуры. Полный интеграционный сценарий Docker Compose, проверки Prometheus и запуск всех компонентов мониторинга необходимо оценивать отдельно по результатам соответствующего smoke-тестирования.

## Документация

| Документ | Описание |
|---|---|
| [A/B Testing](docs/ab_testing.md) | Архитектура, запуск и проверка A/B-маршрутизатора |
| [Delivery Validation](docs/DELIVERY_VALIDATION.md) | Отчёт о проверке поставляемой версии |
| [Model Card](docs/model_card.md) | Описание модели, назначения и ограничений |
| [Практическое задание](docs/practical_assignment_submission.md) | Описание практического задания по мониторингу |
| [Обзор документации](docs/README.md) | Навигация по документации |
| [Model BPMN](docs/Model_BPMN.md) | BPMN-модель жизненного цикла |
| [Retraining BPMN](docs/Model_retrain_BPMN.md) | Документация процесса переобучения |
| [BPMN diagrams](docs/bpmn/README.md) | Диаграммы бизнес-процессов |

## Ограничения и дальнейшее развитие

Возможные направления развития проекта:

- Проведение полноценного A/B-эксперимента на достаточном объёме размеченных данных.
- Добавление контроля статистической мощности и длительности эксперимента.
- Интеграция полноценного WSGI-сервера для Flask-компонента.
- Настройка защищённого доступа к административным эндпоинтам.
- Развёртывание и проверка полного мониторингового контура.
- Настройка Airflow для фактического запуска расписания переобучения.
- Автоматизация проверки качества кандидата перед переводом модели в production.
- Расширение мониторинга качества модели после появления фактических меток.

---

**Проект:** Churn ML Production
**Назначение:** демонстрация полного ML lifecycle — от подготовки данных и обучения модели до развёртывания, мониторинга и управления версиями моделей.
