# MLOps Pipeline: Apache Airflow + MLflow
## Titanic Survival Prediction

End-to-end ML pipeline using Apache Airflow for orchestration and MLflow for experiment tracking and model registry.

---

## Prerequisites
- Docker Desktop for Windows (AMD64) — **must be running**
- At least **4 GB RAM** allocated to Docker (Docker Desktop → Settings → Resources)

---

## Project Structure

```
mlopsass/
├── dags/
│   ├── mlops_airflow_mlflow_pipeline.py   ← Main DAG (default: n_estimators=200, max_depth=10)
│   ├── mlops_pipeline_run1.py             ← Run 1: n_estimators=100, max_depth=5
│   ├── mlops_pipeline_run2.py             ← Run 2: n_estimators=50,  max_depth=3
│   └── mlops_pipeline_run3.py             ← Run 3: n_estimators=200, max_depth=10
├── data/
│   └── Titanic-Dataset.csv                ← Dataset (place here before running)
├── logs/                                  ← Airflow task logs (auto-created)
├── plugins/                               ← Airflow plugins (empty)
├── docker-compose.yml
├── .env
└── README.md
```

> **Note:** Hyperparameters are hardcoded in each DAG file. The `.env` file is not used
> for hyperparameter control — each run DAG has its own fixed values.

---

## Services

| Service       | URL                   | Credentials     |
|---------------|-----------------------|-----------------|
| Airflow UI    | http://localhost:8080 | admin / admin   |
| MLflow UI     | http://localhost:5000 | (no auth)       |
| PostgreSQL    | internal only         | airflow/airflow |

---

## Quick Start (Fresh Run)

### Step 1 — Place the Dataset

Download from: https://www.kaggle.com/datasets/yasserh/titanic-dataset/data

Place the file at:
```
data/Titanic-Dataset.csv
```

---

### Step 2 — Full Teardown (Clean Slate)

```cmd
docker compose down -v --remove-orphans
```

> ⚠️ The `-v` flag deletes all volumes including the Airflow database and MLflow runs.
> Skip `-v` if you want to keep previous run history.

---

### Step 3 — Start the Stack

```cmd
docker compose up -d
```

Monitor initialisation:
```cmd
docker compose logs -f airflow-init
```

Wait for `Init complete`, then **Ctrl+C**.

---

### Step 4 — Wait for Services to Be Ready

```cmd
docker compose ps
```

Wait until `airflow-webserver` and `airflow-scheduler` show as **running** (~2-3 minutes).

---

### Step 5 — Fix Permissions (Required Before Every DAG Run)

```cmd
docker compose exec -u 0 airflow-scheduler chmod -R 777 /opt/airflow/mlruns
```

> This must be run before triggering each DAG. The MLflow artifact store is a shared
> Docker named volume and needs write access for both Airflow (user 50000) and the
> MLflow server container.

---

### Step 6 — Trigger the DAG

1. Open **http://localhost:8080**
2. Find `mlops_airflow_mlflow_pipeline` (or any of the run1/run2/run3 DAGs)
3. Click **▶ Trigger DAG**

---

## Running All 3 Hyperparameter Experiments

Each experiment uses a separate DAG file with hardcoded hyperparameters.
Trigger them one at a time — wait for each to fully complete before starting the next.

| DAG Name              | n_estimators | max_depth | Expected Accuracy  |
|-----------------------|-------------|-----------|--------------------|
| `mlops_pipeline_run1` | 100         | 5         | ~81.6%             |
| `mlops_pipeline_run2` | 50          | 3         | ~79.9% (rejected)  |
| `mlops_pipeline_run3` | 200         | 10        | ~82.7%             |

Before **each** run, fix permissions:
```cmd
docker compose exec -u 0 airflow-scheduler chmod -R 777 /opt/airflow/mlruns
```

Then trigger the corresponding DAG in Airflow UI.

---

## Retry Demo (data_validation Task)

The `data_validation` task intentionally fails on **attempt 1** of every new DAG run
to demonstrate Airflow's retry mechanism.

**What happens:**
- Attempt 1 → raises `RuntimeError` immediately → task turns orange (up_for_retry)
- Airflow waits 20 seconds
- Attempt 2 → real validation runs and passes → task turns green

**Implementation:** uses `context['ti'].try_number` which reads from the PostgreSQL
TaskInstance record — guarantees attempt 1 always fails and attempt 2 always passes
on every fresh DAG run, including after a full `docker compose down -v` restart.

**How to view the evidence in Airflow UI:**
1. Click the `data_validation` task during or after the run
2. Click **Log**
3. Use the attempt dropdown to switch between **Attempt 1** (RuntimeError) and **Attempt 2** (PASSED)

---

## Screenshots to Capture

### Airflow (http://localhost:8080)
1. **Graph View** — DAG → Graph tab (shows all tasks and dependencies)
2. **Grid View** — run history with green/orange status per task
3. **Retry Evidence** — `data_validation` → Log → Attempt 1 (failure) and Attempt 2 (success)
4. **Branch task logs** — showing accuracy value and routing decision (register or reject)

### MLflow (http://localhost:5000)
1. **Experiments page** — `Titanic_Survival_Prediction` with all runs listed
2. **Runs comparison** — select all 3 runs → Compare → bar chart or parallel coordinates
3. **Model Registry** — Models → `TitanicSurvivalModel` with registered versions
4. **Best run detail** — Run 3 (200/10) showing all logged params and metrics

---

## Comparing Runs in MLflow

1. Go to **http://localhost:5000**
2. Click **Titanic_Survival_Prediction** experiment
3. Check all 3 run checkboxes
4. Click **Compare**
5. Sort by `accuracy` column to identify the best run

**Actual results:**

| Run | n_estimators | max_depth | Accuracy | Precision | Recall | F1     | Registered |
|-----|-------------|-----------|----------|-----------|--------|--------|------------|
| 1   | 100         | 5         | 81.56%   | 0.8254    | 0.7027 | 0.7591 | ✓ Yes      |
| 2   | 50          | 3         | 79.89%   | 0.8065    | 0.6757 | 0.7353 | ✗ No       |
| 3   | 200         | 10        | 82.68%   | 0.8209    | 0.7432 | 0.7801 | ✓ Yes      |

**Best model: Run 3** — highest accuracy (82.68%), recall (74.32%), and F1-score (78.01%).

---

## Troubleshooting

### register_model fails with PermissionError
Run the permission fix before triggering the DAG:
```cmd
docker compose exec -u 0 airflow-scheduler chmod -R 777 /opt/airflow/mlruns
```

### Webserver not reachable after startup
Wait 3 minutes and retry. The webserver installs pip packages on first start which takes time.

### DAG not appearing in Airflow UI
Check for Python import errors:
```cmd
docker compose exec airflow-scheduler python /opt/airflow/dags/mlops_airflow_mlflow_pipeline.py
```

### Port already in use
```cmd
netstat -ano | findstr :8080
taskkill /PID <PID> /F
```

### Out of disk space
```cmd
docker system prune -af --volumes
```

---

## Stopping the Stack

```cmd
docker compose down
```

To also delete all run history and MLflow data:
```cmd
docker compose down -v
```

---

## Key Design Decisions

- **file:// MLflow tracking URI** — Airflow writes artifacts directly to the shared volume
  as user 50000, avoiding HTTP permission conflicts with the MLflow server container.
- **Separate DAG files per run** — hyperparameters are hardcoded per DAG since Docker Compose
  `.env` variables are only injected at `docker compose up` time, not at task runtime.
- **Shared Docker named volume (`shared-mlruns`)** — both Airflow and the MLflow UI server
  mount the same volume so the UI can display all runs logged by Airflow.
- **try_number for retry demo** — reads directly from the PostgreSQL TaskInstance record,
  guaranteeing attempt 1 always fails and attempt 2 always passes on every fresh DAG run.
