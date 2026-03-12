# MLOps Pipeline: Apache Airflow + MLflow
## Titanic Survival Prediction

End-to-end ML pipeline using Apache Airflow for orchestration and MLflow for experiment tracking and model registry.

---

## Prerequisites
- Docker Desktop for Windows (AMD64) — **must be running**
- At least **4 GB RAM** allocated to Docker (Docker Desktop → Settings → Resources)
- Git (optional, for cloning)

---

## Project Structure

```
mlops_project/
├── dags/
│   └── mlops_airflow_mlflow_pipeline.py   ← Main DAG file
├── data/
│   └── Titanic-Dataset.csv                ← Place dataset here!
├── logs/                                  ← Airflow logs (auto-created)
├── plugins/                               ← Airflow plugins (empty)
├── mlruns/                                ← MLflow artifact store
├── docker-compose.yml
├── requirements.txt
├── .env
└── README.md
```

---

## Quick Start

### Step 1 — Place the Titanic Dataset

Download from: https://www.kaggle.com/datasets/yasserh/titanic-dataset/data

Place the file as: `data/Titanic-Dataset.csv`

---

### Step 2 — Reset Docker (Clean Slate)

Open **PowerShell** or **Command Prompt** and run:

```powershell
# Stop and remove ALL containers, volumes, images (frees space)
docker compose down -v --remove-orphans
docker system prune -af --volumes
```

> ⚠️ This deletes all Docker data. Skip if you want to keep other containers.

---

### Step 3 — Start the Stack

```powershell
# From inside the mlops_project folder:
cd mlops_project

# Start all services
docker compose up -d
```

Wait ~3-5 minutes for all services to be healthy. Monitor with:

```powershell
docker compose ps
docker compose logs -f airflow-webserver
```

All services should show **healthy** or **running**.

---

### Step 4 — Verify Services

| Service       | URL                        | Credentials    |
|---------------|----------------------------|----------------|
| Airflow UI    | http://localhost:8080       | admin / admin  |
| MLflow UI     | http://localhost:5000       | (no auth)      |

---

### Step 5 — Run the Pipeline (3 Times)

#### Run 1 — Shallow Model (n_estimators=50, max_depth=3)

Edit `.env`:
```
N_ESTIMATORS=50
MAX_DEPTH=3
```

Restart the scheduler to pick up env changes:
```powershell
docker compose restart airflow-scheduler airflow-webserver
```

In Airflow UI:
1. Go to http://localhost:8080
2. Find `mlops_airflow_mlflow_pipeline`
3. Click the **▶ Trigger DAG** button
4. Wait for completion (green cells)

---

#### Run 2 — Moderate Model (n_estimators=100, max_depth=5)

Edit `.env`:
```
N_ESTIMATORS=100
MAX_DEPTH=5
```

```powershell
docker compose restart airflow-scheduler airflow-webserver
```

Trigger DAG again in Airflow UI.

---

#### Run 3 — Deep Model (n_estimators=200, max_depth=10)

Edit `.env`:
```
N_ESTIMATORS=200
MAX_DEPTH=10
```

```powershell
docker compose restart airflow-scheduler airflow-webserver
```

Trigger DAG again in Airflow UI.

---

## Screenshots to Capture

### Airflow Screenshots
1. **Graph View** — DAG → Graph tab (shows all tasks and dependencies)
2. **Grid View** — shows all 3 runs with green/success status
3. **Retry Evidence** — click `data_validation` task → Logs → Try 1 (failure) and Try 2 (success)
4. **XCom Values** — Admin → XComs → filter by dag_id
5. **Branch task logs** — showing accuracy and routing decision

### MLflow Screenshots
1. **Experiments page** — showing `Titanic_Survival_Prediction` with 3+ runs
2. **Runs Comparison** — select all 3 runs → Compare → chart metrics
3. **Model Registry** — Models → `TitanicSurvivalModel` with registered versions
4. **Best run detail** — click the best run, show all logged params and metrics

---

## Comparing Runs in MLflow

1. Go to http://localhost:5000
2. Click `Titanic_Survival_Prediction` experiment
3. Check all 3 run checkboxes
4. Click **Compare** button
5. Switch to **Parallel Coordinates** or **Bar Chart** view
6. Sort by `accuracy` to identify best run

---

## Troubleshooting

### "ModuleNotFoundError" in task logs
The pip packages install on first startup. Wait 5-10 minutes and retry.

### MLflow tracking URI error
Check MLflow container is running: `docker compose ps mlflow`

### Port already in use
```powershell
# Kill process on port 8080
netstat -ano | findstr :8080
taskkill /PID <PID> /F
```

### Out of disk space
```powershell
docker system prune -af --volumes
```

### Airflow shows DAG import error
Check for Python syntax errors:
```powershell
docker compose exec airflow-webserver python /opt/airflow/dags/mlops_airflow_mlflow_pipeline.py
```

---

## Stopping the Stack

```powershell
docker compose down
```

To also delete all data:
```powershell
docker compose down -v
```

---

## Requirements

```
apache-airflow==2.7.3
mlflow==2.8.1
scikit-learn==1.3.2
pandas==2.1.3
numpy==1.26.2
psycopg2-binary==2.9.9
```
