"""
MLOps Pipeline: Apache Airflow + MLflow
Titanic Survival Prediction
Author: MLOps Assignment
"""

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.dummy import DummyOperator
from airflow.utils.dates import days_ago
from datetime import datetime, timedelta
import os
import logging

# ─── Default arguments ──────────────────────────────────────────────────────
default_args = {
    'owner': 'mlops_student',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(seconds=30),
    'start_date': days_ago(1),
}

# Hyperparameter sets for 3 runs (change before each run)
# Run 1: n_estimators=50,  max_depth=3
# Run 2: n_estimators=100, max_depth=5
# Run 3: n_estimators=200, max_depth=10
HYPERPARAMS = {
    'model_type': 'RandomForest',
    'n_estimators': int(os.environ.get('N_ESTIMATORS', 100)),
    'max_depth':    int(os.environ.get('MAX_DEPTH', 5)),
    'random_state': 42,
    'test_size':    0.2,
}

ACCURACY_THRESHOLD = 0.80
DATA_PATH = '/opt/airflow/data/Titanic-Dataset.csv'
MLFLOW_TRACKING_URI = os.environ.get('MLFLOW_TRACKING_URI', 'http://mlflow:5000')
EXPERIMENT_NAME = 'Titanic_Survival_Prediction'


# ════════════════════════════════════════════════════════════════════════════
# TASK 2 – Data Ingestion
# ════════════════════════════════════════════════════════════════════════════
def task_data_ingestion(**context):
    import pandas as pd

    logging.info("=== TASK 2: Data Ingestion ===")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Titanic dataset not found at {DATA_PATH}. "
            "Please place Titanic-Dataset.csv in the ./data folder."
        )

    df = pd.read_csv(DATA_PATH)

    logging.info(f"Dataset Shape: {df.shape}")
    logging.info(f"Columns: {list(df.columns)}")

    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)

    logging.info("=== Missing Values Count ===")
    for col in df.columns:
        if missing[col] > 0:
            logging.info(f"  {col}: {missing[col]} ({missing_pct[col]}%)")

    # Push dataset path via XCom
    context['ti'].xcom_push(key='dataset_path', value=DATA_PATH)
    context['ti'].xcom_push(key='dataset_shape', value=str(df.shape))
    logging.info(f"Dataset path pushed via XCom: {DATA_PATH}")


# ════════════════════════════════════════════════════════════════════════════
# TASK 3 – Data Validation (with intentional retry demo)
# ════════════════════════════════════════════════════════════════════════════
_validation_attempt = 0  # module-level counter for retry demo


def task_data_validation(**context):
    import pandas as pd
    global _validation_attempt

    logging.info("=== TASK 3: Data Validation ===")

    dataset_path = context['ti'].xcom_pull(
        task_ids='data_ingestion', key='dataset_path')
    df = pd.read_csv(dataset_path)

    # Intentional failure on first attempt to demonstrate retry
    _validation_attempt += 1
    if _validation_attempt == 1:
        logging.warning("RETRY DEMO: Simulating transient failure on attempt 1")
        raise RuntimeError(
            "Intentional failure to demonstrate Airflow retry behavior. "
            "Task will retry automatically."
        )

    # Real validation
    for col, threshold in [('Age', 30), ('Embarked', 30)]:
        missing_pct = df[col].isnull().mean() * 100
        logging.info(f"{col} missing: {missing_pct:.2f}%")
        if missing_pct > threshold:
            raise ValueError(
                f"VALIDATION FAILED: {col} has {missing_pct:.2f}% missing "
                f"(threshold: {threshold}%)"
            )

    logging.info("Validation PASSED — all columns within acceptable thresholds.")


# ════════════════════════════════════════════════════════════════════════════
# TASK 4a – Handle Missing Values  (parallel)
# ════════════════════════════════════════════════════════════════════════════
def task_handle_missing(**context):
    import pandas as pd
    import pickle, base64

    logging.info("=== TASK 4a: Handle Missing Values ===")

    dataset_path = context['ti'].xcom_pull(
        task_ids='data_ingestion', key='dataset_path')
    df = pd.read_csv(dataset_path)

    # Fill Age with median; Embarked with mode
    age_median = df['Age'].median()
    df['Age'].fillna(age_median, inplace=True)
    logging.info(f"Age filled with median: {age_median:.2f}")

    embarked_mode = df['Embarked'].mode()[0]
    df['Embarked'].fillna(embarked_mode, inplace=True)
    logging.info(f"Embarked filled with mode: {embarked_mode}")

    # Cabin has too many missing values — drop it
    df.drop(columns=['Cabin'], inplace=True, errors='ignore')
    logging.info("Dropped 'Cabin' column (>70% missing)")

    df_b64 = base64.b64encode(pickle.dumps(df)).decode('utf-8')
    context['ti'].xcom_push(key='df_missing_handled', value=df_b64)
    logging.info(f"DataFrame after missing-value handling: {df.shape}")


# ════════════════════════════════════════════════════════════════════════════
# TASK 4b – Feature Engineering  (parallel)
# ════════════════════════════════════════════════════════════════════════════
def task_feature_engineering(**context):
    import pandas as pd
    import pickle, base64

    logging.info("=== TASK 4b: Feature Engineering ===")

    dataset_path = context['ti'].xcom_pull(
        task_ids='data_ingestion', key='dataset_path')
    df = pd.read_csv(dataset_path)

    # FamilySize and IsAlone
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone']    = (df['FamilySize'] == 1).astype(int)

    logging.info("Created FamilySize and IsAlone features")
    logging.info(f"IsAlone distribution:\n{df['IsAlone'].value_counts().to_dict()}")

    df_b64 = base64.b64encode(pickle.dumps(df)).decode('utf-8')
    context['ti'].xcom_push(key='df_features', value=df_b64)
    logging.info(f"DataFrame after feature engineering: {df.shape}")


# ════════════════════════════════════════════════════════════════════════════
# TASK 5 – Data Encoding
# ════════════════════════════════════════════════════════════════════════════
def task_data_encoding(**context):
    import pandas as pd
    import pickle, base64

    logging.info("=== TASK 5: Data Encoding ===")

    # Pull both parallel results and merge
    df_missing_b64  = context['ti'].xcom_pull(
        task_ids='handle_missing', key='df_missing_handled')
    df_features_b64 = context['ti'].xcom_pull(
        task_ids='feature_engineering', key='df_features')

    df_missing  = pickle.loads(base64.b64decode(df_missing_b64))
    df_features = pickle.loads(base64.b64decode(df_features_b64))

    # Merge: start from missing-handled df, add engineered columns
    df = df_missing.copy()
    df['FamilySize'] = df_features['FamilySize'].values
    df['IsAlone']    = df_features['IsAlone'].values

    # Drop Cabin if still present
    df.drop(columns=['Cabin'], inplace=True, errors='ignore')

    # Encode Sex
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

    # Encode Embarked
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

    # Drop irrelevant columns
    drop_cols = ['Name', 'Ticket', 'PassengerId']
    df.drop(columns=drop_cols, inplace=True, errors='ignore')

    logging.info(f"Final encoded columns: {list(df.columns)}")
    logging.info(f"Encoded DataFrame shape: {df.shape}")

    df_b64 = base64.b64encode(pickle.dumps(df)).decode('utf-8')
    context['ti'].xcom_push(key='df_encoded', value=df_b64)


# ════════════════════════════════════════════════════════════════════════════
# TASK 6 – Model Training with MLflow
# ════════════════════════════════════════════════════════════════════════════
def task_model_training(**context):
    import pandas as pd
    import pickle, base64
    import mlflow
    import mlflow.sklearn
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    logging.info("=== TASK 6: Model Training with MLflow ===")

    df_b64 = context['ti'].xcom_pull(
        task_ids='data_encoding', key='df_encoded')
    df = pickle.loads(base64.b64decode(df_b64))

    X = df.drop('Survived', axis=1)
    y = df['Survived']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=HYPERPARAMS['test_size'],
        random_state=HYPERPARAMS['random_state']
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        logging.info(f"MLflow run_id: {run_id}")

        # Log hyperparameters
        mlflow.log_param('model_type',   HYPERPARAMS['model_type'])
        mlflow.log_param('n_estimators', HYPERPARAMS['n_estimators'])
        mlflow.log_param('max_depth',    HYPERPARAMS['max_depth'])
        mlflow.log_param('test_size',    HYPERPARAMS['test_size'])
        mlflow.log_param('random_state', HYPERPARAMS['random_state'])
        mlflow.log_param('train_size',   X_train.shape[0])
        mlflow.log_param('test_size_rows', X_test.shape[0])
        mlflow.log_param('features',     str(list(X.columns)))

        # Train model
        model = RandomForestClassifier(
            n_estimators=HYPERPARAMS['n_estimators'],
            max_depth=HYPERPARAMS['max_depth'],
            random_state=HYPERPARAMS['random_state']
        )
        model.fit(X_train, y_train)
        logging.info("Model training complete")

        # Log model artifact
        mlflow.sklearn.log_model(model, artifact_path='model')
        mlflow.log_metric('dataset_size', len(df))

        # Serialize and push via XCom
        model_b64  = base64.b64encode(pickle.dumps(model)).decode('utf-8')
        X_test_b64 = base64.b64encode(pickle.dumps(X_test)).decode('utf-8')
        y_test_b64 = base64.b64encode(pickle.dumps(y_test)).decode('utf-8')

        context['ti'].xcom_push(key='model',    value=model_b64)
        context['ti'].xcom_push(key='X_test',   value=X_test_b64)
        context['ti'].xcom_push(key='y_test',   value=y_test_b64)
        context['ti'].xcom_push(key='run_id',   value=run_id)

    logging.info(f"MLflow run completed: {run_id}")


# ════════════════════════════════════════════════════════════════════════════
# TASK 7 – Model Evaluation
# ════════════════════════════════════════════════════════════════════════════
def task_model_evaluation(**context):
    import pickle, base64
    import mlflow
    from sklearn.metrics import (accuracy_score, precision_score,
                                  recall_score, f1_score)

    logging.info("=== TASK 7: Model Evaluation ===")

    model    = pickle.loads(base64.b64decode(
        context['ti'].xcom_pull(task_ids='model_training', key='model')))
    X_test   = pickle.loads(base64.b64decode(
        context['ti'].xcom_pull(task_ids='model_training', key='X_test')))
    y_test   = pickle.loads(base64.b64decode(
        context['ti'].xcom_pull(task_ids='model_training', key='y_test')))
    run_id   = context['ti'].xcom_pull(task_ids='model_training', key='run_id')

    y_pred = model.predict(X_test)

    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)

    logging.info(f"Accuracy  : {accuracy:.4f}")
    logging.info(f"Precision : {precision:.4f}")
    logging.info(f"Recall    : {recall:.4f}")
    logging.info(f"F1-Score  : {f1:.4f}")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric('accuracy',  accuracy)
        mlflow.log_metric('precision', precision)
        mlflow.log_metric('recall',    recall)
        mlflow.log_metric('f1_score',  f1)

    context['ti'].xcom_push(key='accuracy', value=accuracy)
    context['ti'].xcom_push(key='run_id',   value=run_id)
    logging.info("Metrics logged to MLflow")


# ════════════════════════════════════════════════════════════════════════════
# TASK 8 – Branching Logic
# ════════════════════════════════════════════════════════════════════════════
def task_branch_logic(**context):
    accuracy = context['ti'].xcom_pull(
        task_ids='model_evaluation', key='accuracy')
    logging.info(f"Branching on accuracy = {accuracy:.4f} (threshold={ACCURACY_THRESHOLD})")

    if accuracy >= ACCURACY_THRESHOLD:
        logging.info("→ Routing to: register_model")
        return 'register_model'
    else:
        logging.info("→ Routing to: reject_model")
        return 'reject_model'


# ════════════════════════════════════════════════════════════════════════════
# TASK 9a – Model Registration
# ════════════════════════════════════════════════════════════════════════════
def task_register_model(**context):
    import mlflow
    from mlflow.tracking import MlflowClient

    logging.info("=== TASK 9a: Model Registration ===")

    run_id   = context['ti'].xcom_pull(task_ids='model_evaluation', key='run_id')
    accuracy = context['ti'].xcom_pull(task_ids='model_evaluation', key='accuracy')

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    model_uri  = f"runs:/{run_id}/model"
    model_name = "TitanicSurvivalModel"

    result = mlflow.register_model(model_uri, model_name)
    logging.info(f"Model registered: {model_name} v{result.version}")

    client.set_registered_model_tag(
        model_name, 'accuracy', str(round(accuracy, 4)))
    client.set_registered_model_tag(
        model_name, 'n_estimators', str(HYPERPARAMS['n_estimators']))
    client.set_registered_model_tag(
        model_name, 'max_depth', str(HYPERPARAMS['max_depth']))

    logging.info(f"Model registered successfully with accuracy {accuracy:.4f}")


# ════════════════════════════════════════════════════════════════════════════
# TASK 9b – Reject Model
# ════════════════════════════════════════════════════════════════════════════
def task_reject_model(**context):
    import mlflow

    logging.info("=== TASK 9b: Model Rejected ===")

    run_id   = context['ti'].xcom_pull(task_ids='model_evaluation', key='run_id')
    accuracy = context['ti'].xcom_pull(task_ids='model_evaluation', key='accuracy')

    rejection_reason = (
        f"Model rejected: accuracy {accuracy:.4f} is below "
        f"threshold {ACCURACY_THRESHOLD}. "
        f"Hyperparams used — n_estimators={HYPERPARAMS['n_estimators']}, "
        f"max_depth={HYPERPARAMS['max_depth']}."
    )
    logging.warning(rejection_reason)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag('model_status',    'REJECTED')
        mlflow.set_tag('rejection_reason', rejection_reason)

    logging.info("Rejection reason logged to MLflow.")


# ════════════════════════════════════════════════════════════════════════════
# DAG Definition
# ════════════════════════════════════════════════════════════════════════════
with DAG(
    dag_id='mlops_airflow_mlflow_pipeline',
    default_args=default_args,
    description='End-to-end MLOps pipeline: Titanic survival prediction',
    schedule_interval=None,           # Manual trigger for each run
    catchup=False,
    tags=['mlops', 'titanic', 'mlflow'],
) as dag:

    # ── Start ────────────────────────────────────────────────────────────────
    start = DummyOperator(task_id='start')

    # ── Task 2: Data Ingestion ───────────────────────────────────────────────
    data_ingestion = PythonOperator(
        task_id='data_ingestion',
        python_callable=task_data_ingestion,
    )

    # ── Task 3: Data Validation (retries=2 from default_args) ───────────────
    data_validation = PythonOperator(
        task_id='data_validation',
        python_callable=task_data_validation,
        retries=2,
        retry_delay=timedelta(seconds=20),
    )

    # ── Task 4a: Handle Missing (parallel) ──────────────────────────────────
    handle_missing = PythonOperator(
        task_id='handle_missing',
        python_callable=task_handle_missing,
    )

    # ── Task 4b: Feature Engineering (parallel) ─────────────────────────────
    feature_engineering = PythonOperator(
        task_id='feature_engineering',
        python_callable=task_feature_engineering,
    )

    # ── Task 5: Data Encoding ────────────────────────────────────────────────
    data_encoding = PythonOperator(
        task_id='data_encoding',
        python_callable=task_data_encoding,
    )

    # ── Task 6: Model Training ───────────────────────────────────────────────
    model_training = PythonOperator(
        task_id='model_training',
        python_callable=task_model_training,
    )

    # ── Task 7: Model Evaluation ─────────────────────────────────────────────
    model_evaluation = PythonOperator(
        task_id='model_evaluation',
        python_callable=task_model_evaluation,
    )

    # ── Task 8: Branch ───────────────────────────────────────────────────────
    branch = BranchPythonOperator(
        task_id='branch_accuracy_check',
        python_callable=task_branch_logic,
    )

    # ── Task 9a: Register ────────────────────────────────────────────────────
    register_model = PythonOperator(
        task_id='register_model',
        python_callable=task_register_model,
    )

    # ── Task 9b: Reject ──────────────────────────────────────────────────────
    reject_model = PythonOperator(
        task_id='reject_model',
        python_callable=task_reject_model,
    )

    # ── End ──────────────────────────────────────────────────────────────────
    end = DummyOperator(
        task_id='end',
        trigger_rule='none_failed_min_one_success',
    )

    # ════════════════════════════════════════════════════════════════════════
    # DAG Dependency Chain  (no cyclic dependencies)
    #
    #  start
    #    └─► data_ingestion
    #          └─► data_validation
    #                ├─► handle_missing  ─┐
    #                └─► feature_eng     ─┴─► data_encoding
    #                                           └─► model_training
    #                                                 └─► model_evaluation
    #                                                       └─► branch
    #                                                           ├─► register_model ─┐
    #                                                           └─► reject_model   ─┴─► end
    # ════════════════════════════════════════════════════════════════════════

    start >> data_ingestion >> data_validation
    data_validation >> [handle_missing, feature_engineering]
    [handle_missing, feature_engineering] >> data_encoding
    data_encoding >> model_training >> model_evaluation >> branch
    branch >> [register_model, reject_model]
    [register_model, reject_model] >> end
