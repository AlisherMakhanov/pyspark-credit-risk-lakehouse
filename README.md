# Credit Risk Scoring & Analytics Platform

End-to-end data engineering and credit risk scoring platform built with **PySpark**, **Delta Lake (Medallion Architecture)**, **Spark MLlib**, **PostgreSQL (Docker)**, and **Streamlit** on the Home Credit Default Risk dataset (**15.6M+ rows**).

> Note: The Streamlit UI, script comments, and presentation outputs are in Turkish.

## Architecture

```text
Raw CSV (15.63M rows)
   └─► Bronze (Delta Lake)     : 01_bronze_ingest.py    (unchanged raw snapshot)
        └─► Silver (Delta Lake): 02_silver_transform.py (anomaly cleanup, ratios, 1:N -> 1:1 agg)
             └─► Gold (Delta)  : 03_gold_warehouse.py   (Star Schema + ml_features 307,511 x 52)
                  ├─► Spark MLlib  : 04_ml_scoring.py     (PipelineModel + GBTClassifier)
                  └─► PostgreSQL   : 05_load_postgres.py  (Docker JDBC serving layer, PK/FK/idx)
                       └─► Streamlit: app.py              (analytics + live scoring UI)
```

Additional maintenance script: `06_delta_maintenance.py` (`OPTIMIZE`, `_delta_log` history, Time Travel).

## Key Engineering Highlights

- **Scale & Granularity:** Processed `application_train.csv` (307,511), `bureau.csv` (1,716,428), and `installments_payments.csv` (13,605,401). Aggregated 1:N histories to `SK_ID_CURR` before joining to prevent fan-out (e.g., client `342472`: 204 payment rows -> 1 row).
- **Data Quality:** Flagged `DAYS_EMPLOYED = 365243` anomalies (`employed_days_anomaly = 1`), handled negative day offsets, and added `has_bureau_history` / `has_payment_history` flags (clients without bureau records but with payment history showed **10.27%** default rate vs **7.84%** with both).
- **Delta Lake Features:** `OPTIMIZE` compacted `gold/ml_features` from **8 files (22.74 MB)** to **1 file (21.63 MB)**. Verified Time Travel (`versionAsOf=0` matches current **307,511** rows).
- **Serving Separation:** Batch ETL and ML run on Spark/Delta Lake; Streamlit reads fast indexed Star Schema tables from PostgreSQL (`localhost:5432`, DB `kredi_risk_db`), loading the saved `PipelineModel` on demand for live scoring.

## Model Results (Test Set: 61,278 Applications)

Due to class imbalance (**8.07%** default rate), `Accuracy` (baseline 91.93%) is misleading. Training uses `class_weight = 11.39` and evaluates `ROC AUC`, `PR AUC`, and `Recall`.

| Model | ROC AUC | PR AUC | F1 | Precision | Recall | Time |
|---|---:|---:|---:|---:|---:|---:|
| **GBTClassifier (selected)** | **0.7570** | **0.2339** | **0.7673** | **16.6%** | **67.8%** | 23.4s |
| LogisticRegression | 0.7510 | 0.2242 | 0.7597 | 16.2% | 68.2% | 33.0s |
| RandomForestClassifier | 0.7405 | 0.2113 | 0.7656 | 16.2% | 65.6% | 21.8s |

Risk segmentation (`300 + (1 - p) * 550`, validated against actual test default rates):
- **Düşük Risk** (avg score 728): **2.59%** default rate (711 / 27,400)
- **Orta Risk** (avg score 583): **8.43%** default rate (2,023 / 24,011)
- **Yüksek Risk** (avg score 437): **22.41%** default rate (2,211 / 9,867) — **8.65x** higher than low risk

*Note on preprocessing & calibration:* Initial median imputation runs in Silver via `approxQuantile`; `StringIndexer`, `OneHotEncoder`, `Imputer`, `VectorAssembler`, and `StandardScaler` are fitted on the training split inside `04_ml_scoring.py`. Because of `class_weight`, scores act as risk ranking rather than calibrated absolute probabilities.

## How to Run Locally

1. Download the **Home Credit Default Risk** CSVs (`application_train.csv`, `bureau.csv`, `installments_payments.csv`) from Kaggle into `data/`.
2. Install dependencies: `pip install -r requirements.txt` (Java + Hadoop winutils/DLL required on Windows — update `HADOOP_HOME` in `spark_helper.py` and `06_delta_maintenance.py` if needed).
3. Start a PostgreSQL Docker container (`postgres-kredi`, port `5432`, database `kredi_risk_db`). Set `PG_PASSWORD` environment variable if not using the local default (`postgres`).
4. Run the pipeline sequentially:
```bash
python 01_bronze_ingest.py
python 02_silver_transform.py
python 03_gold_warehouse.py
python 04_ml_scoring.py
python 05_load_postgres.py
python 06_delta_maintenance.py
```
5. Launch the dashboard: `streamlit run app.py`
