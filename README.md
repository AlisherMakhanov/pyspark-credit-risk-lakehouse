# 🏦 Credit Risk Scoring & Analytics Platform

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-ETL_%26_SQL-E25A1C?style=flat-square&logo=apachespark&logoColor=white)
![Delta Lake](https://img.shields.io/badge/Delta_Lake-Medallion_Architecture-00ADD4?style=flat-square)
![Spark MLlib](https://img.shields.io/badge/Spark_MLlib-GBTClassifier-C94A17?style=flat-square)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Serving_Layer-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat-square&logo=docker&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Live_Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

## 📌 Project Overview

An end-to-end **Data Engineering** and **Machine Learning** platform for credit risk scoring and portfolio analytics, built on the **Home Credit Default Risk** dataset (**15.63M+ rows**).

The pipeline transforms raw multi-table CSVs through a **Medallion Architecture (Bronze → Silver → Gold)** in **Delta Lake**, trains and evaluates classification models in **Spark MLlib**, serves an indexed **Star Schema** in **PostgreSQL (Docker)**, and powers an interactive **Streamlit** dashboard with **real-time credit scoring**.

> **Language note:** The Streamlit interface, code comments, and run logs are in Turkish.

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Data Processing** | PySpark, Spark SQL | Distributed ETL, aggregations, feature engineering |
| **Lakehouse Storage** | Delta Lake | ACID tables, Medallion layers, `OPTIMIZE`, Time Travel |
| **Machine Learning** | Spark MLlib | `PipelineModel`, `GBTClassifier`, `LogisticRegression`, `RandomForestClassifier` |
| **Serving Database** | PostgreSQL (Docker) | JDBC export, indexed Star Schema (`PK`/`FK`) for fast queries |
| **App & Visualization** | Streamlit, Plotly | Interactive portfolio analytics & live risk scoring UI |
| **Core Environment** | Python 3.11, pandas | Helper utilities, local orchestration & data inspection |

---

## 🏗️ Pipeline Architecture

```text
Raw CSV Files (15,629,340 rows)
   └─► Bronze (Delta Lake)      : 01_bronze_ingest.py    (unchanged raw snapshot)
        └─► Silver (Delta Lake) : 02_silver_transform.py (cleaning, ratios, 1:N → 1:1 agg)
             └─► Gold (Delta)   : 03_gold_warehouse.py   (Star Schema + ml_features OBT)
                  ├─► Spark MLlib  : 04_ml_scoring.py    (PipelineModel + GBTClassifier)
                  └─► PostgreSQL   : 05_load_postgres.py (Docker JDBC serving layer)
                       └─► Streamlit: app.py             (analytics + live scoring UI)
```

| Script | Responsibility |
| :--- | :--- |
| `spark_helper.py` | Shared SparkSession, Delta Lake, and Windows/Hadoop JVM configuration |
| `01_bronze_ingest.py` | Ingests raw CSVs into Delta Lake Bronze tables and audits `TARGET` balance |
| `02_silver_transform.py` | Fixes anomalies, fills missing values, builds financial ratios, aggregates `1:N` histories |
| `03_gold_warehouse.py` | Builds Star Schema (`dim_client`, `dim_bureau_summary`, `dim_payment_history`, `fact_credit_application`) and `ml_features` (`307,511 × 52`) |
| `04_ml_scoring.py` | Trains and compares 3 MLlib models with class weighting; saves the best `PipelineModel` |
| `05_load_postgres.py` | Loads Gold tables into PostgreSQL via JDBC with primary/foreign keys and indexes |
| `06_delta_maintenance.py` | Runs Delta Lake `OPTIMIZE`, inspects `_delta_log` history, and verifies Time Travel |
| `app.py` | Streamlit dashboard reading Star Schema data from PostgreSQL and running live ML scoring |

---

## ⚙️ Key Engineering Highlights

- **Scale & Fan-Out Prevention:** Processed `application_train.csv` (**307,511**), `bureau.csv` (**1,716,428**), and `installments_payments.csv` (**13,605,401**). Aggregated `1:N` histories to `SK_ID_CURR` before joining (e.g., client `342472`: 204 payment rows → 1 row).
- **Data Quality & Flags:** Detected and flagged `DAYS_EMPLOYED = 365243` anomalies (`employed_days_anomaly = 1`), converted negative day offsets into years, and added `has_bureau_history` / `has_payment_history` indicators (clients without bureau history but with payment records showed **10.27%** default rate vs **7.84%** with both).
- **Delta Lake Maintenance:** `OPTIMIZE` compacted `gold/ml_features` from **8 files (22.74 MB)** down to **1 file (21.63 MB)**; verified Time Travel (`versionAsOf = 0` matches the current **307,511** rows).
- **Decoupled Serving Layer:** Heavy batch ETL and ML run in PySpark/Delta Lake, while Streamlit reads fast indexed tables from **PostgreSQL** (`localhost:5432`, DB `kredi_risk_db`) and loads the saved `PipelineModel` on demand for live scoring.

---

## 🤖 Machine Learning Results (Test Set: 61,278 Applications)

Due to severe class imbalance (**8.07%** default rate), raw accuracy (**91.93%** baseline) is misleading. Training applies `class_weight = 11.39` and focuses on **ROC AUC**, **PR AUC**, and **Recall**.

| Model | ROC AUC | PR AUC | F1 | Precision | Recall | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GBTClassifier *(selected)*** | **0.7570** | **0.2339** | **0.7673** | **16.6%** | **67.8%** | 23.4s |
| LogisticRegression | 0.7510 | 0.2242 | 0.7597 | 16.2% | 68.2% | 33.0s |
| RandomForestClassifier | 0.7405 | 0.2113 | 0.7656 | 16.2% | 65.6% | 21.8s |

### Risk Segmentation (`score = 300 + (1 - p) * 550`)

| Segment | Applications | Defaults | Actual Default Rate | Avg Score |
| :--- | :---: | :---: | :---: | :---: |
| **Düşük Risk (Low)** | 27,400 | 711 | **2.59%** | 728 |
| **Orta Risk (Medium)** | 24,011 | 2,023 | **8.43%** | 583 |
| **Yüksek Risk (High)** | 9,867 | 2,211 | **22.41%** | 437 |

Applications in the **High Risk** group default **8.65×** more often than those in **Low Risk**.

> **Note on preprocessing & calibration:** Initial median imputation runs in Silver via `approxQuantile`; `StringIndexer`, `OneHotEncoder`, `Imputer`, `VectorAssembler`, and `StandardScaler` are fitted on the training split inside `04_ml_scoring.py`. Because of `class_weight`, scores serve as relative risk rankings rather than calibrated absolute probabilities.

---

## 📁 Repository Structure

```text
pyspark-credit-risk-lakehouse/
├── 01_bronze_ingest.py
├── 02_silver_transform.py
├── 03_gold_warehouse.py
├── 04_ml_scoring.py
├── 05_load_postgres.py
├── 06_delta_maintenance.py
├── app.py
├── spark_helper.py
├── delta_results.txt        # Delta OPTIMIZE, history & Time Travel logs
├── ml_results.txt           # Spark MLlib evaluation & segmentation logs
├── pg_results.txt           # PostgreSQL row-count & UTF-8 check logs
├── requirements.txt
├── .gitignore
└── README.md
```

*(Raw Kaggle CSVs in `data/` and generated Delta Lake tables in `lakehouse/` are excluded via `.gitignore`.)*

---

## 🚀 How to Run Locally

1. **Download data:** Place Home Credit Default Risk CSVs (`application_train.csv`, `bureau.csv`, `installments_payments.csv`) into `data/`.
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(On Windows, Java + Hadoop `winutils`/DLL are required — update `HADOOP_HOME` in `spark_helper.py` and `06_delta_maintenance.py` if your path differs.)*
3. **Start PostgreSQL (Docker):** Run a container (`postgres-kredi`, port `5432`, database `kredi_risk_db`). Set the `PG_PASSWORD` environment variable if not using the local default (`postgres`).
4. **Run the pipeline sequentially:**
   ```bash
   python 01_bronze_ingest.py
   python 02_silver_transform.py
   python 03_gold_warehouse.py
   python 04_ml_scoring.py
   python 05_load_postgres.py
   python 06_delta_maintenance.py
   ```
5. **Launch the dashboard:**
   ```bash
   streamlit run app.py
   ```

---

## 🔮 Future Improvements

- Add dashboard screenshots and demo GIFs under `docs/`
- Include probability calibration checks and feature importance plots (e.g., SHAP/tree importances)
- Containerize the Spark ETL and Streamlit app via `docker-compose.yml` for one-command startup