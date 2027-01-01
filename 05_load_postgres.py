import os
import sys
import time
import psycopg2

# Windows ortaminda Spark icin Python ve Hadoop ayarlari
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["HADOOP_HOME"] = "C:\\hadoop"
os.environ["PATH"] = "C:\\hadoop\\bin;" + os.environ.get("PATH", "")

# PostgreSQL baglanti bilgileri (Docker: postgres-kredi)
PG_HOST = "localhost"
PG_PORT = 5432
PG_DB = "kredi_risk_db"
PG_USER = "postgres"
PG_PASSWORD = os.getenv("PG_PASSWORD", "postgres")
JDBC_URL = f"jdbc:postgresql://{PG_HOST}:{PG_PORT}/{PG_DB}"

TABLES = [
    ("dim_client", "lakehouse/gold/dim_client"),
    ("dim_bureau_summary", "lakehouse/gold/dim_bureau_summary"),
    ("dim_payment_history", "lakehouse/gold/dim_payment_history"),
    ("fact_credit_application", "lakehouse/gold/fact_credit_application"),
    ("credit_risk_scores", "lakehouse/gold/credit_risk_scores"),
    ("model_metrics", "lakehouse/gold/model_metrics"),
]


def get_pg_conn():
    conn = psycopg2.connect(
        host=PG_HOST,
        port=PG_PORT,
        dbname=PG_DB,
        user=PG_USER,
        password=PG_PASSWORD,
    )
    conn.set_client_encoding("UTF8")
    conn.autocommit = True
    return conn


def main():
    start_all = time.time()

    # ==========================================================
    # 1. BAGLANTI KONTROLU VE ESKI TABLOLARIN TEMIZLENMESI
    # ==========================================================
    print("=== [1/4] PostgreSQL baglantisi kontrol ediliyor ===")
    conn = get_pg_conn()
    cur = conn.cursor()

    # Tekrar calistirmalarda (idempotency) Foreign Key hatasi olmamasi icin CASCADE ile temizleme
    drop_sql = """
        DROP TABLE IF EXISTS
            credit_risk_scores,
            fact_credit_application,
            dim_payment_history,
            dim_bureau_summary,
            dim_client,
            model_metrics
        CASCADE;
    """
    cur.execute(drop_sql)
    print(f"OK: {PG_DB} baglantisi basarili ve eski tablolar temizlendi.")

    # ==========================================================
    # 2. SPARK + DELTA + POSTGRESQL JDBC OTURUMUNUN BASLATILMASI
    # ==========================================================
    print("\n=== [2/4] Spark oturumu (Delta + PostgreSQL JDBC) baslatiliyor ===")
    from pyspark.sql import SparkSession
    from delta import configure_spark_with_delta_pip

    builder = (
        SparkSession.builder
        .appName("05_Load_PostgreSQL")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.driver.memory", "3g")
        .config("spark.sql.shuffle.partitions", "8")
    )

    spark = configure_spark_with_delta_pip(
        builder,
        extra_packages=["org.postgresql:postgresql:42.7.3"],
    ).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    jvm = spark.sparkContext._jvm
    jvm.java.lang.System.setProperty("hadoop.home.dir", "C:\\hadoop")
    jvm.java.lang.System.load("C:/hadoop/bin/hadoop.dll")

    # ==========================================================
    # 3. GOLD DELTA TABLOLARININ JDBC ILE YUKLENMESI
    # ==========================================================
    print("\n=== [3/4] Gold tablolari PostgreSQL veritabanina yaziliyor ===")
    for table_name, delta_path in TABLES:
        t0 = time.time()
        df = spark.read.format("delta").load(delta_path)
        # PostgreSQL'de tirnaksiz SQL sorgulari icin sutun isimleri kucuk harfe cevrilir
        df = df.toDF(*[c.lower() for c in df.columns])

        (
            df.write
            .format("jdbc")
            .option("url", JDBC_URL)
            .option("dbtable", f"public.{table_name}")
            .option("user", PG_USER)
            .option("password", PG_PASSWORD)
            .option("driver", "org.postgresql.Driver")
            .option("batchsize", "10000")
            .mode("overwrite")
            .save()
        )
        print(f"OK: public.{table_name} yuklendi | Sure: {time.time() - t0:.1f} sn")

    spark.stop()

    # ==========================================================
    # 4. KISITLAMALAR (PK/FK), INDEKSLER VE DOGRULAMA SORGULARI
    # ==========================================================
    print("\n=== [4/4] PK, FK ve indeksler olusturuluyor ===")
    ddl_statements = [
        "ALTER TABLE dim_client ADD CONSTRAINT pk_dim_client PRIMARY KEY (sk_id_curr);",
        "ALTER TABLE dim_bureau_summary ADD CONSTRAINT pk_dim_bureau PRIMARY KEY (sk_id_curr);",
        "ALTER TABLE dim_payment_history ADD CONSTRAINT pk_dim_payment PRIMARY KEY (sk_id_curr);",
        "ALTER TABLE fact_credit_application ADD CONSTRAINT pk_fact_app PRIMARY KEY (sk_id_curr);",
        "ALTER TABLE credit_risk_scores ADD CONSTRAINT pk_risk_scores PRIMARY KEY (sk_id_curr);",
        "ALTER TABLE model_metrics ADD CONSTRAINT pk_model_metrics PRIMARY KEY (model_name);",
        "ALTER TABLE fact_credit_application ADD CONSTRAINT fk_fact_client FOREIGN KEY (sk_id_curr) REFERENCES dim_client (sk_id_curr);",
        "ALTER TABLE fact_credit_application ADD CONSTRAINT fk_fact_bureau FOREIGN KEY (sk_id_curr) REFERENCES dim_bureau_summary (sk_id_curr);",
        "ALTER TABLE fact_credit_application ADD CONSTRAINT fk_fact_payment FOREIGN KEY (sk_id_curr) REFERENCES dim_payment_history (sk_id_curr);",
        "ALTER TABLE credit_risk_scores ADD CONSTRAINT fk_scores_fact FOREIGN KEY (sk_id_curr) REFERENCES fact_credit_application (sk_id_curr);",
        "CREATE INDEX idx_scores_segment ON credit_risk_scores (risk_segment);",
        "CREATE INDEX idx_scores_split ON credit_risk_scores (dataset_split);",
        "CREATE INDEX idx_client_age_group ON dim_client (age_group);",
        "CREATE INDEX idx_fact_target ON fact_credit_application (target);",
    ]
    for sql in ddl_statements:
        cur.execute(sql)
    print("OK: Tum Primary Key, Foreign Key ve indeksler eklendi.")

    print("\n=== Satir Sayisi Kontrolu (PostgreSQL) ===")
    for table_name, _ in TABLES:
        cur.execute(f"SELECT COUNT(*) FROM public.{table_name};")
        cnt = cur.fetchone()[0]
        print(f"  {table_name:<26}: {cnt:>10,}")

    print("\n=== Model Metrikleri (PostgreSQL) ===")
    cur.execute("""
        SELECT model_name, roc_auc, pr_auc, f1_score, is_best
        FROM public.model_metrics
        ORDER BY roc_auc DESC;
    """)
    for row in cur.fetchall():
        print(f"  {row[0]:<24} | ROC={row[1]:.4f} | PR={row[2]:.4f} | F1={row[3]:.4f} | best={row[4]}")

    print("\n=== Risk Segmenti ve UTF-8 Kontrolu (Test Kumesi) ===")
    cur.execute("""
        SELECT
            s.risk_segment,
            COUNT(*) AS basvuru,
            SUM(f.target) AS temerrut,
            ROUND(AVG(f.target)::numeric * 100, 2) AS temerrut_yuzde,
            ROUND(AVG(s.credit_score)::numeric, 0) AS ort_skor
        FROM public.credit_risk_scores s
        JOIN public.fact_credit_application f ON s.sk_id_curr = f.sk_id_curr
        WHERE s.dataset_split = 'test'
        GROUP BY s.risk_segment
        ORDER BY temerrut_yuzde;
    """)
    for row in cur.fetchall():
        print(f"  {row[0]:<14} | Basvuru={row[1]:>6,} | Temerrut={row[2]:>5,} | Oran=%{row[3]} | Ort Skor={row[4]}")

    cur.close()
    conn.close()
    print(f"\nTAMAM! Tum tablolar PostgreSQL'e yuklendi ({time.time() - start_all:.1f} sn).")


if __name__ == "__main__":
    main()