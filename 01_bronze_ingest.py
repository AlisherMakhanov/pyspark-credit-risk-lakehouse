import time
from pyspark.sql import functions as F
from spark_helper import get_spark

spark = get_spark("01_Bronze_Ingest")

# Eşleme: tablo adı -> kaynak CSV yolu
tables = {
    "application_train": "data/application_train.csv",
    "bureau": "data/bureau.csv",
    "installments_payments": "data/installments_payments.csv",
}

bronze_base = "lakehouse/bronze"

for name, csv_path in tables.items():
    start = time.time()
    print(f"\n--- Yukleniyor: {name} <- {csv_path} ---")

    # Ham CSV değerleri değiştirilmeden okunur (Bronze = kaynağın birebir kopyası)
    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(csv_path)
    )

    # Delta Lake formatında kaydedilir (Parquet + _delta_log işlem günlüğü)
    target_path = f"{bronze_base}/{name}"
    df.write.format("delta").mode("overwrite").save(target_path)

    # Doğrulama için Delta tablosundan geri okunur
    delta_df = spark.read.format("delta").load(target_path)
    row_count = delta_df.count()
    col_count = len(delta_df.columns)
    elapsed = time.time() - start

    print(
        f"OK: {name} -> {target_path} | "
        f"Satir: {row_count:,} | Sutun: {col_count} | Sure: {elapsed:.1f} sn"
    )

# Hedef değişken TARGET hızlı denetimi (0 = ödendi, 1 = temerrüt)
print("\n=== application_train (Bronze) TARGET Sinif Dengesi ===")
app_bronze = spark.read.format("delta").load(f"{bronze_base}/application_train")
total = app_bronze.count()

(
    app_bronze.groupBy("TARGET")
    .count()
    .withColumn("percent", F.round(F.col("count") * 100.0 / total, 2))
    .orderBy("TARGET")
    .show()
)

spark.stop()