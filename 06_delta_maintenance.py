import os
import sys
import time

# Windows ortaminda Spark icin Python ve Hadoop ayarlari
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["HADOOP_HOME"] = "C:\\hadoop"
os.environ["PATH"] = "C:\\hadoop\\bin;" + os.environ.get("PATH", "")

TARGET_PATH = "lakehouse/gold/ml_features"


def main():
    t0 = time.time()

    print("=== [1/4] _delta_log klasoru kontrol ediliyor ===")
    log_dir = os.path.join(TARGET_PATH, "_delta_log")
    if os.path.exists(log_dir):
        files = sorted(os.listdir(log_dir))
        print(f"Klasor: {log_dir} ({len(files)} dosya)")
        for f in files[:10]:
            print(f"  - {f}")
    else:
        print(f"UYARI: {log_dir} bulunamadi!")
        return

    print("\n=== [2/4] Spark + Delta oturumu baslatiliyor ===")
    from pyspark.sql import SparkSession
    from delta import configure_spark_with_delta_pip
    from delta.tables import DeltaTable

    builder = (
        SparkSession.builder
        .appName("06_Delta_Maintenance")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    jvm = spark.sparkContext._jvm
    jvm.java.lang.System.setProperty("hadoop.home.dir", "C:\\hadoop")
    jvm.java.lang.System.load("C:/hadoop/bin/hadoop.dll")

    dt = DeltaTable.forPath(spark, TARGET_PATH)

    before = dt.detail().select("numFiles", "sizeInBytes").first()
    print(f"OPTIMIZE oncesi -> dosya sayisi: {before['numFiles']} | boyut: {before['sizeInBytes'] / (1024*1024):.2f} MB")

    print("\n=== [3/4] OPTIMIZE (kucuk dosya birlestirme) calistiriliyor ===")
    dt.optimize().executeCompaction()

    after = dt.detail().select("numFiles", "sizeInBytes").first()
    print(f"OPTIMIZE sonrasi -> dosya sayisi: {after['numFiles']} | boyut: {after['sizeInBytes'] / (1024*1024):.2f} MB")

    print("\n=== [4/4] Surum gecmisi (History) ve Time Travel testi ===")
    dt.history().select("version", "timestamp", "operation").show(truncate=False)

    cnt_v0 = spark.read.format("delta").option("versionAsOf", 0).load(TARGET_PATH).count()
    cnt_now = spark.read.format("delta").load(TARGET_PATH).count()
    print(f"Time Travel -> Surum 0 satir: {cnt_v0:,} | Guncel satir: {cnt_now:,}")
    print(f"Dogrulama   -> {'BASARILI (esit)' if cnt_v0 == cnt_now else 'FARKLI!'}")

    spark.stop()
    print(f"\nTAMAM! Sure: {time.time() - t0:.1f} sn.")


if __name__ == "__main__":
    main()