import os
import sys


def get_spark(app_name: str = "KrediRiskProjesi"):
    # Spark driver ve worker için Python 3.11 (spark_env) sabitlenir
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ["HADOOP_HOME"] = "C:\\hadoop"
    os.environ["PATH"] = "C:\\hadoop\\bin;" + os.environ.get("PATH", "")

    from pyspark.sql import SparkSession
    from delta import configure_spark_with_delta_pip

    builder = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        # ~15M satır işlemek için driver belleği 3 GB olarak ayarlanır
        .config("spark.driver.memory", "3g")
        # Shuffle bölüm sayısı küme varsayılanı 200'den yerel bilgisayar için 8'e düşürülür
        .config("spark.sql.shuffle.partitions", "8")
    )

    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    # hadoop.dll doğrudan mevcut sürecin JVM ortamına yüklenir
    jvm = spark.sparkContext._jvm
    jvm.java.lang.System.setProperty("hadoop.home.dir", "C:\\hadoop")
    jvm.java.lang.System.load("C:/hadoop/bin/hadoop.dll")

    return spark