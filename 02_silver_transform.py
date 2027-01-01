import time
from pyspark.sql import functions as F
from spark_helper import get_spark

spark = get_spark("02_Silver_Transform")

bronze_base = "lakehouse/bronze"
silver_base = "lakehouse/silver"

# ==========================================================
# 1. ANA BAŞVURU TABLOSU TEMİZLİĞİ (application_train)
# ==========================================================
start = time.time()
print("\n--- [1/3] Isleniyor: application_train -> silver/application_clean ---")

app_raw = spark.read.format("delta").load(f"{bronze_base}/application_train")

# Bilinen çalışma süresi anomalisi sayısı kontrol edilir (365243 gün)
anomaly_cnt = app_raw.filter(F.col("DAYS_EMPLOYED") == 365243).count()
print(f"Bulunan DAYS_EMPLOYED == 365243 anomalisi: {anomaly_cnt:,}")

# Veri ambarı ve model için temel özellikler seçilir
selected_cols = [
    "SK_ID_CURR",
    "TARGET",
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "REGION_RATING_CLIENT",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
]

app_df = (
    app_raw.select(*selected_cols)
    .dropDuplicates(["SK_ID_CURR"])
    # Nadir cinsiyet değeri 'XNA' yerine 'Unknown' atanır
    .withColumn(
        "CODE_GENDER",
        F.when(F.col("CODE_GENDER") == "XNA", "Unknown").otherwise(F.col("CODE_GENDER"))
    )
    # Çalışma süresi anomalisi bayrağı korunur (genellikle emekli/çalışmayan)
    .withColumn(
        "employed_days_anomaly",
        F.when(F.col("DAYS_EMPLOYED") == 365243, 1).otherwise(0)
    )
    # Yaş ve çalışma süresi negatif gün değerinden yıla çevrilir
    .withColumn("age_years", F.round(-F.col("DAYS_BIRTH") / 365.25, 1))
    .withColumn(
        "employed_years",
        F.when(F.col("DAYS_EMPLOYED") == 365243, F.lit(0.0))
         .otherwise(F.round(-F.col("DAYS_EMPLOYED") / 365.25, 1))
    )
)

# Temel sayısal sütunlardaki eksik değerler medyanla doldurulur
impute_cols = [
    "CNT_FAM_MEMBERS",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
]

medians = {}
for c in impute_cols:
    med_val = app_df.approxQuantile(c, [0.5], 0.01)[0]
    medians[c] = round(float(med_val), 4)
    app_df = app_df.withColumn(c, F.coalesce(F.col(c), F.lit(float(med_val))))

print("Atanan medyan degerler:", medians)

# Özellik Mühendisliği: sıfıra bölme korumalı finansal oranlar
app_clean = (
    app_df
    .withColumn(
        "credit_to_income_ratio",
        F.when(F.col("AMT_INCOME_TOTAL") > 0,
               F.round(F.col("AMT_CREDIT") / F.col("AMT_INCOME_TOTAL"), 2))
         .otherwise(0.0)
    )
    .withColumn(
        "annuity_to_income_ratio",
        F.when(F.col("AMT_INCOME_TOTAL") > 0,
               F.round(F.col("AMT_ANNUITY") / F.col("AMT_INCOME_TOTAL"), 3))
         .otherwise(0.0)
    )
    .withColumn(
        "credit_to_goods_ratio",
        F.when(F.col("AMT_GOODS_PRICE") > 0,
               F.round(F.col("AMT_CREDIT") / F.col("AMT_GOODS_PRICE"), 2))
         .otherwise(1.0)
    )
    .withColumn(
        "credit_term_months",
        F.when(F.col("AMT_ANNUITY") > 0,
               F.round(F.col("AMT_CREDIT") / F.col("AMT_ANNUITY"), 1))
         .otherwise(0.0)
    )
    .withColumn(
        "income_per_family_member",
        F.when(F.col("CNT_FAM_MEMBERS") > 0,
               F.round(F.col("AMT_INCOME_TOTAL") / F.col("CNT_FAM_MEMBERS"), 2))
         .otherwise(F.col("AMT_INCOME_TOTAL"))
    )
    .withColumn(
        "ext_source_mean",
        F.round((F.col("EXT_SOURCE_1") + F.col("EXT_SOURCE_2") + F.col("EXT_SOURCE_3")) / 3.0, 4)
    )
    # Yıl bazlı sütunlar oluşturulduğu için eski teknik gün sütunları kaldırılır
    .drop("DAYS_BIRTH", "DAYS_EMPLOYED")
)

app_clean.write.format("delta").mode("overwrite").save(f"{silver_base}/application_clean")
print(
    f"OK: application_clean | Satir: {app_clean.count():,} | "
    f"Sutun: {len(app_clean.columns)} | Sure: {time.time() - start:.1f} sn"
)


# ==========================================================
# 2. KREDİ BÜROSU TOPLULAŞTIRMA (bureau -> müşteri başına 1 satır)
# ==========================================================
start = time.time()
print("\n--- [2/3] Toplulastiriliyor: bureau -> silver/bureau_agg ---")

bureau_raw = spark.read.format("delta").load(f"{bronze_base}/bureau")

bureau_agg = (
    bureau_raw
    .groupBy("SK_ID_CURR")
    .agg(
        F.count("SK_ID_BUREAU").alias("bureau_total_credits"),
        F.sum(F.when(F.col("CREDIT_ACTIVE") == "Active", 1).otherwise(0)).alias("bureau_active_credits"),
        F.sum(F.when(F.col("CREDIT_ACTIVE") == "Closed", 1).otherwise(0)).alias("bureau_closed_credits"),
        F.sum(F.when(F.col("CREDIT_ACTIVE") == "Bad debt", 1).otherwise(0)).alias("bureau_bad_debt_credits"),
        F.round(F.sum(F.coalesce(F.col("AMT_CREDIT_SUM"), F.lit(0.0))), 2).alias("bureau_total_credit_sum"),
        F.round(F.sum(F.coalesce(F.col("AMT_CREDIT_SUM_DEBT"), F.lit(0.0))), 2).alias("bureau_total_debt"),
        F.round(F.sum(F.coalesce(F.col("AMT_CREDIT_SUM_OVERDUE"), F.lit(0.0))), 2).alias("bureau_total_overdue"),
        F.max(F.coalesce(F.col("CREDIT_DAY_OVERDUE"), F.lit(0))).alias("bureau_max_days_overdue"),
        F.sum(F.coalesce(F.col("CNT_CREDIT_PROLONG"), F.lit(0))).alias("bureau_prolong_count"),
    )
    .withColumn(
        "bureau_debt_to_credit_ratio",
        F.when(F.col("bureau_total_credit_sum") > 0,
               F.round(F.col("bureau_total_debt") / F.col("bureau_total_credit_sum"), 3))
         .otherwise(0.0)
    )
)

bureau_agg.write.format("delta").mode("overwrite").save(f"{silver_base}/bureau_agg")
print(
    f"OK: bureau_agg | Tekil musteri: {bureau_agg.count():,} | "
    f"Sutun: {len(bureau_agg.columns)} | Sure: {time.time() - start:.1f} sn"
)


# ==========================================================
# 3. ÖDEME GEÇMİŞİ TOPLULAŞTIRMA (13,6M satır -> müşteri başına 1 satır)
# ==========================================================
start = time.time()
print("\n--- [3/3] Toplulastiriliyor: installments_payments -> silver/installments_agg ---")

inst_raw = spark.read.format("delta").load(f"{bronze_base}/installments_payments")

# Not: günler negatiftir; DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT ise ödeme gecikmiştir
inst_enriched = (
    inst_raw
    .withColumn("paid_amount", F.coalesce(F.col("AMT_PAYMENT"), F.lit(0.0)))
    .withColumn("req_amount", F.coalesce(F.col("AMT_INSTALMENT"), F.lit(0.0)))
    .withColumn(
        "is_late",
        F.when(F.col("DAYS_ENTRY_PAYMENT") > F.col("DAYS_INSTALMENT"), 1).otherwise(0)
    )
    .withColumn(
        "days_late_pos",
        F.when(F.col("DAYS_ENTRY_PAYMENT") > F.col("DAYS_INSTALMENT"),
               F.col("DAYS_ENTRY_PAYMENT") - F.col("DAYS_INSTALMENT"))
         .otherwise(0.0)
    )
    .withColumn(
        "is_underpaid",
        F.when((F.col("req_amount") - F.col("paid_amount")) > 0.01, 1).otherwise(0)
    )
)

inst_agg = (
    inst_enriched
    .groupBy("SK_ID_CURR")
    .agg(
        F.count("*").alias("inst_total_payments"),
        F.countDistinct("SK_ID_PREV").alias("inst_prev_credits_cnt"),
        F.sum("is_late").alias("inst_late_payments"),
        F.sum("is_underpaid").alias("inst_underpaid_count"),
        F.round(F.sum("req_amount"), 2).alias("inst_total_required"),
        F.round(F.sum("paid_amount"), 2).alias("inst_total_paid"),
        F.round(F.avg("days_late_pos"), 2).alias("inst_avg_days_late"),
        F.round(F.max("days_late_pos"), 1).alias("inst_max_days_late"),
    )
    .withColumn(
        "inst_late_ratio",
        F.when(F.col("inst_total_payments") > 0,
               F.round(F.col("inst_late_payments") / F.col("inst_total_payments"), 4))
         .otherwise(0.0)
    )
    .withColumn(
        "inst_paid_to_required_ratio",
        F.when(F.col("inst_total_required") > 0,
               F.round(F.col("inst_total_paid") / F.col("inst_total_required"), 4))
         .otherwise(1.0)
    )
)

inst_agg.write.format("delta").mode("overwrite").save(f"{silver_base}/installments_agg")
print(
    f"OK: installments_agg | Tekil musteri: {inst_agg.count():,} | "
    f"Sutun: {len(inst_agg.columns)} | Sure: {time.time() - start:.1f} sn"
)

# ==========================================================
# HIZLI VERİ KALİTESİ KONTROLÜ (DATA QUALITY CHECK)
# ==========================================================
print("\n=== Temizlenmis basvuru ornegi (Silver) ===")
spark.read.format("delta").load(f"{silver_base}/application_clean").select(
    "SK_ID_CURR", "TARGET", "age_years", "employed_years",
    "credit_to_income_ratio", "ext_source_mean"
).show(5)

print("=== Toplulastirilmis odeme gecmisi ornegi (Silver) ===")
spark.read.format("delta").load(f"{silver_base}/installments_agg").select(
    "SK_ID_CURR", "inst_total_payments", "inst_late_payments",
    "inst_late_ratio", "inst_max_days_late"
).show(5)

spark.stop()