import time
from pyspark.sql import functions as F
from spark_helper import get_spark

spark = get_spark("03_Gold_Warehouse")

silver_base = "lakehouse/silver"
gold_base = "lakehouse/gold"

start_all = time.time()

# ==========================================================
# 0. SILVER KATMANI YÜKLEME VE ÖZET RAPOR
# ==========================================================
app_df = spark.read.format("delta").load(f"{silver_base}/application_clean")
bureau_df = spark.read.format("delta").load(f"{silver_base}/bureau_agg")
inst_df = spark.read.format("delta").load(f"{silver_base}/installments_agg")

print("=== Silver Katmani Ozeti ===")
print(f"application_clean satir: {app_df.count():,} | sutun: {len(app_df.columns)}")
print(f"Bulunan calisma suresi anomalisi (employed_days_anomaly=1): {app_df.filter(F.col('employed_days_anomaly') == 1).count():,}")
print(f"bureau_agg tekil musteri: {bureau_df.count():,} | sutun: {len(bureau_df.columns)}")
print(f"installments_agg tekil musteri: {inst_df.count():,} | sutun: {len(inst_df.columns)}")

app_df.createOrReplaceTempView("s_app")
bureau_df.createOrReplaceTempView("s_bureau")
inst_df.createOrReplaceTempView("s_inst")

# ==========================================================
# 1. BOYUT TABLOSU dim_client (müşteri profili + age_group)
# ==========================================================
print("\n--- [1/5] Olusturuluyor: gold/dim_client ---")
dim_client = spark.sql("""
    SELECT
        SK_ID_CURR,
        CODE_GENDER,
        age_years,
        CASE
            WHEN age_years < 26 THEN '18-25'
            WHEN age_years < 36 THEN '26-35'
            WHEN age_years < 46 THEN '36-45'
            WHEN age_years < 56 THEN '46-55'
            ELSE '56+'
        END AS age_group,
        employed_years,
        employed_days_anomaly,
        FLAG_OWN_CAR,
        FLAG_OWN_REALTY,
        CNT_CHILDREN,
        CNT_FAM_MEMBERS,
        AMT_INCOME_TOTAL,
        income_per_family_member,
        NAME_INCOME_TYPE,
        NAME_EDUCATION_TYPE,
        NAME_FAMILY_STATUS,
        NAME_HOUSING_TYPE,
        REGION_RATING_CLIENT
    FROM s_app
""")
dim_client.write.format("delta").mode("overwrite").save(f"{gold_base}/dim_client")
print(f"OK: dim_client -> {dim_client.count():,} satir")

# ==========================================================
# 2. BOYUT TABLOSU dim_bureau_summary (diğer bankalardaki kredi geçmişi)
# ==========================================================
print("--- [2/5] Olusturuluyor: gold/dim_bureau_summary ---")
dim_bureau = spark.sql("""
    SELECT
        a.SK_ID_CURR,
        CASE WHEN b.SK_ID_CURR IS NOT NULL THEN 1 ELSE 0 END AS has_bureau_history,
        COALESCE(b.bureau_total_credits, 0) AS bureau_total_credits,
        COALESCE(b.bureau_active_credits, 0) AS bureau_active_credits,
        COALESCE(b.bureau_closed_credits, 0) AS bureau_closed_credits,
        COALESCE(b.bureau_bad_debt_credits, 0) AS bureau_bad_debt_credits,
        COALESCE(b.bureau_total_credit_sum, 0.0) AS bureau_total_credit_sum,
        COALESCE(b.bureau_total_debt, 0.0) AS bureau_total_debt,
        COALESCE(b.bureau_total_overdue, 0.0) AS bureau_total_overdue,
        COALESCE(b.bureau_max_days_overdue, 0) AS bureau_max_days_overdue,
        COALESCE(b.bureau_prolong_count, 0) AS bureau_prolong_count,
        COALESCE(b.bureau_debt_to_credit_ratio, 0.0) AS bureau_debt_to_credit_ratio
    FROM s_app a
    LEFT JOIN s_bureau b ON a.SK_ID_CURR = b.SK_ID_CURR
""")
dim_bureau.write.format("delta").mode("overwrite").save(f"{gold_base}/dim_bureau_summary")
print(f"OK: dim_bureau_summary -> {dim_bureau.count():,} satir")

# ==========================================================
# 3. BOYUT TABLOSU dim_payment_history (ödeme disiplini)
# ==========================================================
print("--- [3/5] Olusturuluyor: gold/dim_payment_history ---")
dim_payment = spark.sql("""
    SELECT
        a.SK_ID_CURR,
        CASE WHEN i.SK_ID_CURR IS NOT NULL THEN 1 ELSE 0 END AS has_payment_history,
        COALESCE(i.inst_total_payments, 0) AS inst_total_payments,
        COALESCE(i.inst_prev_credits_cnt, 0) AS inst_prev_credits_cnt,
        COALESCE(i.inst_late_payments, 0) AS inst_late_payments,
        COALESCE(i.inst_underpaid_count, 0) AS inst_underpaid_count,
        COALESCE(i.inst_total_required, 0.0) AS inst_total_required,
        COALESCE(i.inst_total_paid, 0.0) AS inst_total_paid,
        COALESCE(i.inst_avg_days_late, 0.0) AS inst_avg_days_late,
        COALESCE(i.inst_max_days_late, 0.0) AS inst_max_days_late,
        COALESCE(i.inst_late_ratio, 0.0) AS inst_late_ratio,
        COALESCE(i.inst_paid_to_required_ratio, 1.0) AS inst_paid_to_required_ratio
    FROM s_app a
    LEFT JOIN s_inst i ON a.SK_ID_CURR = i.SK_ID_CURR
""")
dim_payment.write.format("delta").mode("overwrite").save(f"{gold_base}/dim_payment_history")
print(f"OK: dim_payment_history -> {dim_payment.count():,} satir")

# ==========================================================
# 4. OLGU TABLOSU fact_credit_application (1 satır = 1 başvuru)
# ==========================================================
print("--- [4/5] Olusturuluyor: gold/fact_credit_application ---")
fact_app = spark.sql("""
    SELECT
        SK_ID_CURR,
        TARGET,
        NAME_CONTRACT_TYPE,
        AMT_CREDIT,
        AMT_ANNUITY,
        AMT_GOODS_PRICE,
        credit_to_income_ratio,
        annuity_to_income_ratio,
        credit_to_goods_ratio,
        credit_term_months,
        EXT_SOURCE_1,
        EXT_SOURCE_2,
        EXT_SOURCE_3,
        ext_source_mean
    FROM s_app
""")
fact_app.write.format("delta").mode("overwrite").save(f"{gold_base}/fact_credit_application")
print(f"OK: fact_credit_application -> {fact_app.count():,} satir")

# ==========================================================
# 5. DÜZ ÖZELLİK VİTRİNİ ml_features (Spark MLlib için OBT)
# ==========================================================
print("--- [5/5] Olusturuluyor: gold/ml_features ---")
dim_client.createOrReplaceTempView("g_client")
dim_bureau.createOrReplaceTempView("g_bureau")
dim_payment.createOrReplaceTempView("g_payment")
fact_app.createOrReplaceTempView("g_fact")

ml_features = spark.sql("""
    SELECT
        f.SK_ID_CURR,
        f.TARGET,
        f.NAME_CONTRACT_TYPE,
        f.AMT_CREDIT,
        f.AMT_ANNUITY,
        f.AMT_GOODS_PRICE,
        f.credit_to_income_ratio,
        f.annuity_to_income_ratio,
        f.credit_to_goods_ratio,
        f.credit_term_months,
        f.EXT_SOURCE_1,
        f.EXT_SOURCE_2,
        f.EXT_SOURCE_3,
        f.ext_source_mean,
        c.CODE_GENDER,
        c.age_years,
        c.age_group,
        c.employed_years,
        c.employed_days_anomaly,
        c.FLAG_OWN_CAR,
        c.FLAG_OWN_REALTY,
        c.CNT_CHILDREN,
        c.CNT_FAM_MEMBERS,
        c.AMT_INCOME_TOTAL,
        c.income_per_family_member,
        c.NAME_INCOME_TYPE,
        c.NAME_EDUCATION_TYPE,
        c.NAME_FAMILY_STATUS,
        c.NAME_HOUSING_TYPE,
        c.REGION_RATING_CLIENT,
        b.has_bureau_history,
        b.bureau_total_credits,
        b.bureau_active_credits,
        b.bureau_closed_credits,
        b.bureau_bad_debt_credits,
        b.bureau_total_credit_sum,
        b.bureau_total_debt,
        b.bureau_total_overdue,
        b.bureau_max_days_overdue,
        b.bureau_prolong_count,
        b.bureau_debt_to_credit_ratio,
        p.has_payment_history,
        p.inst_total_payments,
        p.inst_prev_credits_cnt,
        p.inst_late_payments,
        p.inst_underpaid_count,
        p.inst_total_required,
        p.inst_total_paid,
        p.inst_avg_days_late,
        p.inst_max_days_late,
        p.inst_late_ratio,
        p.inst_paid_to_required_ratio
    FROM g_fact f
    INNER JOIN g_client c ON f.SK_ID_CURR = c.SK_ID_CURR
    INNER JOIN g_bureau b ON f.SK_ID_CURR = b.SK_ID_CURR
    INNER JOIN g_payment p ON f.SK_ID_CURR = p.SK_ID_CURR
""")
ml_features.write.format("delta").mode("overwrite").save(f"{gold_base}/ml_features")
print(f"OK: ml_features -> {ml_features.count():,} satir | sutun: {len(ml_features.columns)}")

# ==========================================================
# SPARK SQL ANALİTİK DOĞRULAMA (gruplara göre temerrüt oranları)
# ==========================================================
print("\n=== Yas gruplarina gore temerrut orani (Spark SQL) ===")
spark.sql("""
    SELECT
        c.age_group,
        COUNT(*) AS applications,
        SUM(f.TARGET) AS defaults,
        ROUND(AVG(f.TARGET) * 100, 2) AS default_rate_pct
    FROM g_fact f
    INNER JOIN g_client c ON f.SK_ID_CURR = c.SK_ID_CURR
    GROUP BY c.age_group
    ORDER BY c.age_group
""").show()

print("=== Kredi gecmisi varligi (buro ve odemeler) ===")
spark.sql("""
    SELECT
        b.has_bureau_history,
        p.has_payment_history,
        COUNT(*) AS applications,
        ROUND(AVG(f.TARGET) * 100, 2) AS default_rate_pct
    FROM g_fact f
    INNER JOIN g_bureau b ON f.SK_ID_CURR = b.SK_ID_CURR
    INNER JOIN g_payment p ON f.SK_ID_CURR = p.SK_ID_CURR
    GROUP BY b.has_bureau_history, p.has_payment_history
    ORDER BY b.has_bureau_history DESC, p.has_payment_history DESC
""").show()

print(f"\nTAMAM! Tum Gold katmani {time.time() - start_all:.1f} sn icinde olusturuldu.")
spark.stop()