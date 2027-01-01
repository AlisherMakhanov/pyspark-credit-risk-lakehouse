import time
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.functions import vector_to_array
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    Imputer,
    VectorAssembler,
    StandardScaler,
)
from pyspark.ml.classification import (
    LogisticRegression,
    RandomForestClassifier,
    GBTClassifier,
)
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from spark_helper import get_spark

spark = get_spark("04_MLlib_Credit_Scoring")

gold_base = "lakehouse/gold"
model_path = "lakehouse/models/best_scoring_model"
start_all = time.time()

# ==========================================================
# 1. GOLD OZELLIK TABLOSUNUN OKUNMASI VE VERI BOLME (%80 / %20)
# ==========================================================
print("=== [1/5] gold/ml_features okunuyor ve veri bolunuyor ===")
df = spark.read.format("delta").load(f"{gold_base}/ml_features")

# Sabit seed ile egitim/test ayrimi; veri sizintisini izlemek icin split etiketi eklenir
train_raw, test_raw = df.randomSplit([0.8, 0.2], seed=42)
train_df = train_raw.withColumn("dataset_split", F.lit("train"))
test_df = test_raw.withColumn("dataset_split", F.lit("test"))

# Sinif dengesizligi (%8.07 temerrut) icin pozitif sinif agirligi hesaplama
train_count = train_df.count()
pos_train = train_df.filter(F.col("TARGET") == 1).count()
neg_train = train_count - pos_train
pos_weight = float(neg_train / pos_train) if pos_train > 0 else 1.0

test_count = test_df.count()
pos_test = test_df.filter(F.col("TARGET") == 1).count()
neg_test = test_count - pos_test

print(f"Egitim kumesi: {train_count:,} satir (temerrut={pos_train:,}, pos_weight={pos_weight:.2f})")
print(f"Test kumesi  : {test_count:,} satir (temerrut={pos_test:,})")

baseline_acc = (neg_test / test_count) * 100.0
print(f"'Kimse temerrude dusmeyecek' baseline dogrulugu (Accuracy): %{baseline_acc:.2f}")

train_w = train_df.withColumn(
    "class_weight",
    F.when(F.col("TARGET") == 1, F.lit(pos_weight)).otherwise(F.lit(1.0)),
).cache()
test_w = test_df.withColumn("class_weight", F.lit(1.0)).cache()

# ==========================================================
# 2. OZELLIK ON ISLEME PIPELINE ASAMALARI
# ==========================================================
cat_cols = [
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "age_group",
]

num_cols = [
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "credit_to_income_ratio",
    "annuity_to_income_ratio",
    "credit_to_goods_ratio",
    "credit_term_months",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "ext_source_mean",
    "age_years",
    "employed_years",
    "employed_days_anomaly",
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
    "AMT_INCOME_TOTAL",
    "income_per_family_member",
    "REGION_RATING_CLIENT",
    "has_bureau_history",
    "bureau_total_credits",
    "bureau_active_credits",
    "bureau_closed_credits",
    "bureau_bad_debt_credits",
    "bureau_total_credit_sum",
    "bureau_total_debt",
    "bureau_total_overdue",
    "bureau_max_days_overdue",
    "bureau_prolong_count",
    "bureau_debt_to_credit_ratio",
    "has_payment_history",
    "inst_total_payments",
    "inst_prev_credits_cnt",
    "inst_late_payments",
    "inst_underpaid_count",
    "inst_total_required",
    "inst_total_paid",
    "inst_avg_days_late",
    "inst_max_days_late",
    "inst_late_ratio",
    "inst_paid_to_required_ratio",
]

idx_cols = [f"{c}_idx" for c in cat_cols]
ohe_cols = [f"{c}_ohe" for c in cat_cols]
imp_cols = [f"{c}_imp" for c in num_cols]

prep_stages = [
    StringIndexer(inputCols=cat_cols, outputCols=idx_cols, handleInvalid="keep"),
    OneHotEncoder(inputCols=idx_cols, outputCols=ohe_cols, handleInvalid="keep"),
    Imputer(inputCols=num_cols, outputCols=imp_cols, strategy="median"),
    VectorAssembler(inputCols=ohe_cols + imp_cols, outputCol="raw_features"),
    StandardScaler(inputCol="raw_features", outputCol="features", withMean=False, withStd=True),
]

# ==========================================================
# 3. UC MODELIN EGITILMESI VE KARSILASTIRILMASI
# ==========================================================
print("\n=== [2/5] Modeller egitiliyor (LR, RandomForest, GBT) ===")

models = [
    (
        "LogisticRegression",
        LogisticRegression(
            labelCol="TARGET",
            featuresCol="features",
            weightCol="class_weight",
            maxIter=50,
            regParam=0.05,
        ),
    ),
    (
        "RandomForestClassifier",
        RandomForestClassifier(
            labelCol="TARGET",
            featuresCol="features",
            weightCol="class_weight",
            numTrees=50,
            maxDepth=7,
            seed=42,
        ),
    ),
    (
        "GBTClassifier",
        GBTClassifier(
            labelCol="TARGET",
            featuresCol="features",
            weightCol="class_weight",
            maxIter=30,
            maxDepth=5,
            seed=42,
        ),
    ),
]

eval_roc = BinaryClassificationEvaluator(labelCol="TARGET", metricName="areaUnderROC")
eval_pr = BinaryClassificationEvaluator(labelCol="TARGET", metricName="areaUnderPR")
eval_f1 = MulticlassClassificationEvaluator(
    labelCol="TARGET", predictionCol="prediction", metricName="f1"
)

metrics_records = []
fitted_models = {}

for name, estimator in models:
    t0 = time.time()
    print(f"\n--- Egitiliyor: {name} ---")
    pipeline_model = Pipeline(stages=prep_stages + [estimator]).fit(train_w)
    preds = pipeline_model.transform(test_w).cache()

    roc_auc = float(eval_roc.evaluate(preds))
    pr_auc = float(eval_pr.evaluate(preds))
    f1 = float(eval_f1.evaluate(preds))

    cm_rows = preds.groupBy("TARGET", "prediction").count().collect()
    cm = {(int(r["TARGET"]), int(r["prediction"])): int(r["count"]) for r in cm_rows}
    tn = cm.get((0, 0), 0)
    fp = cm.get((0, 1), 0)
    fn = cm.get((1, 0), 0)
    tp = cm.get((1, 1), 0)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    elapsed = float(time.time() - t0)

    print(
        f"[{name}] ROC_AUC={roc_auc:.4f} | PR_AUC={pr_auc:.4f} | F1={f1:.4f} | "
        f"Precision={precision:.4f} | Recall={recall:.4f} | Sure={elapsed:.1f} sn"
    )
    print(f"Karmasiklik Matrisi -> TN={tn:,} | FP={fp:,} | FN={fn:,} | TP={tp:,}")

    metrics_records.append(
        (
            name,
            round(roc_auc, 4),
            round(pr_auc, 4),
            round(f1, 4),
            round(precision, 4),
            round(recall, 4),
            tn,
            fp,
            fn,
            tp,
            round(elapsed, 1),
        )
    )
    fitted_models[name] = pipeline_model
    preds.unpersist()

# En iyi model ROC_AUC degerine gore secilir
best_row = max(metrics_records, key=lambda x: x[1])
best_name = best_row[0]
best_model = fitted_models[best_name]
print(f"\n>>> SECILEN EN IYI MODEL: {best_name} (ROC_AUC={best_row[1]:.4f}, PR_AUC={best_row[2]:.4f})")

# Model metrikleri tablosunun Gold katmanina kaydedilmesi
print("\n=== [3/5] Model metrikleri ve en iyi model kaydediliyor ===")
metrics_df = spark.createDataFrame(
    metrics_records,
    [
        "model_name",
        "roc_auc",
        "pr_auc",
        "f1_score",
        "precision_pos",
        "recall_pos",
        "tn",
        "fp",
        "fn",
        "tp",
        "train_time_sec",
    ],
).withColumn("is_best", F.when(F.col("model_name") == best_name, 1).otherwise(0))

metrics_df.write.format("delta").mode("overwrite").save(f"{gold_base}/model_metrics")
metrics_df.orderBy(F.col("roc_auc").desc()).show(truncate=False)

best_model.write().overwrite().save(model_path)
print(f"OK: En iyi PipelineModel kaydedildi -> {model_path}")

# ==========================================================
# 4. TUM BASVURULARIN SKORLANMASI (gold/credit_risk_scores)
# ==========================================================
print("\n=== [4/5] Tum basvurular skorlaniyor -> gold/credit_risk_scores ===")
full_df = train_df.unionByName(test_df)
scored_full = best_model.transform(full_df)

# Native Spark fonksiyonu (Python UDF kullanmadan daha hizli ve guvenli)
scores_df = (
    scored_full
    .withColumn("default_probability", F.round(vector_to_array(F.col("probability")).getItem(1), 4))
    .withColumn("risk_score_100", F.round(F.col("default_probability") * 100.0, 1))
    .withColumn("credit_score", F.round(300.0 + (1.0 - F.col("default_probability")) * 550.0, 0).cast("int"))
    .withColumn(
        "risk_segment",
        F.when(F.col("default_probability") < 0.35, "Düşük Risk")
         .when(F.col("default_probability") < 0.65, "Orta Risk")
         .otherwise("Yüksek Risk"),
    )
    .withColumn("model_name", F.lit(best_name))
    .select(
        "SK_ID_CURR",
        "TARGET",
        "dataset_split",
        "default_probability",
        "risk_score_100",
        "credit_score",
        "risk_segment",
        "model_name",
    )
)

scores_df.write.format("delta").mode("overwrite").save(f"{gold_base}/credit_risk_scores")
total_scored = scores_df.count()
print(f"OK: credit_risk_scores -> {total_scored:,} satir kaydedildi.")

# ==========================================================
# 5. RISK SEGMENTI DOGRULAMA (GERCEK TEMERRUT ORANI - TEST)
# ==========================================================
print("\n=== [5/5] Test kumesinde risk segmenti bazli gercek temerrut oranlari ===")
(
    scores_df.filter(F.col("dataset_split") == "test")
    .groupBy("risk_segment")
    .agg(
        F.count("*").alias("applications"),
        F.sum("TARGET").alias("defaults"),
        F.round(F.avg("TARGET") * 100.0, 2).alias("actual_default_rate_pct"),
        F.round(F.avg("credit_score"), 0).alias("avg_credit_score"),
    )
    .orderBy("actual_default_rate_pct")
    .show(truncate=False)
)

train_w.unpersist()
test_w.unpersist()

print(f"\nTAMAM! MLlib skorlama pipeline suresi: {time.time() - start_all:.1f} sn.")
spark.stop()