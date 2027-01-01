import os
import sys
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psycopg2
import streamlit as st

st.set_page_config(
    page_title="Kredi Risk Skorlama Paneli",
    page_icon="🏦",
    layout="wide",
)

# PostgreSQL baglanti ayarlari (Docker: postgres-kredi)
PG_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "kredi_risk_db",
    "user": "postgres",
    "password": os.getenv("PG_PASSWORD", "postgres"),
}

SEGMENT_ORDER = ["Düşük Risk", "Orta Risk", "Yüksek Risk"]
SEGMENT_COLORS = {
    "Düşük Risk": "#16a34a",
    "Orta Risk": "#f59e0b",
    "Yüksek Risk": "#dc2626",
}


def run_query(sql: str, params=None) -> pd.DataFrame:
    """PostgreSQL uzerinden parametreli SQL sorgusu calistirir."""
    conn = psycopg2.connect(**PG_CONFIG)
    try:
        conn.set_client_encoding("UTF8")
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
        return pd.DataFrame(rows, columns=cols)
    finally:
        conn.close()


@st.cache_data(ttl=300)
def load_filter_options():
    """Filtre ve form seceneklerini veritabanindan dinamik alir."""
    segments = run_query(
        "SELECT DISTINCT risk_segment FROM credit_risk_scores ORDER BY risk_segment;"
    )["risk_segment"].tolist()
    contracts = run_query(
        "SELECT DISTINCT name_contract_type FROM fact_credit_application ORDER BY 1;"
    )["name_contract_type"].tolist()
    genders = run_query(
        "SELECT DISTINCT code_gender FROM dim_client ORDER BY 1;"
    )["code_gender"].tolist()
    incomes = run_query(
        "SELECT DISTINCT name_income_type FROM dim_client ORDER BY 1;"
    )["name_income_type"].tolist()
    educations = run_query(
        "SELECT DISTINCT name_education_type FROM dim_client ORDER BY 1;"
    )["name_education_type"].tolist()
    families = run_query(
        "SELECT DISTINCT name_family_status FROM dim_client ORDER BY 1;"
    )["name_family_status"].tolist()
    housings = run_query(
        "SELECT DISTINCT name_housing_type FROM dim_client ORDER BY 1;"
    )["name_housing_type"].tolist()
    return {
        "segments": segments,
        "contracts": contracts,
        "genders": genders,
        "incomes": incomes,
        "educations": educations,
        "families": families,
        "housings": housings,
    }


@st.cache_data(ttl=300)
def load_portfolio_summary(split_filter: str, segments: tuple):
    where_clauses = ["s.risk_segment = ANY(%s)"]
    params = [list(segments)]
    if split_filter != "all":
        where_clauses.append("s.dataset_split = %s")
        params.append(split_filter)
    where_sql = " AND ".join(where_clauses)

    kpi_sql = f"""
        SELECT
            COUNT(*) AS toplam_basvuru,
            SUM(f.target) AS toplam_temerrut,
            ROUND(AVG(f.target)::numeric * 100, 2) AS temerrut_orani,
            ROUND(SUM(f.amt_credit)::numeric, 0) AS toplam_kredi,
            ROUND(AVG(s.credit_score)::numeric, 0) AS ort_skor
        FROM credit_risk_scores s
        JOIN fact_credit_application f ON s.sk_id_curr = f.sk_id_curr
        WHERE {where_sql};
    """
    seg_sql = f"""
        SELECT
            s.risk_segment,
            COUNT(*) AS basvuru,
            SUM(f.target) AS temerrut,
            ROUND(AVG(f.target)::numeric * 100, 2) AS temerrut_orani,
            ROUND(AVG(s.credit_score)::numeric, 0) AS ort_skor
        FROM credit_risk_scores s
        JOIN fact_credit_application f ON s.sk_id_curr = f.sk_id_curr
        WHERE {where_sql}
        GROUP BY s.risk_segment;
    """
    age_sql = f"""
        SELECT
            c.age_group,
            COUNT(*) AS basvuru,
            ROUND(AVG(f.target)::numeric * 100, 2) AS temerrut_orani
        FROM credit_risk_scores s
        JOIN fact_credit_application f ON s.sk_id_curr = f.sk_id_curr
        JOIN dim_client c ON s.sk_id_curr = c.sk_id_curr
        WHERE {where_sql}
        GROUP BY c.age_group
        ORDER BY c.age_group;
    """
    edu_sql = f"""
        SELECT
            c.name_education_type AS egitim,
            COUNT(*) AS basvuru,
            ROUND(AVG(f.target)::numeric * 100, 2) AS temerrut_orani
        FROM credit_risk_scores s
        JOIN fact_credit_application f ON s.sk_id_curr = f.sk_id_curr
        JOIN dim_client c ON s.sk_id_curr = c.sk_id_curr
        WHERE {where_sql}
        GROUP BY c.name_education_type
        ORDER BY temerrut_orani DESC;
    """
    hist_sql = f"""
        SELECT
            FLOOR(s.credit_score / 25) * 25 AS skor_araligi,
            s.risk_segment,
            COUNT(*) AS adet
        FROM credit_risk_scores s
        WHERE {where_sql}
        GROUP BY skor_araligi, s.risk_segment
        ORDER BY skor_araligi;
    """

    return (
        run_query(kpi_sql, tuple(params)),
        run_query(seg_sql, tuple(params)),
        run_query(age_sql, tuple(params)),
        run_query(edu_sql, tuple(params)),
        run_query(hist_sql, tuple(params)),
    )


@st.cache_data(ttl=300)
def load_model_metrics():
    return run_query("SELECT * FROM model_metrics ORDER BY roc_auc DESC;")


@st.cache_data(ttl=300)
def load_sample_clients():
    sql = """
        (SELECT s.sk_id_curr, s.risk_segment, s.credit_score, s.default_probability, f.target
         FROM credit_risk_scores s
         JOIN fact_credit_application f ON s.sk_id_curr = f.sk_id_curr
         WHERE s.dataset_split = 'test' AND s.risk_segment = 'Yüksek Risk'
         ORDER BY s.default_probability DESC LIMIT 5)
        UNION ALL
        (SELECT s.sk_id_curr, s.risk_segment, s.credit_score, s.default_probability, f.target
         FROM credit_risk_scores s
         JOIN fact_credit_application f ON s.sk_id_curr = f.sk_id_curr
         WHERE s.dataset_split = 'test' AND s.risk_segment = 'Düşük Risk'
         ORDER BY s.default_probability ASC LIMIT 5);
    """
    return run_query(sql)


def load_client_detail(sk_id: int) -> pd.DataFrame:
    sql = """
        SELECT
            s.sk_id_curr,
            s.dataset_split,
            s.model_name,
            s.default_probability,
            s.risk_score_100,
            s.credit_score,
            s.risk_segment,
            f.target,
            f.name_contract_type,
            f.amt_credit,
            f.amt_annuity,
            f.amt_goods_price,
            f.credit_to_income_ratio,
            f.annuity_to_income_ratio,
            f.credit_term_months,
            f.ext_source_mean,
            c.code_gender,
            c.age_years,
            c.age_group,
            c.employed_years,
            c.amt_income_total,
            c.name_income_type,
            c.name_education_type,
            c.name_family_status,
            c.name_housing_type,
            b.has_bureau_history,
            b.bureau_total_credits,
            b.bureau_active_credits,
            b.bureau_bad_debt_credits,
            b.bureau_total_debt,
            b.bureau_total_overdue,
            b.bureau_max_days_overdue,
            p.has_payment_history,
            p.inst_total_payments,
            p.inst_late_payments,
            p.inst_late_ratio,
            p.inst_max_days_late,
            p.inst_paid_to_required_ratio
        FROM credit_risk_scores s
        JOIN fact_credit_application f ON s.sk_id_curr = f.sk_id_curr
        JOIN dim_client c ON s.sk_id_curr = c.sk_id_curr
        JOIN dim_bureau_summary b ON s.sk_id_curr = b.sk_id_curr
        JOIN dim_payment_history p ON s.sk_id_curr = p.sk_id_curr
        WHERE s.sk_id_curr = %s;
    """
    return run_query(sql, (sk_id,))


@st.cache_resource
def get_spark_model():
    """Kayitli Spark MLlib PipelineModel ve ozellik semasini bir kez yukler."""
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ["HADOOP_HOME"] = "C:\\hadoop"
    os.environ["PATH"] = "C:\\hadoop\\bin;" + os.environ.get("PATH", "")

    from pyspark.sql import SparkSession
    from pyspark.ml import PipelineModel
    from delta import configure_spark_with_delta_pip

    builder = (
        SparkSession.builder
        .appName("Streamlit_Live_Scoring")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    jvm = spark.sparkContext._jvm
    jvm.java.lang.System.setProperty("hadoop.home.dir", "C:\\hadoop")
    try:
        jvm.java.lang.System.load("C:/hadoop/bin/hadoop.dll")
    except Exception:
        pass

    model = PipelineModel.load("lakehouse/models/best_scoring_model")
    schema = spark.read.format("delta").load("lakehouse/gold/ml_features").drop("TARGET").schema
    return spark, model, schema


def score_single_application(raw_inputs: dict) -> dict:
    """Tek bir musteri basvurusunu gercek Spark MLlib modeliyle skorlar."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType, FloatType, IntegerType, LongType, ShortType
    from pyspark.ml.functions import vector_to_array

    spark, model, feature_schema = get_spark_model()

    casted_row = {}
    for field in feature_schema.fields:
        val = raw_inputs.get(field.name)
        dt = field.dataType
        if val is None:
            casted_row[field.name] = None
        elif isinstance(dt, (DoubleType, FloatType)):
            casted_row[field.name] = float(val)
        elif isinstance(dt, (IntegerType, LongType, ShortType)):
            casted_row[field.name] = int(val)
        else:
            casted_row[field.name] = str(val)

    input_df = spark.createDataFrame([casted_row], schema=feature_schema)
    pred_df = (
        model.transform(input_df)
        .withColumn("default_probability", F.round(vector_to_array(F.col("probability")).getItem(1), 4))
    )
    prob = float(pred_df.select("default_probability").first()["default_probability"])
    risk_100 = round(prob * 100.0, 1)
    credit_score = int(round(300.0 + (1.0 - prob) * 550.0))

    if prob < 0.35:
        segment = "Düşük Risk"
        decision = "Onay Önerilir"
    elif prob < 0.65:
        segment = "Orta Risk"
        decision = "Ek İnceleme Gerekli"
    else:
        segment = "Yüksek Risk"
        decision = "Yüksek Risk — Red veya Teminat"

    return {
        "prob": prob,
        "risk_100": risk_100,
        "credit_score": credit_score,
        "segment": segment,
        "decision": decision,
    }


# ==========================================================
# UST BASLIK VE KENAR CUBUGU FILTRELERI
# ==========================================================
st.title("🏦 Kredi Risk Skorlama ve Analitik Paneli")
st.caption(
    "Home Credit Default Risk • Delta Lake Medallion (Bronze → Silver → Gold) • "
    "Spark MLlib (GBTClassifier) • PostgreSQL Yıldız Şema"
)

try:
    opts = load_filter_options()
except Exception as exc:
    st.error(
        "PostgreSQL veritabanına bağlanılamadı. `postgres-kredi` Docker konteynerinin "
        f"çalıştığından emin olun. Detay: {exc}"
    )
    st.stop()

st.sidebar.header("🔎 Portföy Filtreleri")
split_label = st.sidebar.radio(
    "Veri Kümesi",
    options=["Test Kümesi", "Tümü", "Eğitim Kümesi"],
    index=0,
)
split_map = {"Test Kümesi": "test", "Tümü": "all", "Eğitim Kümesi": "train"}
split_filter = split_map[split_label]

available_segments = opts["segments"]
selected_segments = st.sidebar.multiselect(
    "Risk Segmenti",
    options=available_segments,
    default=available_segments,
)

if not selected_segments:
    st.warning("En az bir risk segmenti seçin.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.info(
    "**Mimari Özet**\n"
    "- Ham veri: 15,6M+ satır (3 CSV)\n"
    "- Özellik tablosu: 307.511 × 52\n"
    "- Seçilen model: GBTClassifier\n"
    "- Test ROC AUC: **0,7570**"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Genel Bakış",
        "🤖 Model Performansı",
        "🧮 Canlı Skorlama",
        "🔍 Müşteri Sorgulama",
    ]
)

# ==========================================================
# SEKME 1: GENEL BAKIS (PORTFOY ANALIZI)
# ==========================================================
with tab1:
    kpi_df, seg_df, age_df, edu_df, hist_df = load_portfolio_summary(
        split_filter, tuple(selected_segments)
    )
    kpi = kpi_df.iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Toplam Başvuru", f"{int(kpi['toplam_basvuru']):,}")
    c2.metric(
        "Gerçek Temerrüt Oranı",
        f"%{float(kpi['temerrut_orani']):.2f}" if kpi["temerrut_orani"] is not None else "-",
        help=f"Toplam temerrüt sayısı: {int(kpi['toplam_temerrut']):,}",
    )
    c3.metric(
        "Toplam Kredi Hacmi",
        f"{float(kpi['toplam_kredi']) / 1e9:.2f} Milyar" if kpi["toplam_kredi"] is not None else "-",
    )
    c4.metric(
        "Ortalama Kredi Skoru",
        f"{int(kpi['ort_skor'])}" if kpi["ort_skor"] is not None else "-",
    )

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Risk Segmentine Göre Gerçek Temerrüt Oranı (%)")
        seg_df["temerrut_orani"] = seg_df["temerrut_orani"].astype(float)
        seg_df["ort_skor"] = seg_df["ort_skor"].astype(float)
        fig_seg = px.bar(
            seg_df,
            x="risk_segment",
            y="temerrut_orani",
            color="risk_segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"risk_segment": SEGMENT_ORDER},
            text=seg_df["temerrut_orani"].apply(lambda v: f"%{v:.2f}"),
            labels={"risk_segment": "Risk Segmenti", "temerrut_orani": "Temerrüt Oranı (%)"},
        )
        fig_seg.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig_seg, use_container_width=True)

    with col_right:
        st.subheader("Kredi Skoru Dağılımı (300–850)")
        fig_hist = px.bar(
            hist_df,
            x="skor_araligi",
            y="adet",
            color="risk_segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"risk_segment": SEGMENT_ORDER},
            labels={
                "skor_araligi": "Kredi Skoru Aralığı",
                "adet": "Başvuru Sayısı",
                "risk_segment": "Risk Segmenti",
            },
        )
        fig_hist.update_layout(height=360, barmode="stack")
        st.plotly_chart(fig_hist, use_container_width=True)

    col_age, col_edu = st.columns(2)

    with col_age:
        st.subheader("Yaş Grubuna Göre Temerrüt Oranı (%)")
        age_df["temerrut_orani"] = age_df["temerrut_orani"].astype(float)
        fig_age = px.bar(
            age_df,
            x="age_group",
            y="temerrut_orani",
            text=age_df["temerrut_orani"].apply(lambda v: f"%{v:.2f}"),
            color="temerrut_orani",
            color_continuous_scale="OrRd",
            labels={"age_group": "Yaş Grubu", "temerrut_orani": "Temerrüt Oranı (%)"},
        )
        fig_age.update_layout(coloraxis_showscale=False, height=340)
        st.plotly_chart(fig_age, use_container_width=True)

    with col_edu:
        st.subheader("Eğitim Düzeyine Göre Temerrüt Oranı (%)")
        edu_df["temerrut_orani"] = edu_df["temerrut_orani"].astype(float)
        fig_edu = px.bar(
            edu_df,
            x="temerrut_orani",
            y="egitim",
            orientation="h",
            text=edu_df["temerrut_orani"].apply(lambda v: f"%{v:.2f}"),
            color="temerrut_orani",
            color_continuous_scale="Blues",
            labels={"egitim": "", "temerrut_orani": "Temerrüt Oranı (%)"},
        )
        fig_edu.update_layout(
            coloraxis_showscale=False,
            height=340,
            yaxis={"categoryorder": "total ascending"},
        )
        st.plotly_chart(fig_edu, use_container_width=True)

    st.subheader("Risk Segmenti Özet Tablosu")
    seg_display = seg_df.rename(
        columns={
            "risk_segment": "Risk Segmenti",
            "basvuru": "Başvuru Sayısı",
            "temerrut": "Gerçek Temerrüt",
            "temerrut_orani": "Temerrüt Oranı (%)",
            "ort_skor": "Ortalama Kredi Skoru",
        }
    )
    st.dataframe(seg_display, use_container_width=True, hide_index=True)

# ==========================================================
# SEKME 2: MODEL PERFORMANSI (SPARK MLLIB)
# ==========================================================
with tab2:
    st.subheader("Spark MLlib Model Karşılaştırması (Test Kümesi: 61.278 Başvuru)")
    metrics_df = load_model_metrics()

    st.dataframe(
        metrics_df.rename(
            columns={
                "model_name": "Model",
                "roc_auc": "ROC AUC",
                "pr_auc": "PR AUC",
                "f1_score": "F1",
                "precision_pos": "Precision (1)",
                "recall_pos": "Recall (1)",
                "tn": "TN",
                "fp": "FP",
                "fn": "FN",
                "tp": "TP",
                "train_time_sec": "Eğitim Süresi (sn)",
                "is_best": "En İyi",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    m_left, m_right = st.columns(2)
    with m_left:
        st.subheader("ROC AUC, PR AUC ve F1 Karşılaştırması")
        melted = metrics_df.melt(
            id_vars="model_name",
            value_vars=["roc_auc", "pr_auc", "f1_score"],
            var_name="Metrik",
            value_name="Değer",
        )
        melted["Metrik"] = melted["Metrik"].map(
            {"roc_auc": "ROC AUC", "pr_auc": "PR AUC", "f1_score": "F1 Score"}
        )
        fig_m = px.bar(
            melted,
            x="model_name",
            y="Değer",
            color="Metrik",
            barmode="group",
            text=melted["Değer"].apply(lambda v: f"{v:.4f}"),
            labels={"model_name": "Model", "Değer": "Skor"},
        )
        fig_m.update_layout(height=360, yaxis_range=[0, 1])
        st.plotly_chart(fig_m, use_container_width=True)

    with m_right:
        best = metrics_df[metrics_df["is_best"] == 1].iloc[0]
        st.subheader(f"Karmaşıklık Matrisi — {best['model_name']}")
        z = [
            [int(best["tn"]), int(best["fp"])],
            [int(best["fn"]), int(best["tp"])],
        ]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=z,
                x=["Tahmin: Öder (0)", "Tahmin: Temerrüt (1)"],
                y=["Gerçek: Öder (0)", "Gerçek: Temerrüt (1)"],
                text=[[f"TN: {z[0][0]:,}", f"FP: {z[0][1]:,}"], [f"FN: {z[1][0]:,}", f"TP: {z[1][1]:,}"]],
                texttemplate="%{text}",
                textfont={"size": 16},
                colorscale="Blues",
            )
        )
        fig_cm.update_layout(height=360, yaxis={"autorange": "reversed"})
        st.plotly_chart(fig_cm, use_container_width=True)

    st.info(
        "**Neden Accuracy Kullanılmadı?** Veri setinde temerrüt oranı yalnızca **%8,07**'dir. "
        "Hiçbir analiz yapmadan tüm müşterilere *\"ödeyecek\"* diyen bir model bile **%91,93** "
        "Accuracy alır ancak bankayı koruyamaz. Bu nedenle modeller **ROC AUC**, **PR AUC** ve "
        "`class_weight = 11,39` ile dengelenmiş **Recall** üzerinden değerlendirilmiştir."
    )

# ==========================================================
# SEKME 3: CANLI KREDI SKORLAMA (SPARK MLLIB PIPELINE)
# ==========================================================
with tab3:
    st.subheader("Yeni Müşteri İçin Canlı Risk Hesaplama")
    st.write(
        "Aşağıdaki formu doldurduğunuzda bilgiler doğrudan kayıtlı **Spark MLlib PipelineModel** "
        "(`lakehouse/models/best_scoring_model`) üzerinden geçirilerek anlık skor üretilir."
    )

    with st.form("scoring_form"):
        f1, f2, f3 = st.columns(3)

        with f1:
            st.markdown("**Müşteri Profili**")
            name_contract_type = st.selectbox("Kredi Türü", opts["contracts"])
            code_gender = st.selectbox("Cinsiyet", opts["genders"])
            age_years = st.number_input("Yaş", min_value=18, max_value=80, value=34)
            employed_years = st.number_input("Çalışma Süresi (yıl)", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
            is_retired = st.checkbox("Emekli / Çalışmıyor (anomalik bayrak)")
            cnt_children = st.number_input("Çocuk Sayısı", min_value=0, max_value=10, value=0)
            cnt_fam_members = st.number_input("Aile Birey Sayısı", min_value=1, max_value=12, value=2)
            flag_own_car = st.selectbox("Araç Sahipliği", ["N", "Y"])
            flag_own_realty = st.selectbox("Gayrimenkul Sahipliği", ["Y", "N"])

        with f2:
            st.markdown("**Finansal Bilgiler ve Dış Skorlar**")
            amt_income_total = st.number_input("Yıllık Gelir", min_value=10000.0, max_value=5000000.0, value=180000.0, step=10000.0)
            amt_credit = st.number_input("Talep Edilen Kredi", min_value=10000.0, max_value=4000000.0, value=450000.0, step=25000.0)
            amt_annuity = st.number_input("Taksit Tutarı (Anüite)", min_value=1000.0, max_value=250000.0, value=25000.0, step=1000.0)
            amt_goods_price = st.number_input("Ürün / Konut Bedeli", min_value=10000.0, max_value=4000000.0, value=400000.0, step=25000.0)
            name_income_type = st.selectbox("Gelir Türü", opts["incomes"])
            name_education_type = st.selectbox("Eğitim Düzeyi", opts["educations"])
            name_family_status = st.selectbox("Medeni Durum", opts["families"])
            name_housing_type = st.selectbox("Konut Durumu", opts["housings"])
            region_rating = st.selectbox("Bölge Risk Derecesi (1=En iyi, 3=En riskli)", [1, 2, 3], index=1)

        with f3:
            st.markdown("**Dış Skorlar ve Kredi Geçmişi**")
            ext_1 = st.slider("EXT_SOURCE_1", 0.0, 1.0, 0.50, 0.01)
            ext_2 = st.slider("EXT_SOURCE_2", 0.0, 1.0, 0.52, 0.01)
            ext_3 = st.slider("EXT_SOURCE_3", 0.0, 1.0, 0.50, 0.01)
            has_bureau = st.checkbox("Kredi Bürosu Geçmişi Var", value=True)
            bureau_total_credits = st.number_input("Toplam Büro Kredisi", min_value=0, max_value=50, value=3)
            bureau_active_credits = st.number_input("Aktif Büro Kredisi", min_value=0, max_value=30, value=1)
            bureau_total_debt = st.number_input("Mevcut Toplam Borç", min_value=0.0, max_value=5000000.0, value=80000.0, step=10000.0)
            bureau_max_overdue = st.number_input("Büro Maks. Gecikme (gün)", min_value=0, max_value=1000, value=0)
            has_payment = st.checkbox("Önceki Ödeme Geçmişi Var", value=True)
            inst_total_payments = st.number_input("Toplam Ödeme Adedi", min_value=0, max_value=300, value=24)
            inst_late_payments = st.number_input("Gecikmeli Ödeme Adedi", min_value=0, max_value=300, value=1)
            inst_max_days_late = st.number_input("Maks. Ödeme Gecikmesi (gün)", min_value=0.0, max_value=500.0, value=3.0, step=1.0)

        submitted = st.form_submit_button("⚡ Risk Skorunu Hesapla", use_container_width=True)

    if submitted:
        if age_years < 26:
            age_group = "18-25"
        elif age_years < 36:
            age_group = "26-35"
        elif age_years < 46:
            age_group = "36-45"
        elif age_years < 56:
            age_group = "46-55"
        else:
            age_group = "56+"

        b_total = bureau_total_credits if has_bureau else 0
        b_active = min(bureau_active_credits, b_total) if has_bureau else 0
        b_closed = max(b_total - b_active, 0)
        b_debt = bureau_total_debt if has_bureau else 0.0
        b_credit_sum = max(b_debt * 1.5, amt_credit) if has_bureau and b_total > 0 else 0.0

        p_total = inst_total_payments if has_payment else 0
        p_late = min(inst_late_payments, p_total) if has_payment else 0
        p_req = p_total * amt_annuity if has_payment else 0.0
        p_paid = p_req if p_late == 0 else p_req * 0.97

        payload = {
            "SK_ID_CURR": 9999999,
            "NAME_CONTRACT_TYPE": name_contract_type,
            "AMT_CREDIT": amt_credit,
            "AMT_ANNUITY": amt_annuity,
            "AMT_GOODS_PRICE": amt_goods_price,
            "credit_to_income_ratio": round(amt_credit / amt_income_total, 2) if amt_income_total > 0 else 0.0,
            "annuity_to_income_ratio": round(amt_annuity / amt_income_total, 3) if amt_income_total > 0 else 0.0,
            "credit_to_goods_ratio": round(amt_credit / amt_goods_price, 2) if amt_goods_price > 0 else 1.0,
            "credit_term_months": round(amt_credit / amt_annuity, 1) if amt_annuity > 0 else 0.0,
            "EXT_SOURCE_1": ext_1,
            "EXT_SOURCE_2": ext_2,
            "EXT_SOURCE_3": ext_3,
            "ext_source_mean": round((ext_1 + ext_2 + ext_3) / 3.0, 4),
            "CODE_GENDER": code_gender,
            "age_years": float(age_years),
            "age_group": age_group,
            "employed_years": 0.0 if is_retired else float(employed_years),
            "employed_days_anomaly": 1 if is_retired else 0,
            "FLAG_OWN_CAR": flag_own_car,
            "FLAG_OWN_REALTY": flag_own_realty,
            "CNT_CHILDREN": cnt_children,
            "CNT_FAM_MEMBERS": float(max(cnt_fam_members, cnt_children + 1)),
            "AMT_INCOME_TOTAL": amt_income_total,
            "income_per_family_member": round(amt_income_total / max(cnt_fam_members, 1), 2),
            "NAME_INCOME_TYPE": name_income_type,
            "NAME_EDUCATION_TYPE": name_education_type,
            "NAME_FAMILY_STATUS": name_family_status,
            "NAME_HOUSING_TYPE": name_housing_type,
            "REGION_RATING_CLIENT": region_rating,
            "has_bureau_history": 1 if has_bureau else 0,
            "bureau_total_credits": b_total,
            "bureau_active_credits": b_active,
            "bureau_closed_credits": b_closed,
            "bureau_bad_debt_credits": 0,
            "bureau_total_credit_sum": round(b_credit_sum, 2),
            "bureau_total_debt": round(b_debt, 2),
            "bureau_total_overdue": round(b_debt * 0.05, 2) if bureau_max_overdue > 0 else 0.0,
            "bureau_max_days_overdue": bureau_max_overdue if has_bureau else 0,
            "bureau_prolong_count": 0,
            "bureau_debt_to_credit_ratio": round(b_debt / b_credit_sum, 3) if b_credit_sum > 0 else 0.0,
            "has_payment_history": 1 if has_payment else 0,
            "inst_total_payments": p_total,
            "inst_prev_credits_cnt": 1 if p_total > 0 else 0,
            "inst_late_payments": p_late,
            "inst_underpaid_count": 0,
            "inst_total_required": round(p_req, 2),
            "inst_total_paid": round(p_paid, 2),
            "inst_avg_days_late": round(inst_max_days_late / 3.0, 2) if p_late > 0 else 0.0,
            "inst_max_days_late": float(inst_max_days_late) if p_late > 0 else 0.0,
            "inst_late_ratio": round(p_late / p_total, 4) if p_total > 0 else 0.0,
            "inst_paid_to_required_ratio": round(p_paid / p_req, 4) if p_req > 0 else 1.0,
        }

        with st.spinner("Spark MLlib modeli çalıştırılıyor (ilk çağrıda ~15 sn sürebilir)..."):
            res = score_single_application(payload)

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Kredi Skoru (300–850)", f"{res['credit_score']}")
        r2.metric("Risk Skoru (0–100)", f"{res['risk_100']:.1f}")
        r3.metric("Temerrüt Olasılığı", f"%{res['prob'] * 100:.2f}")
        r4.metric("Risk Segmenti", res["segment"])

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=res["credit_score"],
                title={"text": f"Banka Kararı: {res['decision']}"},
                gauge={
                    "axis": {"range": [300, 850]},
                    "bar": {"color": SEGMENT_COLORS.get(res["segment"], "#2563eb")},
                    "steps": [
                        {"range": [300, 492], "color": "#fee2e2"},
                        {"range": [492, 657], "color": "#fef3c7"},
                        {"range": [657, 850], "color": "#dcfce7"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)

# ==========================================================
# SEKME 4: MUSTERI SORGULAMA (YILDIZ SEMA JOIN)
# ==========================================================
with tab4:
    st.subheader("PostgreSQL Üzerinden Müşteri Profili Sorgulama")
    st.caption("Sunum sırasında hızlı deneme için örnek test kayıtları:")
    st.dataframe(load_sample_clients(), use_container_width=True, hide_index=True)

    search_id = st.number_input("Sorgulanacak SK_ID_CURR", min_value=100000, max_value=999999, value=100002, step=1)
    if st.button("Müşteriyi Getir"):
        detail_df = load_client_detail(int(search_id))
        if detail_df.empty:
            st.warning(f"`{search_id}` numaralı müşteri bulunamadı.")
        else:
            row = detail_df.iloc[0]
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Kredi Skoru", f"{int(row['credit_score'])}")
            d2.metric("Risk Segmenti", row["risk_segment"])
            d3.metric("Temerrüt Olasılığı", f"%{float(row['default_probability']) * 100:.2f}")
            d4.metric("Gerçek Durum (TARGET)", "Temerrüt (1)" if int(row["target"]) == 1 else "Ödendi (0)")

            st.markdown("---")
            p1, p2, p3 = st.columns(3)
            with p1:
                st.markdown("**👤 Demografi ve Gelir**")
                st.write(f"- Yaş: **{row['age_years']}** (`{row['age_group']}`)")
                st.write(f"- Çalışma Süresi: **{row['employed_years']} yıl**")
                st.write(f"- Yıllık Gelir: **{float(row['amt_income_total']):,.0f}**")
                st.write(f"- Eğitim: **{row['name_education_type']}**")
                st.write(f"- Gelir Türü: **{row['name_income_type']}**")
            with p2:
                st.markdown("**💳 Mevcut Başvuru ve Büro**")
                st.write(f"- Kredi Tutarı: **{float(row['amt_credit']):,.0f}**")
                st.write(f"- Kredi / Gelir Oranı: **{row['credit_to_income_ratio']}**")
                st.write(f"- Ort. Dış Skor: **{row['ext_source_mean']}**")
                st.write(f"- Büro Kredisi: **{int(row['bureau_total_credits'])}** (Aktif: {int(row['bureau_active_credits'])})")
                st.write(f"- Büro Maks. Gecikme: **{int(row['bureau_max_days_overdue'])} gün**")
            with p3:
                st.markdown("**🕒 Ödeme Disiplini**")
                st.write(f"- Ödeme Geçmişi Var mı: **{'Evet' if int(row['has_payment_history']) == 1 else 'Hayır'}**")
                st.write(f"- Toplam Ödeme: **{int(row['inst_total_payments'])}**")
                st.write(f"- Gecikmeli Ödeme: **{int(row['inst_late_payments'])}**")
                st.write(f"- Gecikme Oranı: **%{float(row['inst_late_ratio']) * 100:.2f}**")
                st.write(f"- Maks. Gecikme: **{float(row['inst_max_days_late']):.0f} gün**")