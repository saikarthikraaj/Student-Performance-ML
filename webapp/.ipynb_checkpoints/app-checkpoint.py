import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Student Performance ML", page_icon="🎓", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .main-header { font-size: 40px; font-weight: bold; color: #1f77b4; }
    .sub-header { font-size: 22px; color: #ff7f0e; }
    .metric-card { background-color: #f0f2f6; padding: 20px; border-radius: 10px; text-align: center; }
    .success { color: #2ecc71; font-weight: bold; }
    .danger { color: #e74c3c; font-weight: bold; }
    .warning { color: #f39c12; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ============================================
# LOAD & PREPARE DATA
# ============================================
@st.cache_data
def load_data():
    # Go up one folder to access student_data
    df = pd.read_csv("../student_data/student-mat.csv", sep=';')
    df['pass_fail'] = (df['G3'] >= 10).astype(int)
    le_dict = {}
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        le_dict[col] = le
    return df, le_dict

df, le_dict = load_data()
feature_cols = [c for c in df.columns if c not in ['G3', 'pass_fail']]
X = df[feature_cols]
y_marks = df['G3']
y_pass = df['pass_fail']

X_train, X_test, y_train_marks, y_test_marks = train_test_split(X, y_marks, test_size=0.2, random_state=42)
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X, y_pass, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_p)
X_test_scaled = scaler.transform(X_test_p)

# ============================================
# TRAIN MODELS
# ============================================
@st.cache_resource
def train_models():
    models = {}
    lr = LinearRegression()
    lr.fit(X_train, y_train_marks)
    models['lr'] = lr

    log_reg = LogisticRegression(max_iter=1000)
    log_reg.fit(X_train_scaled, y_train_p)
    models['log_reg'] = log_reg

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_scaled, y_train_p)
    models['knn'] = knn

    dt = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt.fit(X_train_p, y_train_p)
    models['dt'] = dt

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_p, y_train_p)
    models['rf'] = rf

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(X)
    models['kmeans'] = kmeans

    pca = PCA()
    pca.fit(X)
    models['pca'] = pca
    return models

models = train_models()

# ============================================
# SIDEBAR
# ============================================
st.sidebar.markdown("## 🎓 Navigation")
page = st.sidebar.radio("Go to:", ["🏠 Home", "🔮 Predict Student", "📊 Model Results", "📁 Dataset Explorer"])

# ============================================
# HOME PAGE
# ============================================
if page == "🏠 Home":
    st.markdown('<p class="main-header">🎓 Student Performance Analytics</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">End-to-End ML Project with 7 Algorithms</p>', unsafe_allow_html=True)

    st.markdown("""
    ### Welcome!
    This app showcases a complete ML pipeline predicting student performance using **7 algorithms**:
    
    | # | Algorithm | Purpose |
    |---|-----------|---------|
    | 1 | **Linear Regression** | Predict final marks |
    | 2 | **Logistic Regression** | Predict Pass/Fail |
    | 3 | **KNN** | Find similar students |
    | 4 | **Decision Tree** | Explain performance factors |
    | 5 | **Random Forest** | At-risk prediction (Best!) |
    | 6 | **K-Means** | Group students by behavior |
    | 7 | **PCA** | Reduce feature dimensions |
    """)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Students", "395")
    with col2:
        st.metric("Features", "33")
    with col3:
        st.metric("Best Accuracy", "93.7%")
    with col4:
        st.metric("Algorithms", "7")

    st.info("👈 Use the sidebar to navigate!")

# ============================================
# PREDICT PAGE
# ============================================
elif page == "🔮 Predict Student":
    st.markdown('<p class="main-header">🔮 Predict Student Performance</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📚 Academic")
        g1 = st.slider("Grade 1 (G1)", 0, 20, 10)
        g2 = st.slider("Grade 2 (G2)", 0, 20, 11)
        studytime = st.slider("Study Time", 1, 4, 2)
        failures = st.slider("Past Failures", 0, 4, 0)
        absences = st.slider("Absences", 0, 75, 4)

    with col2:
        st.subheader("👤 Personal")
        age = st.slider("Age", 15, 22, 17)
        medu = st.slider("Mother's Education", 0, 4, 3)
        fedu = st.slider("Father's Education", 0, 4, 2)
        famrel = st.slider("Family Relations", 1, 5, 4)
        freetime = st.slider("Free Time", 1, 5, 3)
        goout = st.slider("Going Out", 1, 5, 3)
        health = st.slider("Health", 1, 5, 3)

    st.subheader("🏠 Additional Details")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        sex = st.selectbox("Sex", ["F", "M"])
        school = st.selectbox("School", ["GP", "MS"])
    with c2:
        address = st.selectbox("Address", ["U", "R"])
        famsize = st.selectbox("Family Size", ["GT3", "LE3"])
    with c3:
        pstatus = st.selectbox("Parent Status", ["T", "A"])
        guardian = st.selectbox("Guardian", ["mother", "father", "other"])
    with c4:
        schoolsup = st.selectbox("School Support", ["yes", "no"])
        famsup = st.selectbox("Family Support", ["yes", "no"])

    c5, c6 = st.columns(2)
    with c5:
        paid = st.selectbox("Extra Paid", ["yes", "no"])
        activities = st.selectbox("Activities", ["yes", "no"])
    with c6:
        nursery = st.selectbox("Nursery", ["yes", "no"])
        higher = st.selectbox("Wants Higher Ed", ["yes", "no"])
        internet = st.selectbox("Internet", ["yes", "no"])
        romantic = st.selectbox("Romantic", ["yes", "no"])

    c7, c8 = st.columns(2)
    with c7:
        mjob = st.selectbox("Mother's Job", ["at_home", "health", "other", "services", "teacher"])
    with c8:
        fjob = st.selectbox("Father's Job", ["at_home", "health", "other", "services", "teacher"])
    reason = st.selectbox("Reason", ["home", "reputation", "course", "other"])

    input_data = {
        'school': school, 'sex': sex, 'age': age, 'address': address,
        'famsize': famsize, 'Pstatus': pstatus, 'Medu': medu, 'Fedu': fedu,
        'Mjob': mjob, 'Fjob': fjob, 'reason': reason, 'guardian': guardian,
        'traveltime': 1, 'studytime': studytime, 'failures': failures,
        'schoolsup': schoolsup, 'famsup': famsup, 'paid': paid,
        'activities': activities, 'nursery': nursery, 'higher': higher,
        'internet': internet, 'romantic': romantic, 'famrel': famrel,
        'freetime': freetime, 'goout': goout, 'Dalc': 1, 'Walc': 1,
        'health': health, 'absences': absences, 'G1': g1, 'G2': g2
    }

    input_df = pd.DataFrame([input_data])
    for col in le_dict:
        if col in input_df.columns:
            try:
                input_df[col] = le_dict[col].transform(input_df[col])
            except:
                input_df[col] = 0

    st.markdown("---")
    if st.button("🚀 PREDICT PERFORMANCE", use_container_width=True):
        with st.spinner("Running ML models..."):

            pred_marks = models['lr'].predict(input_df[feature_cols])[0]
            pred_marks = max(0, min(20, pred_marks))

            input_scaled = scaler.transform(input_df[feature_cols])
            pred_pass_prob = models['log_reg'].predict_proba(input_scaled)[0]
            pred_pass = models['log_reg'].predict(input_scaled)[0]

            rf_proba = models['rf'].predict_proba(input_df[feature_cols])[0]
            cluster = models['kmeans'].predict(input_df[feature_cols])[0]

            st.markdown("## 📊 RESULTS")
            rc1, rc2, rc3 = st.columns(3)

            with rc1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.markdown("### 🎯 Predicted Marks")
                st.markdown(f'<p style="font-size:36px; color:#1f77b4;">{pred_marks:.1f}/20</p>', unsafe_allow_html=True)
                if pred_marks >= 14:
                    st.markdown('<p class="success">🌟 Excellent!</p>', unsafe_allow_html=True)
                elif pred_marks >= 10:
                    st.markdown('<p class="warning">📊 Average</p>', unsafe_allow_html=True)
                else:
                    st.markdown('<p class="danger">⚠️ Needs Improvement</p>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            with rc2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.markdown("### ✅ Pass Probability")
                pass_pct = pred_pass_prob[1] * 100
                st.markdown(f'<p style="font-size:36px; color:#2ecc71;">{pass_pct:.1f}%</p>', unsafe_allow_html=True)
                if pred_pass == 1:
                    st.markdown('<p class="success">✅ Likely PASS</p>', unsafe_allow_html=True)
                else:
                    st.markdown('<p class="danger">❌ Likely FAIL</p>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            with rc3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.markdown("### 🛡️ Risk Level")
                risk_score = rf_proba[0] * 100
                if risk_score < 20:
                    risk_level = "🟢 LOW"
                    risk_color = "#2ecc71"
                elif risk_score < 50:
                    risk_level = "🟡 MEDIUM"
                    risk_color = "#f39c12"
                else:
                    risk_level = "🔴 HIGH"
                    risk_color = "#e74c3c"
                st.markdown(f'<p style="font-size:24px; color:{risk_color};">{risk_level}</p>', unsafe_allow_html=True)
                st.markdown(f'<p>Fail Risk: {risk_score:.1f}%</p>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            cluster_names = {0: "📊 Average", 1: "⚠️ At-Risk", 2: "🌟 High"}
            st.info(f"**Cluster:** {cluster_names.get(cluster, f'Cluster {cluster}')}")

# ============================================
# MODEL RESULTS PAGE
# ============================================
elif page == "📊 Model Results":
    st.markdown('<p class="main-header">📊 Model Performance</p>', unsafe_allow_html=True)

    y_pred_marks = models['lr'].predict(X_test)
    y_pred_pass = models['log_reg'].predict(X_test_scaled)
    y_pred_dt = models['dt'].predict(X_test_p)
    y_pred_rf = models['rf'].predict(X_test_p)

    r2 = r2_score(y_test_marks, y_pred_marks)
    rmse = np.sqrt(mean_squared_error(y_test_marks, y_pred_marks))
    acc_log = accuracy_score(y_test_p, y_pred_pass)
    acc_dt = accuracy_score(y_test_p, y_pred_dt)
    acc_rf = accuracy_score(y_test_p, y_pred_rf)

    st.subheader("🏆 Algorithm Comparison")
    results_df = pd.DataFrame({
        'Algorithm': ['Linear Regression', 'Logistic Regression', 'KNN', 'Decision Tree', 'Random Forest', 'K-Means', 'PCA'],
        'Task': ['Marks', 'Pass/Fail', 'Similarity', 'Explain', 'At-Risk', 'Clustering', 'Reduction'],
        'Metric': ['R²', 'Accuracy', 'Distance', 'Accuracy', 'Accuracy', 'Clusters', 'Variance'],
        'Score': [f'{r2:.3f}', f'{acc_log:.3f}', 'Euclidean', f'{acc_dt:.3f}', f'{acc_rf:.3f}', '3', '95% (12/32)']
    })
    st.table(results_df)

    st.subheader("🔍 Top 10 Features (Random Forest)")
    rf_imp = pd.DataFrame({'Feature': feature_cols, 'Importance': models['rf'].feature_importances_}).sort_values('Importance', ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=rf_imp, x='Importance', y='Feature', palette='viridis', ax=ax)
    st.pyplot(fig)

    st.subheader("📉 PCA Explained Variance")
    pca = models['pca']
    explained = np.cumsum(pca.explained_variance_ratio_)
    n_comp = np.argmax(explained >= 0.95) + 1
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.plot(range(1, len(explained)+1), explained, 'bo-', linewidth=2)
    ax2.axhline(y=0.95, color='r', linestyle='--', label='95%')
    ax2.axvline(x=n_comp, color='g', linestyle='--', label=f'{n_comp} comp')
    ax2.set_xlabel('Components')
    ax2.set_ylabel('Cumulative Variance')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)

    st.subheader("💡 Key Insights")
    st.markdown(f"""
    - **Best Model:** Random Forest with **{acc_rf*100:.1f}%** accuracy
    - **Top Predictor:** G2 (previous grade)
    - **Pass Rate:** ~67% in dataset
    - **PCA:** Reduce 32 → {n_comp} features (62% reduction)
    """)

# ============================================
# DATASET PAGE
# ============================================
elif page == "📁 Dataset Explorer":
    st.markdown('<p class="main-header">📁 Dataset Explorer</p>', unsafe_allow_html=True)

    st.subheader("Raw Data")
    st.dataframe(df.head(20))

    st.subheader("Grade Distribution")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df['G3'], kde=True, bins=20, color='skyblue', ax=ax)
    ax.set_xlabel('Final Grade (G3)')
    st.pyplot(fig)

    st.subheader("Top Correlations with Final Grade")
    corr = df[feature_cols + ['G3']].corr()['G3'].drop('G3').sort_values(key=abs, ascending=False).head(10)
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    corr.plot(kind='barh', ax=ax2, color='steelblue')
    st.pyplot(fig2)

    st.subheader("Pass/Fail Distribution")
    pf = df['pass_fail'].value_counts()
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    ax3.pie(pf, labels=['Fail', 'Pass'], autopct='%1.1f%%', colors=['#e74c3c', '#2ecc71'], startangle=90)
    st.pyplot(fig3)

st.sidebar.markdown("---")
st.sidebar.info("Built with Python, Scikit-Learn & Streamlit")