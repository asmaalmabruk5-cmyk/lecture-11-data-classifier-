import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Train Models", layout="wide")
st.title("🏋️ Train the Models")

# 1) جلب البيانات من session_state أو تحميل عينة احتياطية من data/iris.csv
df = st.session_state.get("df")
target_col = st.session_state.get("target_col")

if df is None or target_col is None or target_col not in df.columns:
    default_path = "data/iris.csv"
    try:
        df = pd.read_csv(default_path)
        target_col = "species" if "species" in df.columns else df.columns[-1]
        st.info(
            "لم يتم تأكيد البيانات من الصفحة الرئيسية بعد؛ تم التحميل التلقائي من `data/iris.csv`."
        )
    except Exception as exc:
        st.error(f"تعذر تحميل البيانات: {exc}")
        st.stop()

feature_cols = [c for c in df.columns if c != target_col]
X_raw = df[feature_cols].copy()
y_raw = df[target_col].copy()

# تحويل الأعمدة النصية في الميزات إن وجدت
X_encoded = pd.get_dummies(X_raw, drop_first=False)
feature_names = list(X_encoded.columns)

# ترميز الهدف
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_raw.astype(str))
class_names = list(label_encoder.classes_)

# 2) الإعدادات
st.subheader("1. Settings")
col1, col2, col3 = st.columns(3)
with col1:
    test_pct = st.slider("Test part (%)", min_value=10, max_value=50, value=20, step=5)
with col2:
    k_neighbors = st.slider("K for KNN", min_value=1, max_value=15, value=5, step=1)
with col3:
    epochs = st.slider("Epochs for ANN", min_value=10, max_value=300, value=40, step=10)

# 3) التدريب
st.subheader("2. Training")
start_training = st.button("🚀 Start training", type="primary", use_container_width=True)

if start_training:
    test_size = test_pct / 100.0
    stratify_y = y_encoded if len(np.unique(y_encoded)) > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded.values,
        y_encoded,
        test_size=test_size,
        random_state=42,
        stratify=stratify_y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=int(k_neighbors)),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "Naive Bayes": GaussianNB(),
        "ANN (MLP)": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=int(epochs),
            random_state=42,
        ),
    }

    results_rows = []
    trained_models = {}
    predictions = {}
    conf_matrices = {}

    for name, model in models.items():
        if name in ("Logistic Regression", "KNN", "SVM", "ANN (MLP)"):
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            use_scaled = True
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            use_scaled = False

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        trained_models[name] = {"model": model, "scaled": use_scaled}
        predictions[name] = y_pred
        conf_matrices[name] = cm

        results_rows.append(
            {
                "Model": name,
                "Accuracy": round(float(acc), 4),
                "F1 (weighted)": round(float(f1), 4),
            }
        )

    results_df = pd.DataFrame(results_rows).sort_values(by="Accuracy", ascending=False)

    # حفظ النتائج في session_state لباقي الصفحات
    st.session_state["models_trained"] = True
    st.session_state["trained_models"] = trained_models
    st.session_state["scaler"] = scaler
    st.session_state["label_encoder"] = label_encoder
    st.session_state["class_names"] = class_names
    st.session_state["feature_names"] = feature_names
    st.session_state["raw_feature_cols"] = feature_cols
    st.session_state["target_col"] = target_col
    st.session_state["X_test"] = X_test
    st.session_state["X_test_scaled"] = X_test_scaled
    st.session_state["y_test"] = y_test
    st.session_state["predictions"] = predictions
    st.session_state["conf_matrices"] = conf_matrices
    st.session_state["results_df"] = results_df

    st.success("تم تدريب جميع النماذج بنجاح (بما في ذلك ANN عبر MLPClassifier).")

# عرض ملخص سريع إذا كانت النماذج مدربة
if st.session_state.get("models_trained"):
    results_df = st.session_state["results_df"]
    st.subheader("3. Training Summary")
    st.dataframe(results_df, use_container_width=True)

    best_model = results_df.iloc[0]["Model"]
    best_acc = results_df.iloc[0]["Accuracy"]
    st.info(f"أفضل نموذج حاليًا: **{best_model}** بدقة **{best_acc}**.")

    selected_model = st.selectbox("عرض تقرير تفصيلي لنموذج:", results_df["Model"].tolist())
    y_test = st.session_state["y_test"]
    y_pred = st.session_state["predictions"][selected_model]
    class_names = st.session_state["class_names"]

    report_text = classification_report(
        y_test, y_pred, target_names=[str(c) for c in class_names], zero_division=0
    )
    st.code(report_text, language="text")
