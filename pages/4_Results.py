import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="Results", layout="wide")
st.title("🏆 Results")

if not st.session_state.get("models_trained"):
    st.warning("No trained models found yet. Please run training on **Train Models** first.")
    st.stop()

results_df = st.session_state.get("results_df")
trained_models = st.session_state.get("trained_models", {})
predictions = st.session_state.get("predictions", {})
conf_matrices = st.session_state.get("conf_matrices", {})
y_test = st.session_state.get("y_test")
class_names = st.session_state.get("class_names")

# بناء قاموس accuracies بأمان من session_state أو results_df
accuracies = st.session_state.get("accuracies")
if not isinstance(accuracies, dict) or len(accuracies) == 0:
    accuracies = {}
    if isinstance(results_df, pd.DataFrame) and {"Model", "Accuracy"}.issubset(results_df.columns):
        for _, row in results_df.iterrows():
            accuracies[str(row["Model"])] = float(row["Accuracy"])
    elif y_test is not None and isinstance(predictions, dict):
        for name, y_pred in predictions.items():
            accuracies[str(name)] = float(accuracy_score(y_test, y_pred))

if not accuracies:
    st.warning("Accuracies are empty. Please re-run **Start training** on **Train Models**.")
    st.stop()

# اختيار أفضل نموذج بأمان
best_model = max(accuracies, key=accuracies.get)
best_acc = accuracies[best_model]

col1, col2 = st.columns(2)
col1.metric("Best Model", best_model)
col2.metric("Best Accuracy", f"{best_acc:.4f}")

st.subheader("Models Comparison")
if isinstance(results_df, pd.DataFrame) and not results_df.empty:
    st.dataframe(results_df, use_container_width=True)
else:
    comp_df = pd.DataFrame(
        [{"Model": k, "Accuracy": round(v, 4)} for k, v in accuracies.items()]
    ).sort_values(by="Accuracy", ascending=False)
    st.dataframe(comp_df, use_container_width=True)

# رسم مقارنة الدقة
chart_df = pd.DataFrame(
    {"Accuracy": list(accuracies.values())},
    index=list(accuracies.keys()),
)
st.subheader("Accuracy Chart")
st.bar_chart(chart_df)

# تفاصيل نموذج محدد
st.subheader("Model Details")
model_names = list(accuracies.keys())
selected = st.selectbox("Choose a model", model_names, index=model_names.index(best_model))

if y_test is not None and selected in predictions:
    y_pred = predictions[selected]
    cm = conf_matrices.get(selected)
    if cm is None:
        cm = confusion_matrix(y_test, y_pred)

    labels = [str(c) for c in class_names] if class_names is not None else None
    cm_df = pd.DataFrame(
        cm,
        index=[f"True_{l}" for l in labels] if labels else None,
        columns=[f"Pred_{l}" for l in labels] if labels else None,
    )
    st.write("Confusion Matrix")
    st.dataframe(cm_df, use_container_width=True)

    st.write("Classification Report")
    report_str = classification_report(
        y_test,
        y_pred,
        target_names=labels,
        zero_division=0,
    )
    st.code(report_str, language="text")
