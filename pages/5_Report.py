import pandas as pd
import streamlit as st

from utils import init_state, need_models, show_sidebar

st.set_page_config(page_title="Report", page_icon="📄", layout="wide")
init_state()
show_sidebar()

st.title("📄 Final Report")
need_models()

# ========== TASK 5: START ==========
# Complete this page.
# 1. Show the number of rows:   len(st.session_state.data)
# 2. Make a table (DataFrame) with two columns: "Model" and "Accuracy (%)"
#    The numbers are in the dictionary st.session_state.accuracies
# 3. Show the table:            st.dataframe(...)
# 4. Add a download button:     st.download_button("Download",
#                                   table.to_csv(index=False), "report.csv")
# ========== TASK 5: END ==========
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Final Report", layout="wide")
st.title("📄 Final Report")

if not st.session_state.get("models_trained"):
    st.warning("No trained models found yet. Please run training on **Train Models** first.")
    st.stop()

results_df = st.session_state.get("results_df")
target_col = st.session_state.get("target_col", "N/A")
class_names = st.session_state.get("class_names", [])

st.subheader("Summary")
st.write(f"- **Target column:** `{target_col}`")
st.write(f"- **Classes:** {', '.join(str(c) for c in class_names) if class_names else 'N/A'}")

if isinstance(results_df, pd.DataFrame) and not results_df.empty:
    best_row = results_df.iloc[0]
    st.success(f"Best model: **{best_row['Model']}** (Accuracy: **{best_row['Accuracy']}**)")
    st.dataframe(results_df, use_container_width=True)

    csv_data = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Results (CSV)",
        data=csv_data,
        file_name="model_results_report.csv",
        mime="text/csv",
    )
