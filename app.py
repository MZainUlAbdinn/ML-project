import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

# ======================
# Page Config
# ======================
st.set_page_config(
    page_title="EDA & ML Studio",
    layout="wide"
)

# ======================
# Tabs
# ======================
tab1, tab2 = st.tabs(["📊 EDA & Analysis", "🧠 Model Training & Prediction"])

# ======================
# Tab 1: EDA
# ======================
with tab1:
    st.title("📊 Data Science EDA Studio")
    st.markdown("Upload your dataset and get **professional EDA & insights**.")

    # Upload Section
    uploaded_file = st.file_uploader("📂 Upload CSV or Excel file", type=["csv", "xlsx"])

    if uploaded_file is None:
        st.info("👆 Please upload a dataset to begin")
        st.stop()

    @st.cache_data
    def load_data(uploaded_file):
        if uploaded_file.name.endswith(".csv"):
            return pd.read_csv(uploaded_file)
        else:
            return pd.read_excel(uploaded_file)

    df = load_data(uploaded_file)
    st.success("Dataset uploaded successfully!")

    # Dataset Preview
    st.subheader("🔍 Dataset Preview")
    st.dataframe(df.head())

    # Dataset Info
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())

    # ======================
    # Missing Value Handling
    # ======================
    with st.expander("🧼 Missing Value Analysis & Treatment", expanded=True):
        missing_cols = df.columns[df.isnull().sum() > 0]
        if len(missing_cols) == 0:
            st.success("No missing values found 🎉")
        else:
            st.write("Columns with missing values:", missing_cols.tolist())
            for col in missing_cols:
                st.markdown(f"### 🔸 Column: {col}")
                missing_count = df[col].isnull().sum()

                # Numerical
                if df[col].dtype in ["int64", "float64"]:
                    st.write(f"Missing values: **{missing_count}**")
                    sample_df = df[[col]].dropna().sample(min(1000, df[col].dropna().shape[0]))
                    fig = px.histogram(
                        sample_df,
                        x=col,
                        title=f"Distribution of {col} (Before Imputation)",
                        color_discrete_sequence=["#6C63FF"]
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    skewness = df[col].skew()
                    st.write(f"📐 **Skewness:** `{round(skewness, 3)}`")

                    # Decision Logic
                    if missing_count < 20:
                        fill_value = df[col].mode()[0]
                        technique = "Mode"
                        reason = "Less than 20 values were missing, mode is safest."
                    elif -0.5 <= skewness <= 0.5:
                        fill_value = df[col].mean()
                        technique = "Mean"
                        reason = "Distribution is approximately normal (skewness ≈ 0)."
                    else:
                        fill_value = df[col].median()
                        technique = "Median"
                        reason = "Distribution is skewed, median is robust to outliers."

                    df[col].fillna(fill_value, inplace=True)
                    st.success(f"**Technique Used:** {technique}  \n**Reason:** {reason}")

                # Categorical
                else:
                    st.write(f"Missing values: **{missing_count}**")
                    df[col].fillna("None", inplace=True)
                    st.success("**Technique Used:** Filled with `'None'`  \n**Reason:** Preserves missing info without bias.")

    # ======================
    # Unique Values in Categorical Columns
    # ======================
    cat_cols = df.select_dtypes(exclude=np.number).columns
    st.subheader("🔹 Unique Values in Categorical Columns")
    for col in cat_cols:
        n_unique = df[col].nunique()
        if n_unique <= 20:
            st.markdown(f"**{col}**: {df[col].unique().tolist()}")
        else:
            st.markdown(f"**{col}**: {n_unique} unique values (Too many to display)")

    # ======================
    # Univariate Analysis
    # ======================
    with st.expander("📈 Univariate Analysis", expanded=True):
        st.subheader("🔹 Univariate Analysis")

        num_cols = df.select_dtypes(include=np.number).columns

        # Numerical Columns
        if len(num_cols) > 0:
            st.markdown("### 🔹 Numerical Columns")
            for col in num_cols:
                st.markdown(f"#### {col}")
                c1, c2 = st.columns(2)
                with c1:
                    sample_df = df[[col]].sample(min(1000, len(df)))
                    fig = px.histogram(sample_df, x=col, nbins=30, title=f"Histogram of {col}", color_discrete_sequence=["#6C63FF"])
                    st.plotly_chart(fig, use_container_width=True)
                with c2:
                    fig = px.ecdf(sample_df, x=col, title=f"ECDF of {col}", color_discrete_sequence=["#00C49F"])
                    st.plotly_chart(fig, use_container_width=True)

        # Categorical Columns
        if len(cat_cols) > 0:
            st.markdown("### 🔹 Categorical Columns")
            for col in cat_cols:
                st.markdown(f"#### {col}")
                counts = df[col].value_counts().nlargest(20).reset_index()
                counts.columns = [col, "count"]
                fig = px.bar(counts, x=col, y="count", title=f"Count Plot of {col} (Top 20 categories)", color_discrete_sequence=["#FF6F61"])
                st.plotly_chart(fig, use_container_width=True)

    # ======================
    # Outlier Detection
    # ======================
    with st.expander("🚨 Outlier Detection & Treatment", expanded=True):
        st.markdown("Select numeric column to view before/after boxplots")
        selected_num = st.selectbox("Choose column", num_cols)

        fig_before = px.box(df, y=selected_num, title=f"Before Outlier Treatment – {selected_num}", color_discrete_sequence=["#EF553B"])
        st.plotly_chart(fig_before, use_container_width=True)

        # IQR
        Q1 = df[selected_num].quantile(0.25)
        Q3 = df[selected_num].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df[selected_num] = np.clip(df[selected_num], lower, upper)

        fig_after = px.box(df, y=selected_num, title=f"After Outlier Treatment – {selected_num}", color_discrete_sequence=["#00C49F"])
        st.plotly_chart(fig_after, use_container_width=True)
        st.success("Outliers handled using IQR method")

    # ======================
    # Feature Engineering
    # ======================
    with st.expander("🧠 Feature Engineering", expanded=True):
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
        st.success("Categorical variables encoded")

    # ======================
    # Bivariate Analysis
    # ======================
    with st.expander("🔗 Bivariate & Multivariate Analysis", expanded=True):
        st.subheader("🔹 Bivariate Analysis")
        target = st.selectbox("🎯 Select Target Variable", df.columns)
        # Numeric vs Numeric
        if df[target].dtype in ["int64", "float64"]:
            for col in num_cols:
                if col != target:
                    sample_df = df[[col, target]].sample(min(1000, len(df)))
                    fig = px.scatter(sample_df, x=col, y=target, trendline="ols", title=f"{col} vs {target}", color_discrete_sequence=["#636EFA"])
                    st.plotly_chart(fig, use_container_width=True)

        # Numeric vs Categorical
        if target in cat_cols:
            for col in num_cols:
                fig = px.violin(df, x=target, y=col, box=True, points="all", title=f"{col} distribution across {target}", color_discrete_sequence=["#AB63FA"])
                st.plotly_chart(fig, use_container_width=True)

    # Pairplot
    with st.expander("🔍 Pairwise Relationships (Sampled)", expanded=True):
        sample_df = df[num_cols].sample(min(300, len(df)))
        fig = px.scatter_matrix(sample_df, dimensions=num_cols, title="Pair Plot (Sampled Data)", color_discrete_sequence=["#00CC96"])
        st.plotly_chart(fig, use_container_width=True)

    # Correlation Heatmap
    with st.expander("📊 Correlation Heatmap", expanded=True):
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

    st.success("🎉 EDA Completed Successfully")

# ======================
# Tab 2: Model Training & Prediction
# ======================
with tab2:
    st.title("🧠 Supervised Classification Models")

    if uploaded_file is not None:
        target = st.selectbox("🎯 Select Target Variable for Modeling", df.columns)
        X = df.drop(columns=[target])
        y = df[target]

        # Encode categorical
        for col in X.select_dtypes(exclude=np.number).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])

        # Scale numeric
        scaler = StandardScaler()
        num_cols = X.select_dtypes(include=np.number).columns
        X[num_cols] = scaler.fit_transform(X[num_cols])

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Models
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(),
            "Random Forest": RandomForestClassifier(),
            "KNN": KNeighborsClassifier(),
            "Gradient Boosting": GradientBoostingClassifier()
        }

        results = []
        st.subheader("📊 Model Performance & Confusion Matrices")
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            results.append({"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1})

            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_title(f"Confusion Matrix - {name}")
            st.pyplot(fig)

        results_df = pd.DataFrame(results)
        st.dataframe(results_df)

        # Accuracy Comparison
        fig = px.bar(results_df.sort_values("Accuracy", ascending=False), x="Model", y="Accuracy", color="Accuracy",
                     color_continuous_scale="blues", title="Model Accuracy Comparison")
        st.plotly_chart(fig, use_container_width=True)

        # ======================
        # Custom Prediction Function
    st.subheader("🩺 Custom Prediction")

    feature_names = X.columns.tolist()

    selected_features = st.multiselect(
        "Select EXACTLY 5 features for prediction",
        feature_names,
        max_selections=5
    )

    if len(selected_features) == 5:
        user_inputs = {}

        for f in selected_features:
            user_inputs[f] = st.number_input(f, value=0.0)

        # Build full input row
        input_row = [user_inputs.get(col, 0.0) for col in feature_names]

        if st.button("🔍 Predict"):
            input_array = np.array(input_row).reshape(1, -1)
            input_scaled = scaler.transform(input_array)

            best_model_name = results_df.sort_values("Accuracy", ascending=False).iloc[0]["Model"]
            best_model = models[best_model_name]

            prediction = best_model.predict(input_scaled)[0]

            st.success(
                f"🧠 Model Used: {best_model_name}\n\n"
                f"🎯 Prediction: {'Malignant' if prediction == 0 else 'Benign'}"
            )
    else:
        st.info("Please select exactly **5 features** to proceed")

