import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import csv

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="SMS Spam Filter",
    page_icon="📩",
    layout="wide"
)

# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #183153;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #526579;
    font-size: 17px;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #dce5ef;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# HEADING
# -----------------------------------

st.markdown(
    '<div class="main-title">📩 SMS Spam Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Based Messaging Security System</div>',
    unsafe_allow_html=True
)

st.write("")

# -----------------------------------
# DATASET URL
# -----------------------------------

DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"


# -----------------------------------
# LOAD DATA FUNCTION
# -----------------------------------

@st.cache_data
def load_data():

    data = pd.read_csv(
        DATA_URL,
        sep="\t",
        header=None,
        names=["label", "message"],
        quoting=csv.QUOTE_NONE,
        engine="python",
        on_bad_lines="skip"
    )

    data["label"] = data["label"].astype(str).str.lower().str.strip()

    data["message"] = data["message"].fillna("").astype(str)

    data = data[
        data["label"].isin(["ham", "spam"])
    ].copy()

    data = data.drop_duplicates()

    data = data[data["message"].str.strip() != ""]

    data["target"] = data["label"].map({
        "ham": 0,
        "spam": 1
    })

    data["message_length"] = data["message"].str.len()

    return data.reset_index(drop=True)


# -----------------------------------
# TRAIN MODEL FUNCTION
# -----------------------------------

@st.cache_resource
def trains_data(data):

    X = data["message"]
    y = data["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                max_features=5000,
                ngram_range=(1, 2)
            )
        ),
        (
            "classifier",
            MultinomialNB()
        )
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    y_probability = model.predict_proba(X_test)[:, 1]

    return (
        model,
        X_train,
        X_test,
        y_train,
        y_test,
        y_pred,
        y_probability
    )


# -----------------------------------
# LOAD DATA AND TRAIN MODEL
# -----------------------------------

try:

    with st.spinner("Loading dataset and training machine learning model..."):

        data = load_data()

        (
            model,
            X_train,
            X_test,
            y_train,
            y_test,
            y_pred,
            y_probability
        ) = trains_data(data)

except Exception as e:

    st.error("Dataset loading or model training failed.")

    st.write("Error:", str(e))

    st.info("Please check your internet connection and try again.")

    st.stop()


# -----------------------------------
# MODEL PERFORMANCE
# -----------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

auc = roc_auc_score(y_test, y_probability)

cm = confusion_matrix(y_test, y_pred)

tn, fp, fn, tp = cm.ravel()


# -----------------------------------
# SIDEBAR
# -----------------------------------

st.sidebar.title("📩 SMS Spam Filter")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "SMS Prediction",
        "Data Analysis",
        "Model Performance",
        "Error Analysis"
    ]
)

st.sidebar.divider()

st.sidebar.success("Machine Learning Model: Trained")

st.sidebar.write("Algorithm: Naive Bayes")

st.sidebar.write("Dataset: SMS Collection")

st.sidebar.write("Features: TF-IDF")


# -----------------------------------
# DASHBOARD
# -----------------------------------

if menu == "Dashboard":

    st.header("📊 Project Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Messages",
        f"{len(data):,}"
    )

    col2.metric(
        "Spam Messages",
        f"{(data['label'] == 'spam').sum():,}"
    )

    col3.metric(
        "Normal Messages",
        f"{(data['label'] == 'ham').sum():,}"
    )

    col4.metric(
        "Model Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    st.divider()

    st.subheader("📈 Model Evaluation")

    c1, c2, c3 = st.columns(3)

    c1.metric("Precision", f"{precision * 100:.2f}%")

    c2.metric("Recall", f"{recall * 100:.2f}%")

    c3.metric("F1 Score", f"{f1 * 100:.2f}%")

    st.divider()

    st.subheader("📊 SMS Message Distribution")

    label_counts = data["label"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        ["Normal (Ham)", "Spam"],
        [
            label_counts.get("ham", 0),
            label_counts.get("spam", 0)
        ]
    )

    ax.set_title("Normal vs Spam Messages")

    ax.set_ylabel("Number of Messages")

    ax.grid(axis="y", alpha=0.3)

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("📋 Dataset Preview")

    st.dataframe(
        data[["label", "message", "message_length"]].head(10),
        use_container_width=True
    )


# -----------------------------------
# SMS PREDICTION
# -----------------------------------

elif menu == "SMS Prediction":

    st.header("🔍 SMS Spam Prediction")

    st.write(
        "Enter any SMS message below to check whether it is Spam or Normal."
    )

    with st.form("prediction_form"):

        user_message = st.text_area(
            "Enter Your SMS Message",
            placeholder="Example: Congratulations! You won a free prize. Click here...",
            height=150
        )

        predict_button = st.form_submit_button(
            "🚀 Predict Message",
            use_container_width=True
        )

    if predict_button:

        if not user_message.strip():

            st.warning("Please enter a message first.")

        else:

            prediction = model.predict([user_message])[0]

            probabilities = model.predict_proba(
                [user_message]
            )[0]

            spam_probability = probabilities[1] * 100

            normal_probability = probabilities[0] * 100

            st.divider()

            if prediction == 1:

                st.error("🚨 SPAM MESSAGE DETECTED!")

                st.write(
                    "This message is classified as Spam by the model."
                )

            else:

                st.success("✅ NORMAL MESSAGE (HAM)")

                st.write(
                    "This message is classified as Normal by the model."
                )

            st.subheader("Prediction Confidence")

            col1, col2 = st.columns(2)

            col1.metric(
                "Normal Probability",
                f"{normal_probability:.2f}%"
            )

            col2.metric(
                "Spam Probability",
                f"{spam_probability:.2f}%"
            )

            st.write("Prediction Probability")

            st.progress(
                int(round(spam_probability))
            )

            st.caption(
                "Spam probability: {:.2f}%".format(spam_probability)
            )

            st.info(
                "This is a machine learning prediction, not a guarantee. "
                "Some messages may be incorrectly classified."
            )


# -----------------------------------
# DATA ANALYSIS
# -----------------------------------

elif menu == "Data Analysis":

    st.header("📊 Dataset Analysis")

    col1, col2 = st.columns(2)

    # CLASS DISTRIBUTION

    with col1:

        st.subheader("Message Class Distribution")

        counts = data["label"].value_counts()

        fig, ax = plt.subplots()

        ax.pie(
            [
                counts.get("ham", 0),
                counts.get("spam", 0)
            ],
            labels=["Normal", "Spam"],
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title("SMS Category Percentage")

        st.pyplot(fig)

        plt.close(fig)

    # MESSAGE LENGTH

    with col2:

        st.subheader("Message Length Distribution")

        fig, ax = plt.subplots()

        ax.hist(
            data[data["label"] == "ham"]["message_length"],
            bins=30,
            alpha=0.6,
            label="Normal"
        )

        ax.hist(
            data[data["label"] == "spam"]["message_length"],
            bins=30,
            alpha=0.6,
            label="Spam"
        )

        ax.set_xlabel("Message Length")

        ax.set_ylabel("Frequency")

        ax.legend()

        ax.set_title("Message Length Comparison")

        st.pyplot(fig)

        plt.close(fig)

    st.divider()

    st.subheader("Average Message Length")

    avg_length = data.groupby(
        "label"
    )["message_length"].mean()

    fig, ax = plt.subplots()

    ax.bar(
        ["Normal", "Spam"],
        [
            avg_length.get("ham", 0),
            avg_length.get("spam", 0)
        ]
    )

    ax.set_ylabel("Average Characters")

    ax.set_title("Average SMS Length")

    st.pyplot(fig)

    plt.close(fig)


# -----------------------------------
# MODEL PERFORMANCE
# -----------------------------------

elif menu == "Model Performance":

    st.header("🎯 Machine Learning Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")

    col2.metric("Precision", f"{precision * 100:.2f}%")

    col3.metric("Recall", f"{recall * 100:.2f}%")

    col4.metric("F1 Score", f"{f1 * 100:.2f}%")

    st.divider()

    # CONFUSION MATRIX

    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots(figsize=(6, 4))

    image = ax.imshow(cm, interpolation="nearest")

    ax.set_title("Confusion Matrix")

    ax.set_xlabel("Predicted Label")

    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])

    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Normal", "Spam"])

    ax.set_yticklabels(["Normal", "Spam"])

    for i in range(2):

        for j in range(2):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=14
            )

    fig.colorbar(image, ax=ax)

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # ROC CURVE

    st.subheader("ROC Curve")

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_probability
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.plot(
        fpr,
        tpr,
        label=f"Naive Bayes (AUC = {auc:.3f})"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.set_title("ROC Curve")

    ax.legend()

    ax.grid(alpha=0.3)

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # ACTUAL VS PREDICTED

    st.subheader("Actual vs Predicted Messages")

    comparison = pd.DataFrame({
        "Actual": y_test.map({
            0: "Normal",
            1: "Spam"
        }),
        "Predicted": pd.Series(
            y_pred,
            index=y_test.index
        ).map({
            0: "Normal",
            1: "Spam"
        })
    })

    comparison_counts = pd.crosstab(
        comparison["Actual"],
        comparison["Predicted"]
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    comparison_counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Actual vs Predicted Results")

    ax.set_ylabel("Number of Messages")

    ax.set_xlabel("Actual Category")

    ax.legend(title="Predicted")

    ax.tick_params(axis="x", rotation=0)

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Spam"],
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )


# -----------------------------------
# ERROR ANALYSIS
# -----------------------------------

elif menu == "Error Analysis":

    st.header("⚠️ Prediction Error Analysis")

    st.write(
        "This section shows incorrect predictions made by the model."
    )

    # ERROR CALCULATION

    error_count = np.sum(y_test.values != y_pred)

    correct_count = len(y_test) - error_count

    col1, col2, col3 = st.columns(3)

    col1.metric("Correct Predictions", correct_count)

    col2.metric("Incorrect Predictions", error_count)

    col3.metric(
        "Error Rate",
        f"{error_count / len(y_test) * 100:.2f}%"
    )

    st.divider()

    # ERROR GRAPH

    st.subheader("Correct vs Incorrect Predictions")

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.bar(
        ["Correct", "Incorrect"],
        [correct_count, error_count]
    )

    ax.set_ylabel("Number of Predictions")

    ax.set_title("Model Prediction Errors")

    ax.grid(axis="y", alpha=0.3)

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # FALSE POSITIVE AND FALSE NEGATIVE

    st.subheader("False Prediction Analysis")

    col1, col2 = st.columns(2)

    col1.metric(
        "False Positives",
        int(fp),
        help="Normal messages incorrectly predicted as Spam"
    )

    col2.metric(
        "False Negatives",
        int(fn),
        help="Spam messages incorrectly predicted as Normal"
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.bar(
        [
            "False Positive",
            "False Negative"
        ],
        [fp, fn]
    )

    ax.set_title("Types of Prediction Errors")

    ax.set_ylabel("Number of Errors")

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # INCORRECT PREDICTION TABLE

    st.subheader("Incorrectly Predicted Messages")

    error_data = pd.DataFrame({
        "Message": X_test.values,
        "Actual": y_test.map({
            0: "Normal",
            1: "Spam"
        }).values,
        "Predicted": pd.Series(
            y_pred,
            index=y_test.index
        ).map({
            0: "Normal",
            1: "Spam"
        }).values
    }, index=y_test.index)

    error_data = error_data[
        error_data["Actual"] != error_data["Predicted"]
    ]

    if len(error_data) > 0:

        st.dataframe(
            error_data.head(50),
            use_container_width=True
        )

    else:

        st.success("No incorrect predictions in the test dataset.")

    st.divider()

    st.caption(
        "SMS Spam Detection System | Built using Python, "
        "Streamlit, Pandas and Scikit-learn"
    )
