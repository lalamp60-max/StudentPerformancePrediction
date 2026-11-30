import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import json

from pathlib import Path
from io import BytesIO
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "student_data.csv"

UPLOAD_DIR = BASE_DIR / "uploaded_datasets"

ACTIVE_DATASET_PATH = UPLOAD_DIR / "active_dataset.csv"

MODEL_PATH = BASE_DIR / "student_model.pkl"

METRICS_PATH = BASE_DIR / "model_metrics.json"

HISTORY_PATH = BASE_DIR / "prediction_history.csv"

UPLOAD_DIR.mkdir(exist_ok=True)


# =====================================================
# 2. REQUIRED DATASET COLUMNS
# =====================================================

FEATURE_COLUMNS = [
    "study_hours",
    "attendance",
    "previous_score",
    "assignment_score"
]

TARGET_COLUMN = "final_marks"

REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


# =====================================================
# 3. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)


# =====================================================
# 4. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

[data-testid="stAppViewContainer"] {
    background-color: #F5F8FC;
}

[data-testid="stHeader"] {
    background-color: #F5F8FC;
}

.header {
    background: linear-gradient(120deg, #1565C0, #512DA8);
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 25px;
}

.header h1 {
    color: white !important;
    font-size: 34px;
    font-weight: bold;
}

.header p {
    color: white !important;
    font-size: 17px;
}

.section-title {
    color: #1565C0 !important;
    font-size: 25px;
    font-weight: bold;
}

[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #DCE6F1;
    box-shadow: 0px 3px 10px rgba(0,0,0,0.05);
}

[data-testid="stMetricLabel"] {
    color: #52677D !important;
}

[data-testid="stMetricValue"] {
    color: #1565C0 !important;
    font-weight: bold;
}

[data-testid="stSidebar"] {
    background-color: #EAF1FB;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2 {
    color: #102A43 !important;
}

.stButton button,
.stFormSubmitButton button,
.stDownloadButton button {
    background: linear-gradient(90deg, #1565C0, #512DA8);
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: bold;
}

.result-card {
    background: linear-gradient(120deg, #1565C0, #512DA8);
    padding: 35px;
    border-radius: 18px;
    text-align: center;
    color: white;
}

.result-card h1,
.result-card h3,
.result-card p {
    color: white !important;
}

.category-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border-left: 7px solid;
    margin-top: 12px;
    margin-bottom: 15px;
}

[data-testid="stDataFrame"] {
    background-color: white;
    border-radius: 12px;
}

hr {
    border-color: #DCE6F1;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 5. DATASET VALIDATION
# =====================================================

def validate_dataset(df):

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        return False, (
            "Missing columns: " +
            ", ".join(missing_columns)
        )

    df = df[REQUIRED_COLUMNS].copy()

    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    if df.isnull().any().any():
        return False, (
            "Dataset contains empty or non-numeric values."
        )

    if len(df) < 10:
        return False, (
            "Dataset must contain at least 10 valid records."
        )

    if (
        (df["study_hours"] < 0).any()
        or (df["study_hours"] > 24).any()
    ):
        return False, (
            "Study hours must be between 0 and 24."
        )

    for col in [
        "attendance",
        "previous_score",
        "assignment_score",
        "final_marks"
    ]:

        if (
            (df[col] < 0).any()
            or (df[col] > 100).any()
        ):
            return False, (
                f"{col} values must be between 0 and 100."
            )

    return True, df


# =====================================================
# 6. TRAIN MODEL AND EVALUATE
# =====================================================

def train_and_save_model(df):

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    evaluation_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    evaluation_model.fit(X_train, y_train)

    predictions = evaluation_model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    # Train final model using complete dataset

    final_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    final_model.fit(X, y)

    # Save trained model

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(final_model, file)

    # Save metrics

    metrics = {
        "mae": float(mae),
        "r2": float(r2),
        "total_records": int(len(df)),
        "trained_on": datetime.now().strftime(
            "%d-%m-%Y %I:%M %p"
        )
    }

    with open(METRICS_PATH, "w") as file:
        json.dump(metrics, file, indent=4)

    return final_model, metrics


# =====================================================
# 7. LOAD ACTIVE DATASET
# =====================================================

@st.cache_data
def load_dataset():

    if ACTIVE_DATASET_PATH.exists():
        path = ACTIVE_DATASET_PATH
    else:
        path = DATASET_PATH

    df = pd.read_csv(path)

    valid, result = validate_dataset(df)

    if not valid:
        raise ValueError(result)

    return result


try:

    data = load_dataset()

except Exception as error:

    st.error(f"Dataset Error: {error}")
    st.stop()


# =====================================================
# 8. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Model file not found. Run model.py first."
        )

    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


try:

    model = load_model()

except Exception as error:

    st.error(str(error))
    st.stop()


# =====================================================
# 9. LOAD MODEL METRICS
# =====================================================

def load_metrics():

    if METRICS_PATH.exists():

        with open(METRICS_PATH, "r") as file:
            return json.load(file)

    return None


metrics = load_metrics()


# =====================================================
# 10. PERFORMANCE CATEGORY
# =====================================================

def get_category(marks):

    if marks >= 85:
        return "Excellent 🌟"

    elif marks >= 70:
        return "Good 👍"

    elif marks >= 50:
        return "Average 📘"

    else:
        return "Needs Improvement ⚠️"


# =====================================================
# 11. SAVE PREDICTION HISTORY
# =====================================================

def save_prediction_history(record):

    new_record = pd.DataFrame([record])

    if HISTORY_PATH.exists():

        old_records = pd.read_csv(HISTORY_PATH)

        updated_records = pd.concat(
            [old_records, new_record],
            ignore_index=True
        )

    else:

        updated_records = new_record

    updated_records.to_csv(
        HISTORY_PATH,
        index=False
    )


# =====================================================
# 12. GENERATE PDF REPORT
# =====================================================

def generate_pdf_report(
    student_name,
    study_hours,
    attendance,
    previous_score,
    assignment_score,
    prediction,
    category
):

    buffer = BytesIO()

    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=50,
        bottomMargin=50
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=22,
        textColor=colors.HexColor("#1565C0"),
        alignment=TA_CENTER,
        spaceAfter=15
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=10,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#52677D"),
        spaceAfter=20
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=15,
        textColor=colors.HexColor("#1565C0"),
        spaceBefore=15,
        spaceAfter=12
    )

    story = []

    story.append(
        Paragraph(
            "STUDENT PERFORMANCE REPORT",
            title_style
        )
    )

    story.append(
        Paragraph(
            "Machine Learning Based Academic Performance Analysis",
            subtitle_style
        )
    )

    story.append(Spacer(1, 15))

    report_date = datetime.now().strftime(
        "%d-%m-%Y %I:%M %p"
    )

    story.append(
        Paragraph(
            f"<b>Report Generated:</b> {report_date}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Prediction Result",
            heading_style
        )
    )

    result_data = [
        ["Description", "Result"],
        ["Student Name", student_name],
        ["Predicted Final Marks", f"{prediction:.2f} / 100"],
        ["Performance Category", category]
    ]

    result_table = Table(
        result_data,
        colWidths=[250, 200]
    )

    result_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#1565C0")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("BACKGROUND", (0, 1), (-1, -1),
             colors.HexColor("#EAF1FB")),
            ("GRID", (0, 0), (-1, -1), 1,
             colors.HexColor("#DCE6F1")),
            ("PADDING", (0, 0), (-1, -1), 10)
        ])
    )

    story.append(result_table)

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Student Academic Details",
            heading_style
        )
    )

    student_data = [
        ["Academic Parameter", "Value"],
        ["Daily Study Hours", f"{study_hours} Hours"],
        ["Attendance", f"{attendance}%"],
        ["Previous Examination Score", f"{previous_score}/100"],
        ["Assignment Score", f"{assignment_score}/100"]
    ]

    student_table = Table(
        student_data,
        colWidths=[250, 200]
    )

    student_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#512DA8")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("BACKGROUND", (0, 1), (-1, -1),
             colors.HexColor("#F5F8FC")),
            ("GRID", (0, 0), (-1, -1), 1,
             colors.HexColor("#DCE6F1")),
            ("PADDING", (0, 0), (-1, -1), 10)
        ])
    )

    story.append(student_table)

    story.append(Spacer(1, 25))

    story.append(
        Paragraph(
            "This report was generated by the Student "
            "Performance Prediction System using Machine Learning.",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "Developed using Python, Pandas, "
            "Scikit-learn and Streamlit.",
            subtitle_style
        )
    )

    pdf.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# =====================================================
# 13. HEADER
# =====================================================

st.markdown("""
<div class="header">

<h1>🎓 Student Performance Prediction System</h1>

<p>
Machine Learning Based Student Academic Performance Analysis
</p>

</div>
""", unsafe_allow_html=True)


# =====================================================
# 14. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🎓 Student Portal")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home Dashboard",
        "Predict Performance",
        "Prediction History",
        "Dataset Upload",
        "Analytics",
        "Model Performance"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Developed using Python, Pandas, NumPy, "
    "Scikit-learn, ReportLab and Streamlit."
)


# =====================================================
# 15. HOME DASHBOARD
# =====================================================

if page == "Home Dashboard":

    st.markdown(
        '<p class="section-title">📊 Dashboard Overview</p>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Total Students",
            len(data)
        )

    with col2:

        st.metric(
            "Average Final Marks",
            f"{data['final_marks'].mean():.2f}"
        )

    with col3:

        st.metric(
            "Average Attendance",
            f"{data['attendance'].mean():.2f}%"
        )

    st.markdown("---")

    st.subheader("📋 Student Dataset")

    st.dataframe(
        data,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("📈 Student Final Marks")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.bar(
        range(1, len(data) + 1),
        data["final_marks"]
    )

    ax.set_xlabel("Student Number")
    ax.set_ylabel("Final Marks")
    ax.set_title("Student Academic Performance")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)

    st.pyplot(fig)

    plt.close(fig)


# =====================================================
# 16. PREDICT PERFORMANCE
# =====================================================

elif page == "Predict Performance":

    st.markdown(
        '<p class="section-title">🤖 Predict Student Performance</p>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter student academic details to predict final examination marks."
    )

    with st.form("prediction_form"):

        st.subheader("👨‍🎓 Student Academic Information")

        student_name = st.text_input(
            "👤 Student Name",
            placeholder="Enter student full name"
        )

        col1, col2 = st.columns(2)

        with col1:

            study_hours = st.slider(
                "📚 Daily Study Hours",
                0.0, 12.0, 5.0, 0.5
            )

            attendance = st.slider(
                "📅 Attendance Percentage",
                0, 100, 75
            )

        with col2:

            previous_score = st.slider(
                "📝 Previous Examination Score",
                0, 100, 65
            )

            assignment_score = st.slider(
                "📖 Assignment Score",
                0, 100, 70
            )

        submit = st.form_submit_button(
            "🚀 Predict Performance",
            use_container_width=True
        )

    if submit:

        if not student_name.strip():

            st.error(
                "Please enter the student's name."
            )

        else:

            input_data = pd.DataFrame(
                [[
                    study_hours,
                    attendance,
                    previous_score,
                    assignment_score
                ]],
                columns=FEATURE_COLUMNS
            )

            prediction = float(
                model.predict(input_data)[0]
            )

            prediction = max(
                0,
                min(100, prediction)
            )

            category = get_category(prediction)

            # SAVE PREDICTION HISTORY

            history_record = {
                "Date & Time": datetime.now().strftime(
                    "%d-%m-%Y %I:%M:%S %p"
                ),
                "Student Name": student_name.strip(),
                "Study Hours": study_hours,
                "Attendance": attendance,
                "Previous Score": previous_score,
                "Assignment Score": assignment_score,
                "Predicted Marks": round(prediction, 2),
                "Performance Category": category
            }

            save_prediction_history(history_record)

            st.session_state["latest_prediction"] = {
                "student_name": student_name.strip(),
                "study_hours": study_hours,
                "attendance": attendance,
                "previous_score": previous_score,
                "assignment_score": assignment_score,
                "prediction": prediction,
                "category": category
            }

            st.success(
                "Prediction completed and history saved successfully!"
            )

    # DISPLAY LATEST PREDICTION

    if "latest_prediction" in st.session_state:

        result = st.session_state["latest_prediction"]

        student_name = result["student_name"]
        study_hours = result["study_hours"]
        attendance = result["attendance"]
        previous_score = result["previous_score"]
        assignment_score = result["assignment_score"]
        prediction = result["prediction"]
        category = result["category"]

        if prediction >= 85:

            category_color = "#16A34A"
            category_message = "Excellent performance! Keep it up!"
            category_icon = "🌟"

        elif prediction >= 70:

            category_color = "#2563EB"
            category_message = "Good performance! Continue your hard work."
            category_icon = "👍"

        elif prediction >= 50:

            category_color = "#D97706"
            category_message = "Average performance. More practice is recommended."
            category_icon = "📘"

        else:

            category_color = "#DC2626"
            category_message = "Additional study and guidance are recommended."
            category_icon = "⚠️"

        st.markdown("---")

        st.subheader("🎯 Student Prediction Result")

        st.markdown(
            f"""
<div class="result-card">
    <h3>Predicted Final Marks</h3>
    <h1 style="font-size:55px;">{prediction:.2f} / 100</h1>
    <p>Student: {student_name}</p>
</div>
""",
            unsafe_allow_html=True
        )

        st.markdown(
    f"""<div style="
        background-color: white;
        border-left: 7px solid {category_color};
        padding: 22px;
        border-radius: 12px;
        margin-top: 15px;
        margin-bottom: 20px;
    ">
    <h3 style="color: {category_color}; margin: 0;">
        {category_icon} {category}
    </h3>
    <p style="color: #52677D; margin-top: 12px;">
        {category_message}
    </p>
    </div>""",
    unsafe_allow_html=True
)

        st.subheader("📊 Performance Score")

        st.progress(
            int(round(prediction))
        )

        st.write(
            f"Predicted Score: {prediction:.2f}%"
        )

        st.markdown("---")

        st.subheader("👨‍🎓 Student Academic Details")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "📚 Daily Study Hours",
                f"{study_hours} Hours"
            )

            st.metric(
                "📅 Attendance",
                f"{attendance}%"
            )

        with col2:

            st.metric(
                "📝 Previous Score",
                f"{previous_score}/100"
            )

            st.metric(
                "📖 Assignment Score",
                f"{assignment_score}/100"
            )

        st.markdown("---")

        st.subheader("📈 Performance Visualization")

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.bar(
            ["Predicted Marks"],
            [prediction],
            width=0.45
        )

        ax.set_ylim(0, 100)
        ax.set_ylabel("Marks")
        ax.set_title("Predicted Student Academic Performance")
        ax.grid(axis="y", alpha=0.3)

        st.pyplot(fig)

        plt.close(fig)

        st.markdown("---")

        # PDF DOWNLOAD

        st.subheader("📄 Download Student Report")

        pdf_data = generate_pdf_report(
            student_name,
            study_hours,
            attendance,
            previous_score,
            assignment_score,
            prediction,
            category
        )

        st.download_button(
            label="📥 Download Prediction Report (PDF)",
            data=pdf_data,
            file_name=(
                f"{student_name.replace(' ', '_')}_Report.pdf"
            ),
            mime="application/pdf",
            use_container_width=True
        )


# =====================================================
# 17. PREDICTION HISTORY
# =====================================================

elif page == "Prediction History":

    st.markdown(
        '<p class="section-title">📚 Student Prediction History</p>',
        unsafe_allow_html=True
    )

    st.write(
        "View, search and download previously generated predictions."
    )

    if HISTORY_PATH.exists():

        history_data = pd.read_csv(HISTORY_PATH)

        if not history_data.empty:

            st.subheader("📊 History Overview")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Total Predictions",
                    len(history_data)
                )

            with col2:

                st.metric(
                    "Unique Students",
                    history_data["Student Name"].nunique()
                )

            with col3:

                st.metric(
                    "Average Predicted Marks",
                    f"{history_data['Predicted Marks'].mean():.2f}"
                )

            st.markdown("---")

            # SEARCH

            st.subheader("🔍 Search Student")

            search_name = st.text_input(
                "Enter Student Name",
                placeholder="Search by student name"
            )

            filtered_history = history_data.copy()

            if search_name.strip():

                filtered_history = filtered_history[
                    filtered_history["Student Name"]
                    .astype(str)
                    .str.contains(
                        search_name,
                        case=False,
                        na=False
                    )
                ]

            st.markdown("---")

            # HISTORY TABLE

            st.subheader("📋 Prediction Records")

            if not filtered_history.empty:

                st.dataframe(
                    filtered_history,
                    use_container_width=True,
                    hide_index=True
                )

                st.success(
                    f"{len(filtered_history)} records found."
                )

            else:

                st.warning(
                    "No matching student records found."
                )

            st.markdown("---")

            # DOWNLOAD FILTERED HISTORY

            st.subheader("📥 Download Prediction History")

            csv_data = filtered_history.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="📥 Download Prediction History (CSV)",
                data=csv_data,
                file_name="Student_Prediction_History.csv",
                mime="text/csv",
                use_container_width=True
            )

            # DOWNLOAD COMPLETE HISTORY

            all_csv_data = history_data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="📥 Download All Student Records",
                data=all_csv_data,
                file_name="All_Student_Prediction_History.csv",
                mime="text/csv",
                use_container_width=True
            )

        else:

            st.info(
                "No prediction records available."
            )

    else:

        st.info(
            "No prediction history available yet. "
            "Make your first prediction to create history."
        )


# =====================================================
# 18. DATASET UPLOAD
# =====================================================

elif page == "Dataset Upload":

    st.markdown(
        '<p class="section-title">📂 Upload Student Dataset</p>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a CSV dataset to validate it and retrain the model."
    )

    st.info(
        "Required columns: study_hours, attendance, "
        "previous_score, assignment_score, final_marks"
    )

    uploaded_file = st.file_uploader(
        "Choose Student CSV Dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_data = pd.read_csv(uploaded_file)

            st.subheader("📋 Uploaded Dataset Preview")

            st.dataframe(
                uploaded_data.head(10),
                use_container_width=True
            )

            valid, result = validate_dataset(
                uploaded_data
            )

            if not valid:

                st.error(result)

            else:

                cleaned_data = result

                st.success(
                    f"Dataset validated successfully! "
                    f"{len(cleaned_data)} records found."
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Total Records",
                        len(cleaned_data)
                    )

                with col2:

                    st.metric(
                        "Total Features",
                        len(FEATURE_COLUMNS)
                    )

                if st.button(
                    "🚀 Upload Dataset and Retrain Model",
                    use_container_width=True
                ):

                    try:

                        timestamp = datetime.now().strftime(
                            "%Y%m%d_%H%M%S"
                        )

                        backup_path = UPLOAD_DIR / (
                            f"student_data_{timestamp}.csv"
                        )

                        cleaned_data.to_csv(
                            backup_path,
                            index=False
                        )

                        # Train and evaluate

                        new_model, new_metrics = train_and_save_model(
                            cleaned_data
                        )

                        # Save active dataset

                        cleaned_data.to_csv(
                            ACTIVE_DATASET_PATH,
                            index=False
                        )

                        st.cache_data.clear()
                        st.cache_resource.clear()

                        st.success(
                            "Dataset uploaded and model retrained successfully!"
                        )

                        st.write(
                            f"MAE: {new_metrics['mae']:.2f}"
                        )

                        st.write(
                            f"R² Score: {new_metrics['r2']:.4f}"
                        )

                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Model training failed: {error}"
                        )

        except Exception as error:

            st.error(
                f"Unable to read CSV file: {error}"
            )


# =====================================================
# 19. ANALYTICS PAGE
# =====================================================

elif page == "Analytics":

    st.markdown(
        '<p class="section-title">📈 Student Performance Analytics</p>',
        unsafe_allow_html=True
    )

    st.write(
        "Analyze academic performance using different student parameters."
    )

    # PERFORMANCE STATISTICS

    st.subheader("🏆 Overall Performance Statistics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Total Students",
            len(data)
        )

    with col2:

        st.metric(
            "Average Marks",
            f"{data['final_marks'].mean():.2f}"
        )

    with col3:

        st.metric(
            "Highest Marks",
            f"{data['final_marks'].max():.2f}"
        )

    with col4:

        st.metric(
            "Lowest Marks",
            f"{data['final_marks'].min():.2f}"
        )

    # FOUR SCATTER GRAPHS

    graph_details = [
        (
            "📚 Study Hours vs Final Marks",
            "study_hours",
            "Daily Study Hours"
        ),
        (
            "📅 Attendance vs Final Marks",
            "attendance",
            "Attendance Percentage"
        ),
        (
            "📝 Previous Score vs Final Marks",
            "previous_score",
            "Previous Examination Score"
        ),
        (
            "📖 Assignment Score vs Final Marks",
            "assignment_score",
            "Assignment Score"
        )
    ]

    for title, column, xlabel in graph_details:

        st.markdown("---")

        st.subheader(title)

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.scatter(
            data[column],
            data["final_marks"],
            s=80,
            alpha=0.7
        )

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Final Marks")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        st.pyplot(fig)

        plt.close(fig)

    # MARKS DISTRIBUTION

    st.markdown("---")

    st.subheader("📊 Final Marks Distribution")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.hist(
        data["final_marks"],
        bins=10,
        edgecolor="black"
    )

    ax.set_xlabel("Final Marks")
    ax.set_ylabel("Number of Students")
    ax.set_title("Student Marks Distribution")
    ax.grid(axis="y", alpha=0.3)

    st.pyplot(fig)

    plt.close(fig)

    # PERFORMANCE CATEGORIES

    st.markdown("---")

    st.subheader("🎯 Performance Categories")

    categories = data["final_marks"].apply(
        get_category
    )

    category_counts = categories.value_counts()

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(
        category_counts.index,
        category_counts.values
    )

    ax.set_xlabel("Performance Category")
    ax.set_ylabel("Number of Students")
    ax.set_title("Student Performance Categories")
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=15)

    st.pyplot(fig)

    plt.close(fig)

    # CORRELATION HEATMAP

    st.markdown("---")

    st.subheader("🔥 Academic Factors Correlation")

    correlation = data[REQUIRED_COLUMNS].corr()

    fig, ax = plt.subplots(figsize=(8, 5))

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(
        range(len(correlation.columns))
    )

    ax.set_yticks(
        range(len(correlation.columns))
    )

    ax.set_xticklabels(
        correlation.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(
        correlation.columns
    )

    for i in range(len(correlation.columns)):

        for j in range(len(correlation.columns)):

            ax.text(
                j,
                i,
                f"{correlation.iloc[i, j]:.2f}",
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax
    )

    ax.set_title(
        "Academic Factors Correlation Heatmap"
    )

    st.pyplot(fig)

    plt.close(fig)

    st.success(
        "Analytics Dashboard Generated Successfully!"
    )


# =====================================================
# 20. MODEL PERFORMANCE PAGE
# =====================================================

elif page == "Model Performance":

    st.markdown(
        '<p class="section-title">🤖 Machine Learning Model Performance</p>',
        unsafe_allow_html=True
    )

    st.write(
        "Evaluate the prediction model using MAE and R² Score."
    )

    if metrics is not None:

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Mean Absolute Error (MAE)",
                f"{metrics['mae']:.2f}"
            )

        with col2:

            st.metric(
                "R² Score",
                f"{metrics['r2']:.4f}"
            )

        with col3:

            st.metric(
                "Dataset Records",
                metrics["total_records"]
            )

        st.markdown("---")

        st.subheader("📋 Model Evaluation Details")

        st.write(
            "**Algorithm:** Random Forest Regressor"
        )

        st.write(
            "**Number of Estimators:** 100"
        )

        st.write(
            "**Train-Test Split:** 80% Training / 20% Testing"
        )

        st.write(
            f"**Last Training Date:** {metrics['trained_on']}"
        )

    else:

        st.warning(
            "Model evaluation metrics are not available."
        )

    st.markdown("---")

    st.subheader("📖 Understanding Model Metrics")

    st.info(
        "MAE measures the average absolute difference "
        "between actual and predicted marks. Lower MAE is better."
    )

    st.info(
        "R² Score measures how well the model explains "
        "variation in the target values. A value closer to 1 "
        "generally indicates a better fit."
    )

    st.markdown("---")

    if st.button(
        "🔄 Evaluate Current Dataset and Retrain Model",
        use_container_width=True
    ):

        try:

            new_model, new_metrics = train_and_save_model(
                data
            )

            st.cache_resource.clear()

            st.success(
                "Model evaluation and retraining completed successfully!"
            )

            st.write(
                f"MAE: {new_metrics['mae']:.2f}"
            )

            st.write(
                f"R² Score: {new_metrics['r2']:.4f}"
            )

            st.rerun()

        except Exception as error:

            st.error(
                f"Model evaluation failed: {error}"
            )


# =====================================================
# 21. FOOTER
# =====================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#52677D;">

<h4>🎓 Student Performance Prediction System</h4>

<p>Developed using Python & Machine Learning</p>

<p>© 2026 All Rights Reserved</p>

</div>
""", unsafe_allow_html=True)