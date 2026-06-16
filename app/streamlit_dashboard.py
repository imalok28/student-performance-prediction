import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
from sqlalchemy import create_engine, text

# Page Configuration
st.set_page_config(
    page_title="AI Student Performance Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for premium dark/light mode integration
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        color: #1E3A8A;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 2rem;
    }
    .kpi-card {
        background-color: #F3F4F6;
        padding: 1.5rem;
        border-radius: 0.75rem;
        border-left: 5px solid #3B82F6;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);
    }
    .kpi-title {
        font-size: 0.875rem;
        color: #6B7280;
        text-transform: uppercase;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.8rem;
        color: #111827;
        font-weight: 700;
        margin-top: 0.25rem;
    }
    .risk-high {
        color: #DC2626;
        font-weight: 700;
    }
    .risk-medium {
        color: #D97706;
        font-weight: 700;
    }
    .risk-low {
        color: #059669;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

# Database Connection
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "database", "students.db")
engine = create_engine(f"sqlite:///{DB_PATH}")

API_URL = "http://localhost:8000"

# Helper function to check if API is available
def is_api_online():
    try:
        response = requests.get(f"{API_URL}/docs", timeout=1)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False

# Database Query Helpers
def get_all_students_df():
    try:
        with engine.connect() as conn:
            df = pd.read_sql("SELECT * FROM students", conn)
        return df
    except Exception as e:
        st.error(f"Error loading students: {e}")
        return pd.DataFrame()

# Navigation
st.sidebar.title("🎓 Student Predictor")
st.sidebar.markdown("### Navigation")
page = st.sidebar.radio("Go to", ["Overview", "Individual Student View", "At-Risk Students Table", "Upload & Predict"])

# API online indicator in sidebar
api_status = is_api_online()
if api_status:
    st.sidebar.success("● API Status: Online")
else:
    st.sidebar.warning("● API Status: Offline (Running in Local Fallback)")

# ----------------- OVERVIEW PAGE -----------------
if page == "Overview":
    st.markdown('<div class="main-header">Class-Wide Performance Overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Overview of current student metrics, grade distributions, and predictive insights.</div>', unsafe_allow_html=True)
    
    df = get_all_students_df()
    
    if df.empty:
        st.info("No student records found in the database. Please initialize data.")
    else:
        # Metrics Calculations
        total_students = len(df)
        avg_grade = df["final_grade"].mean() if "final_grade" in df.columns else 0.0
        
        # Calculate risk distributions
        # Fallback to category if predicted fields not filled yet
        risk_col = "risk_level" if "risk_level" in df.columns and df["risk_level"].notna().any() else None
        
        if risk_col:
            high_risk_count = len(df[df[risk_col] == "High"])
            med_risk_count = len(df[df[risk_col] == "Medium"])
        else:
            high_risk_count = len(df[df["grade_category"].isin(["At-Risk", "Fail"])])
            med_risk_count = len(df[df["grade_category"] == "Average"])
            
        at_risk_pct = (high_risk_count / total_students) * 100
        
        # KPI Layout
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="kpi-card" style="border-left-color: #3B82F6;">
                <div class="kpi-title">Total Enrolled</div>
                <div class="kpi-value">{total_students}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            st.markdown(f"""
            <div class="kpi-card" style="border-left-color: #10B981;">
                <div class="kpi-title">Average Class Grade</div>
                <div class="kpi-value">{avg_grade:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col3:
            st.markdown(f"""
            <div class="kpi-card" style="border-left-color: #EF4444;">
                <div class="kpi-title">High Risk Students</div>
                <div class="kpi-value">{high_risk_count}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col4:
            st.markdown(f"""
            <div class="kpi-card" style="border-left-color: #F59E0B;">
                <div class="kpi-title">Early At-Risk %</div>
                <div class="kpi-value">{at_risk_pct:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br><br>", unsafe_allow_html=True)
        
        # Visualizations
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            # Distribution of Grade Categories
            st.subheader("Grade Categories Distribution")
            cat_counts = df["grade_category"].value_counts().reset_index()
            cat_counts.columns = ["Grade Category", "Count"]
            
            fig_cat = px.bar(
                cat_counts, 
                x="Grade Category", 
                y="Count", 
                color="Grade Category",
                color_discrete_map={
                    "Excellent": "#10B981",
                    "Good": "#6EE7B7",
                    "Average": "#FCD34D",
                    "At-Risk": "#F59E0B",
                    "Fail": "#EF4444"
                },
                category_orders={"Grade Category": ["Excellent", "Good", "Average", "At-Risk", "Fail"]}
            )
            fig_cat.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig_cat, use_container_width=True)
            
        with chart_col2:
            st.subheader("Attendance vs Final Grade")
            # Highlight Risk levels in the scatter
            color_col = "risk_level" if risk_col else "grade_category"
            fig_scatter = px.scatter(
                df, 
                x="attendance_percentage", 
                y="final_grade", 
                color=color_col,
                hover_data=["student_id", "name", "study_hours_per_week"],
                color_discrete_map={
                    "High": "#EF4444", "Medium": "#F59E0B", "Low": "#10B981",
                    "Excellent": "#10B981", "Good": "#3B82F6", "Average": "#F59E0B", "At-Risk": "#F97316", "Fail": "#EF4444"
                },
                labels={"attendance_percentage": "Attendance (%)", "final_grade": "Final Grade"}
            )
            fig_scatter.update_layout(margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig_scatter, use_container_width=True)
            
        # Second Row of Charts
        chart_col3, chart_col4 = st.columns(2)
        
        with chart_col3:
            st.subheader("Study Hours vs Final Grade")
            fig_study = px.scatter(
                df,
                x="study_hours_per_week",
                y="final_grade",
                color=color_col,
                trendline="ols",
                color_discrete_map={
                    "High": "#EF4444", "Medium": "#F59E0B", "Low": "#10B981",
                    "Excellent": "#10B981", "Good": "#3B82F6", "Average": "#F59E0B", "At-Risk": "#F97316", "Fail": "#EF4444"
                },
                labels={"study_hours_per_week": "Study Hours/Week", "final_grade": "Final Grade"}
            )
            fig_study.update_layout(margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig_study, use_container_width=True)
            
        with chart_col4:
            st.subheader("Numeric Grade Distribution")
            fig_hist = px.histogram(
                df, 
                x="final_grade", 
                nbins=30, 
                color_discrete_sequence=["#3B82F6"],
                marginal="box",
                labels={"final_grade": "Final Grade"}
            )
            fig_hist.update_layout(margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig_hist, use_container_width=True)


# ----------------- INDIVIDUAL STUDENT VIEW PAGE -----------------
elif page == "Individual Student View":
    st.markdown('<div class="main-header">Individual Student Profile & Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Search for a student to view their metrics, prediction indices, and early warnings.</div>', unsafe_allow_html=True)
    
    df = get_all_students_df()
    
    if df.empty:
        st.info("No student records found in the database. Please initialize data.")
    else:
        # Search panel
        search_col1, search_col2 = st.columns([1, 2])
        
        with search_col1:
            student_ids = df["student_id"].tolist()
            selected_id = st.selectbox("Select Student ID", [""] + student_ids)
            
        with search_col2:
            student_names = df["name"].tolist()
            selected_name = st.selectbox("Search by Student Name (Alternative)", [""] + student_names)
            
        # Determine student search criteria
        student_record = None
        if selected_id:
            student_record = df[df["student_id"] == selected_id].iloc[0]
        elif selected_name:
            student_record = df[df["name"] == selected_name].iloc[0]
            
        if student_record is not None:
            st.markdown("<br><hr>", unsafe_allow_html=True)
            
            # Profile columns
            p_col1, p_col2 = st.columns([1, 1])
            
            with p_col1:
                st.subheader(f"Profile: {student_record['name']} ({student_record['student_id']})")
                
                # Student Details Table
                profile_details = {
                    "Metric": [
                        "Previous GPA", "Parental Education Level", "Extracurricular Activities",
                        "Weekly Study Hours", "Class Participation Score", "Attendance Percentage"
                    ],
                    "Value": [
                        student_record['previous_gpa'],
                        student_record['parental_education_level'],
                        student_record['extracurricular_activities'],
                        f"{student_record['study_hours_per_week']} hrs",
                        f"{student_record['participation_score']}%",
                        f"{student_record['attendance_percentage']}%"
                    ]
                }
                st.table(pd.DataFrame(profile_details))
                
            with p_col2:
                st.subheader("Model Predictions & Risk Status")
                
                # Retrieve or predict risk status
                risk_lvl = student_record.get("risk_level", "Unknown")
                pred_grade = student_record.get("predicted_grade", np.nan)
                pred_cat = student_record.get("predicted_category", "Unknown")
                factors = student_record.get("risk_factors", "No major risk factors detected")
                
                # If database hasn't populated predictions, trigger locally or via API
                if pd.isna(pred_grade) or risk_lvl == "Unknown":
                    # Make prediction payload
                    payload = {
                        "student_id": student_record["student_id"],
                        "name": student_record["name"],
                        "attendance_percentage": float(student_record["attendance_percentage"]),
                        "assignment_scores": float(student_record["assignment_scores"]),
                        "quiz_scores": float(student_record["quiz_scores"]),
                        "midterm_score": float(student_record["midterm_score"]),
                        "study_hours_per_week": float(student_record["study_hours_per_week"]),
                        "participation_score": float(student_record["participation_score"]),
                        "previous_gpa": float(student_record["previous_gpa"]),
                        "parental_education_level": student_record["parental_education_level"],
                        "extracurricular_activities": student_record["extracurricular_activities"]
                    }
                    
                    if api_status:
                        try:
                            res = requests.post(f"{API_URL}/risk-assessment", json=payload)
                            if res.status_code == 200:
                                result = res.json()
                                risk_lvl = result["risk_level"]
                                pred_grade = result["predicted_grade"]
                                pred_cat = result["predicted_category"]
                                factors = result["explanation"]
                        except Exception:
                            pass
                            
                    # Local fallback if API didn't work
                    if pd.isna(pred_grade) or risk_lvl == "Unknown":
                        from src.early_warning import ews
                        result = ews.assess_student_risk(payload)
                        risk_lvl = result["risk_level"]
                        pred_grade = result["predicted_grade"]
                        pred_cat = result["predicted_category"]
                        factors = result["explanation"]
                        
                # Render Gauge Chart for predicted final grade
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=pred_grade,
                    delta={'reference': student_record.get('final_grade', 70.0), 'position': "top", 'relative': False, 'valueformat': '.1f'},
                    title={'text': "Predicted Final Grade vs Actual", 'font': {'size': 16}},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#3B82F6"},
                        'steps': [
                            {'range': [0, 45], 'color': "#EF4444"},
                            {'range': [45, 60], 'color': "#F59E0B"},
                            {'range': [60, 78], 'color': "#FCD34D"},
                            {'range': [78, 90], 'color': "#A7F3D0"},
                            {'range': [90, 100], 'color': "#10B981"}
                        ]
                    }
                ))
                fig_gauge.update_layout(height=250, margin=dict(t=50, b=10, l=10, r=10))
                st.plotly_chart(fig_gauge, use_container_width=True)
                
                # Show Risk Level
                if risk_lvl == "High":
                    st.markdown(f"**Risk Level:** <span class='risk-high'>HIGH RISK</span>", unsafe_allow_html=True)
                elif risk_lvl == "Medium":
                    st.markdown(f"**Risk Level:** <span class='risk-medium'>MEDIUM RISK</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"**Risk Level:** <span class='risk-low'>LOW RISK</span>", unsafe_allow_html=True)
                    
                st.markdown(f"**Predicted Category:** `{pred_cat}`")
                st.markdown(f"**Actual Category:** `{student_record['grade_category']}`")
                
                # Warnings / Risk Factors Card
                st.markdown(f"""
                <div style="background-color: #FEF2F2; border: 1px solid #FCA5A5; border-radius: 0.5rem; padding: 1rem; margin-top: 1rem;">
                    <strong style="color: #991B1B;">⚠️ Contributing Risk Factors:</strong>
                    <div style="color: #7F1D1D; margin-top: 0.5rem; font-size: 0.95rem;">{factors}</div>
                </div>
                """, unsafe_allow_html=True)
                
            # Radar/Spider Chart for Student Performance
            st.markdown("<br><hr>", unsafe_allow_html=True)
            st.subheader("Performance Trend vs Class Average")
            
            numeric_metrics = ["attendance_percentage", "assignment_scores", "quiz_scores", "midterm_score", "participation_score"]
            student_metrics = [student_record[m] for m in numeric_metrics]
            class_averages = [df[m].mean() for m in numeric_metrics]
            
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=student_metrics,
                theta=[m.replace('_', ' ').title() for m in numeric_metrics],
                fill='toself',
                name=student_record['name'],
                line_color='#3B82F6'
            ))
            fig_radar.add_trace(go.Scatterpolar(
                r=class_averages,
                theta=[m.replace('_', ' ').title() for m in numeric_metrics],
                fill='toself',
                name='Class Average',
                line_color='#9CA3AF',
                opacity=0.6
            ))
            
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 100]
                    )
                ),
                showlegend=True,
                margin=dict(t=30, b=10, l=10, r=10)
            )
            st.plotly_chart(fig_radar, use_container_width=True)


# ----------------- AT-RISK STUDENTS TABLE PAGE -----------------
elif page == "At-Risk Students Table":
    st.markdown('<div class="main-header">At-Risk Students Intervention Panel</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">List of flagged students requiring academic intervention, sorted by severity.</div>', unsafe_allow_html=True)
    
    # Try fetching at-risk students from API, fallback to DB
    at_risk_df = pd.DataFrame()
    
    if api_status:
        try:
            res = requests.get(f"{API_URL}/students/at-risk")
            if res.status_code == 200:
                at_risk_df = pd.DataFrame(res.json())
        except Exception:
            pass
            
    if at_risk_df.empty:
        # DB query fallback
        try:
            with engine.connect() as conn:
                # Query students with high/medium predicted risk, or actual at-risk/fail categories
                query = """
                    SELECT student_id, name, attendance_percentage, assignment_scores, 
                           midterm_score, study_hours_per_week, final_grade, 
                           grade_category, predicted_grade, predicted_category, 
                           risk_level, risk_factors 
                    FROM students
                    WHERE risk_level = 'High'
                       OR predicted_category IN ('At-Risk', 'Fail')
                       OR grade_category IN ('At-Risk', 'Fail')
                """
                at_risk_df = pd.read_sql(query, conn)
        except Exception as e:
            st.error(f"Error loading at-risk students: {e}")
            
    if at_risk_df.empty:
        st.info("No at-risk students flagged. Great job!")
    else:
        # Rename risk_factors for display
        if "risk_factors" in at_risk_df.columns:
            at_risk_df = at_risk_df.rename(columns={"risk_factors": "Key Risk Factors"})
        elif "explanation" in at_risk_df.columns:
            at_risk_df = at_risk_df.rename(columns={"explanation": "Key Risk Factors"})
            
        # Clean columns to display nicely
        display_cols = [
            "student_id", "name", "attendance_percentage", "assignment_scores", 
            "midterm_score", "study_hours_per_week", "predicted_grade", 
            "risk_level", "Key Risk Factors"
        ]
        available_cols = [c for c in display_cols if c in at_risk_df.columns]
        
        # Format df
        styled_df = at_risk_df[available_cols].copy()
        
        # Filtering controls
        st.markdown("### Filter Students")
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            risk_filter = st.multiselect("Risk Level", options=["High", "Medium", "Low"], default=["High", "Medium"])
        with f_col2:
            search_query = st.text_input("Search Student by Name or ID")
            
        # Apply filters
        if "risk_level" in styled_df.columns and risk_filter:
            styled_df = styled_df[styled_df["risk_level"].isin(risk_filter)]
            
        if search_query:
            styled_df = styled_df[
                styled_df["name"].str.contains(search_query, case=False) |
                styled_df["student_id"].str.contains(search_query, case=False)
            ]
            
        # Display the table
        st.markdown(f"Showing **{len(styled_df)}** records matching filters.")
        
        # Style predictions and risk levels visually
        def color_risk(val):
            if val == "High":
                return 'background-color: #FEE2E2; color: #991B1B; font-weight: bold;'
            elif val == "Medium":
                return 'background-color: #FEF3C7; color: #92400E; font-weight: bold;'
            elif val == "Low":
                return 'background-color: #D1FAE5; color: #065F46;'
            return ''
            
        # Streamlit Dataframe display with formatting
        st.dataframe(
            styled_df.style.applymap(color_risk, subset=["risk_level"] if "risk_level" in styled_df.columns else []),
            use_container_width=True,
            height=500
        )
        
        # Quick summary alert
        high_count = len(styled_df[styled_df["risk_level"] == "High"])
        if high_count > 0:
            st.error(f"🚨 **Urgent Attention Required:** {high_count} student(s) are at **High Risk** of failing or dropping out. Please initiate contact or counseling.")


# ----------------- UPLOAD & PREDICT PAGE -----------------
elif page == "Upload & Predict":
    st.markdown('<div class="main-header">Batch Predictions & Upload</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload a CSV file containing new student records to calculate predicted grades and risk profiles.</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ### Expected CSV Format
    Make sure your uploaded file contains the following column names:
    `student_id`, `name`, `attendance_percentage`, `assignment_scores`, `quiz_scores`, `midterm_score`, `study_hours_per_week`, `participation_score`, `previous_gpa`, `extracurricular_activities`, `parental_education_level`
    """)
    
    # Download sample template
    sample_df = pd.DataFrame([{
        "student_id": "STU9999",
        "name": "Jane Doe",
        "attendance_percentage": 78.5,
        "assignment_scores": 65.0,
        "quiz_scores": 62.5,
        "midterm_score": 58.0,
        "study_hours_per_week": 8.0,
        "participation_score": 60.0,
        "previous_gpa": 2.8,
        "extracurricular_activities": "Yes",
        "parental_education_level": "Bachelor"
    }])
    
    csv_template = sample_df.to_csv(index=False)
    st.download_button(
        label="Download CSV Template",
        data=csv_template,
        file_name="student_predictions_template.csv",
        mime="text/csv"
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    
    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            st.success("File uploaded successfully! Running predictions...")
            
            # Run predictions
            results = []
            
            # Check if API is available for predictions
            if api_status:
                for _, row in input_df.iterrows():
                    payload = row.to_dict()
                    try:
                        res = requests.post(f"{API_URL}/risk-assessment", json=payload)
                        if res.status_code == 200:
                            results.append(res.json())
                        else:
                            # Fallback if specific row fails
                            st.warning(f"Row {row['student_id']} API call failed, falling back to local module.")
                            from src.early_warning import ews
                            results.append(ews.assess_student_risk(payload))
                    except Exception:
                        from src.early_warning import ews
                        results.append(ews.assess_student_risk(payload))
            else:
                # Local fallback
                from src.early_warning import ews
                for _, row in input_df.iterrows():
                    payload = row.to_dict()
                    results.append(ews.assess_student_risk(payload))
                    
            # Build output dataframe
            pred_df = pd.DataFrame(results)
            
            # Merge predictions with original columns
            output_df = pd.merge(input_df, pred_df, on=["student_id", "name"])
            
            # Display results
            st.subheader("Predictions Output Preview")
            st.dataframe(output_df, use_container_width=True)
            
            # Option to download results
            csv_output = output_df.to_csv(index=False)
            st.download_button(
                label="Download Predictions CSV",
                data=csv_output,
                file_name="student_predictions_output.csv",
                mime="text/csv"
            )
            
            # Save predictions to database
            save_to_db = st.button("Save Uploaded Student Records & Predictions to Database")
            if save_to_db:
                with engine.connect() as conn:
                    # Write to database (students table)
                    # We map column headers and append records
                    # Using SQL transaction
                    for _, row in output_df.iterrows():
                        # Check if exists
                        exists = conn.execute(text("SELECT 1 FROM students WHERE student_id = :sid"), {"sid": row["student_id"]}).scalar()
                        if exists:
                            # Update
                            update_query = text("""
                                UPDATE students 
                                SET attendance_percentage = :att, assignment_scores = :ass, quiz_scores = :quiz,
                                    midterm_score = :mid, study_hours_per_week = :hrs, participation_score = :part,
                                    previous_gpa = :gpa, extracurricular_activities = :extra, parental_education_level = :parent_edu,
                                    predicted_grade = :pred_g, predicted_category = :pred_c, risk_level = :risk_l, risk_factors = :factors
                                WHERE student_id = :sid
                            """)
                            conn.execute(update_query, {
                                "att": row["attendance_percentage"], "ass": row["assignment_scores"], "quiz": row["quiz_scores"],
                                "mid": row["midterm_score"], "hrs": row["study_hours_per_week"], "part": row["participation_score"],
                                "gpa": row["previous_gpa"], "extra": row["extracurricular_activities"], "parent_edu": row["parental_education_level"],
                                "pred_g": row["predicted_grade"], "pred_c": row["predicted_category"], "risk_l": row["risk_level"],
                                "factors": row["explanation"], "sid": row["student_id"]
                            })
                        else:
                            # Insert
                            insert_query = text("""
                                INSERT INTO students (student_id, name, attendance_percentage, assignment_scores, quiz_scores,
                                                      midterm_score, study_hours_per_week, participation_score, previous_gpa,
                                                      extracurricular_activities, parental_education_level, predicted_grade,
                                                      predicted_category, risk_level, risk_factors)
                                VALUES (:sid, :name, :att, :ass, :quiz, :mid, :hrs, :part, :gpa, :extra, :parent_edu, :pred_g, :pred_c, :risk_l, :factors)
                            """)
                            conn.execute(insert_query, {
                                "sid": row["student_id"], "name": row["name"], "att": row["attendance_percentage"],
                                "ass": row["assignment_scores"], "quiz": row["quiz_scores"], "mid": row["midterm_score"],
                                "hrs": row["study_hours_per_week"], "part": row["participation_score"], "gpa": row["previous_gpa"],
                                "extra": row["extracurricular_activities"], "parent_edu": row["parental_education_level"],
                                "pred_g": row["predicted_grade"], "pred_c": row["predicted_category"], "risk_l": row["risk_level"],
                                "factors": row["explanation"]
                            })
                    conn.commit()
                st.success("Successfully saved all records and prediction values to the database!")
                
        except Exception as e:
            st.error(f"Error parsing uploaded file or running predictions: {e}")
            st.exception(e)
# streamlit run app/streamlit_dashboard.py