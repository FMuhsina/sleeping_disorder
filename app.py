# app.py - FULLY FIXED VERSION (All text visible)
"""
Sleep Disorder Prediction System
A production-ready machine learning application for predicting sleep disorders
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('keras').setLevel(logging.ERROR)

# Import predictor
from src.predictor import SleepDisorderPredictor

# PDF Generation
try:
    from fpdf import FPDF
    PDF_AVAILABLE = True
except:
    PDF_AVAILABLE = False

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Sleep Disorder Prediction System",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
if 'current_page' not in st.session_state:
    st.session_state.current_page = "🏠 Home"

# ============================================================================
# SIMPLE CSS (Minimal - avoid text visibility issues)
# ============================================================================
st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        color: #667eea;
        padding: 1rem 0;
    }
    
    .sub-header {
        font-size: 1.1rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    
    .result-container {
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        margin: 20px 0;
    }
    
    .result-healthy {
        background-color: #d4edda;
        border: 2px solid #28a745;
    }
    
    .result-insomnia {
        background-color: #fff3cd;
        border: 2px solid #ffc107;
    }
    
    .result-apnea {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# INITIALIZE PREDICTOR
# ============================================================================
@st.cache_resource
def get_predictor():
    """Initialize and cache the predictor."""
    predictor = SleepDisorderPredictor(models_path='models/')
    return predictor


# ============================================================================
# PDF REPORT GENERATOR
# ============================================================================
def generate_pdf_report(result: dict) -> bytes:
    """Generate a comprehensive PDF report."""
    if not PDF_AVAILABLE:
        return None
    
    pdf = FPDF()
    pdf.add_page()
    
    # Header
    pdf.set_font('Arial', 'B', 24)
    pdf.set_text_color(102, 126, 234)
    pdf.cell(0, 15, 'Sleep Health Assessment Report', 0, 1, 'C')
    
    pdf.set_font('Arial', '', 11)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}", 0, 1, 'C')
    pdf.ln(10)
    
    # Patient Information
    pdf.set_font('Arial', 'B', 14)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(0, 10, 'Patient Information', 0, 1, 'L')
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(5)
    
    user_data = result['user_data']
    pdf.set_font('Arial', '', 11)
    pdf.set_text_color(70, 70, 70)
    
    pdf.cell(0, 8, f"Gender: {user_data.get('Gender', 'N/A')}", 0, 1)
    pdf.cell(0, 8, f"Age: {user_data.get('Age', 'N/A')} years", 0, 1)
    pdf.cell(0, 8, f"Occupation: {user_data.get('Occupation', 'N/A')}", 0, 1)
    pdf.cell(0, 8, f"BMI Category: {user_data.get('BMI Category', 'N/A')}", 0, 1)
    
    pdf.ln(10)
    
    # Health Metrics
    pdf.set_font('Arial', 'B', 14)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(0, 10, 'Health Metrics', 0, 1, 'L')
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(5)
    
    pdf.set_font('Arial', '', 11)
    pdf.set_text_color(70, 70, 70)
    
    pdf.cell(0, 8, f"Sleep Duration: {user_data.get('Sleep Duration', 'N/A')} hours", 0, 1)
    pdf.cell(0, 8, f"Sleep Quality: {user_data.get('Quality of Sleep', 'N/A')}/10", 0, 1)
    pdf.cell(0, 8, f"Physical Activity: {user_data.get('Physical Activity Level', 'N/A')} min/day", 0, 1)
    pdf.cell(0, 8, f"Stress Level: {user_data.get('Stress Level', 'N/A')}/10", 0, 1)
    pdf.cell(0, 8, f"Blood Pressure: {user_data.get('Blood Pressure', 'N/A')} mmHg", 0, 1)
    pdf.cell(0, 8, f"Heart Rate: {user_data.get('Heart Rate', 'N/A')} bpm", 0, 1)
    pdf.cell(0, 8, f"Daily Steps: {user_data.get('Daily Steps', 'N/A')}", 0, 1)
    
    pdf.ln(10)
    
    # Prediction Result
    prediction = result['prediction']
    class_info = result['class_info']
    
    pdf.set_font('Arial', 'B', 14)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(0, 10, 'Assessment Result', 0, 1, 'L')
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(5)
    
    if prediction['class_name'] == 'No Disorder':
        pdf.set_text_color(40, 167, 69)
    elif prediction['class_name'] == 'Insomnia':
        pdf.set_text_color(255, 193, 7)
    else:
        pdf.set_text_color(220, 53, 69)
    
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, f"Prediction: {prediction['class_name']}", 0, 1, 'L')
    
    pdf.set_text_color(70, 70, 70)
    pdf.set_font('Arial', '', 11)
    pdf.cell(0, 8, f"Confidence: {prediction['confidence']*100:.1f}%", 0, 1)
    pdf.cell(0, 8, f"Severity: {class_info['severity']}", 0, 1)
    
    pdf.ln(10)
    
    # Recommendations
    pdf.set_font('Arial', 'B', 14)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(0, 10, 'Recommendations', 0, 1, 'L')
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(5)
    
    pdf.set_font('Arial', '', 10)
    pdf.set_text_color(70, 70, 70)
    
    for i, rec in enumerate(class_info['recommendations'][:8], 1):
        pdf.multi_cell(0, 6, f"{i}. {rec}")
        pdf.ln(2)
    
    # Disclaimer
    pdf.ln(10)
    pdf.set_font('Arial', 'I', 9)
    pdf.set_text_color(120, 120, 120)
    pdf.multi_cell(0, 5, 
        "DISCLAIMER: This report is generated by an AI-based prediction system for "
        "informational purposes only. It should not replace professional medical advice.")
    
    return pdf.output(dest='S').encode('latin-1')


# ============================================================================
# MAIN APPLICATION
# ============================================================================
def main():
    # Initialize predictor
    predictor = get_predictor()
    
    # Load models on first access (lazy loading)
    if not predictor.is_loaded:
        with st.spinner("⏳ Loading AI models for the first time... This may take 20-30 seconds"):
            predictor.load_models()
        
        if not predictor.is_loaded:
            st.error(f"⚠️ Failed to load models: {predictor.load_error}")
            st.info("Please run the training script first:")
            st.code("python train_models_fast.py", language="bash")
            return
    
    # Sidebar Navigation
    with st.sidebar:
        st.title("🌙 Sleep Health")
        st.caption("AI-Powered Analysis")
        st.markdown("---")
        
        pages = ["🏠 Home", "🔮 Get Prediction", "📊 My Results", "📈 Model Info", "❓ Help"]
        
        current_index = pages.index(st.session_state.current_page) if st.session_state.current_page in pages else 0
        
        selected_page = st.radio(
            "Navigation",
            pages,
            index=current_index,
            label_visibility="collapsed"
        )
        
        if selected_page != st.session_state.current_page:
            st.session_state.current_page = selected_page
            st.rerun()
        
        st.markdown("---")
        st.success(f"✅ {predictor.get_model_count()} Models Ready")
        st.markdown("---")
        st.caption("Master's Project")
        st.caption("ML in Healthcare")
    
    page = st.session_state.current_page
    
    # =========================================================================
    # HOME PAGE
    # =========================================================================
    if page == "🏠 Home":
        st.markdown('<h1 class="main-header">🌙 Sleep Disorder Prediction System</h1>', 
                    unsafe_allow_html=True)
        st.markdown('<p class="sub-header">Advanced AI-Powered Analysis for Early Detection of Sleep Disorders</p>', 
                    unsafe_allow_html=True)
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("AI Models", "8+")
        col2.metric("Accuracy", "94%+")
        col3.metric("Disorders", "3 Types")
        col4.metric("Predictions", "Real-time")
        
        st.markdown("---")
        
        # Two columns
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 How It Works")
            st.markdown("""
            **Follow these simple steps to get your sleep health assessment:**
            
            1. **📝 Enter Your Data**  
               Fill in your personal health information including sleep patterns, 
               lifestyle habits, and vital signs.
            
            2. **🤖 AI Analysis**  
               Our advanced machine learning models analyze your data using 
               8 different algorithms for accurate predictions.
            
            3. **📊 Get Results**  
               Receive instant prediction results with confidence scores 
               and detailed probability breakdown.
            
            4. **⚠️ Risk Assessment**  
               View personalized risk factor analysis based on your health inputs.
            
            5. **💡 Recommendations**  
               Get tailored health recommendations and lifestyle improvement tips.
            
            6. **📥 Download Report**  
               Save your detailed assessment report as PDF for your records.
            """)
        
        with col2:
            st.subheader("📋 Sleep Disorders We Detect")
            
            st.success("""
            **😊 No Disorder**  
            Healthy sleep patterns with no identified issues.  
            Continue maintaining your good sleep habits!
            """)
            
            st.warning("""
            **😫 Insomnia**  
            Difficulty falling asleep or staying asleep.  
            Affects daily functioning, energy levels, and mood.
            """)
            
            st.error("""
            **😰 Sleep Apnea**  
            Breathing repeatedly stops during sleep.  
            Requires medical attention and proper treatment.
            """)
        
        st.markdown("---")
        
        # Technologies
        st.subheader("🛠️ Technologies & Algorithms Used")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.info("""
            **Machine Learning**
            - K-Nearest Neighbors
            - Support Vector Machine
            - Decision Tree
            """)
        
        with col2:
            st.info("""
            **Ensemble Methods**
            - Random Forest
            - Gradient Boosting
            - Voting Classifier
            """)
        
        with col3:
            st.info("""
            **Deep Learning**
            - Neural Networks
            - Multi-layer Perceptron
            - Dropout Regularization
            """)
        
        with col4:
            st.info("""
            **Optimization**
            - Genetic Algorithm
            - Hyperparameter Tuning
            - Cross-Validation
            """)
        
        st.markdown("---")
        
        # CTA
        st.subheader("🚀 Ready to Get Started?")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🔮 Start Your Sleep Assessment Now", type="primary", use_container_width=True):
                st.session_state.current_page = "🔮 Get Prediction"
                st.rerun()
        
        st.info("💡 **Tip:** For accurate results, please provide truthful information about your typical sleep patterns over the past 2-4 weeks.")
    
    # =========================================================================
    # PREDICTION PAGE
    # =========================================================================
    elif page == "🔮 Get Prediction":
        st.markdown('<h1 class="main-header">🔮 Sleep Health Assessment</h1>', 
                    unsafe_allow_html=True)
        st.markdown('<p class="sub-header">Enter your information for a personalized sleep health analysis</p>', 
                    unsafe_allow_html=True)
        
        with st.form("prediction_form"):
            
            # Personal Information
            st.subheader("👤 Personal Information")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                gender = st.selectbox("Gender *", ["Male", "Female"])
            with col2:
                age = st.number_input("Age (years) *", 18, 100, 35)
            with col3:
                occupation = st.selectbox("Occupation *", [
                    "Software Engineer", "Doctor", "Teacher", "Nurse",
                    "Engineer", "Lawyer", "Accountant", "Salesperson",
                    "Scientist", "Manager", "Student", "Retired", "Other"
                ])
            
            st.markdown("---")
            
            # Sleep Information
            st.subheader("😴 Sleep Information")
            col1, col2 = st.columns(2)
            
            with col1:
                sleep_duration = st.slider("Sleep Duration (hours) *", 3.0, 12.0, 7.0, 0.5)
                if sleep_duration < 6:
                    st.warning("⚠️ Below recommended (7-9 hours)")
                elif sleep_duration > 9:
                    st.info("ℹ️ Above average duration")
                else:
                    st.success("✅ Healthy range")
            
            with col2:
                quality_sleep = st.slider("Sleep Quality (1-10) *", 1, 10, 7)
                quality_text = ["Very Poor", "Poor", "Below Avg", "Fair", "Average", 
                               "Above Avg", "Good", "Very Good", "Excellent", "Perfect"]
                st.info(f"Rating: {quality_text[quality_sleep-1]}")
            
            st.markdown("---")
            
            # Lifestyle
            st.subheader("💪 Lifestyle Information")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                physical_activity = st.slider("Physical Activity (min/day) *", 0, 180, 45, 5)
                if physical_activity < 30:
                    st.warning("⚠️ Below recommended")
                else:
                    st.success("✅ Active lifestyle")
            
            with col2:
                stress_level = st.slider("Stress Level (1-10) *", 1, 10, 5)
                if stress_level >= 7:
                    st.warning("⚠️ High stress")
                elif stress_level <= 3:
                    st.success("✅ Low stress")
            
            with col3:
                bmi_category = st.selectbox("BMI Category *", 
                    ["Normal", "Normal Weight", "Overweight", "Obese"])
            
            daily_steps = st.number_input("Daily Steps *", 0, 30000, 6000, 500)
            
            st.markdown("---")
            
            # Health Metrics
            st.subheader("❤️ Health Metrics")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                bp_systolic = st.number_input("BP Systolic (mmHg) *", 80, 200, 120)
            with col2:
                bp_diastolic = st.number_input("BP Diastolic (mmHg) *", 50, 130, 80)
            with col3:
                heart_rate = st.number_input("Heart Rate (bpm) *", 40, 150, 72)
            
            if bp_systolic >= 140 or bp_diastolic >= 90:
                st.warning("⚠️ Blood pressure appears elevated")
            
            st.markdown("---")
            
            # Model Selection
            st.subheader("🤖 Prediction Settings")
            col1, col2 = st.columns([3, 1])
            
            with col1:
                available_models = predictor.get_available_models()
                default_idx = available_models.index('Random Forest') if 'Random Forest' in available_models else 0
                selected_model = st.selectbox("Select AI Model", available_models, index=default_idx)
            
            with col2:
                use_ensemble = st.checkbox("Use All Models", False)
            
            st.markdown("")
            submitted = st.form_submit_button("🔮 Analyze My Sleep Health", type="primary", use_container_width=True)
        
        # =====================================================================
        # PROCESS AND DISPLAY RESULTS - FIXED VERSION
        # =====================================================================
        if submitted:
            user_data = {
                'Gender': gender,
                'Age': age,
                'Occupation': occupation,
                'Sleep Duration': sleep_duration,
                'Quality of Sleep': quality_sleep,
                'Physical Activity Level': physical_activity,
                'Stress Level': stress_level,
                'BMI Category': bmi_category,
                'Blood Pressure': f"{bp_systolic}/{bp_diastolic}",
                'Heart Rate': heart_rate,
                'Daily Steps': daily_steps
            }
            
            # Progress
            progress = st.progress(0, text="Analyzing your data...")
            import time
            for i in range(100):
                time.sleep(0.01)
                progress.progress(i + 1, text="Analyzing your data...")
            
            result = predictor.generate_prediction_result(
                user_data=user_data,
                model_name=selected_model,
                use_ensemble=use_ensemble
            )
            
            predictor.save_prediction(result)
            progress.empty()
            
            st.success("✅ Analysis Complete!")
            st.markdown("---")
            
            # =================================================================
            # RESULTS DISPLAY - USING NATIVE STREAMLIT COMPONENTS
            # =================================================================
            
            st.header("📋 Your Sleep Health Assessment Results")
            
            prediction = result['prediction']
            class_info = result['class_info']
            risk = result['risk_assessment']
            
            # Main Prediction Result
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader(f"{class_info['icon']} Prediction Result")
                
                if prediction['class_name'] == 'No Disorder':
                    st.success(f"""
                    ### ✅ {prediction['class_name']}
                    
                    **{class_info['description']}**
                    
                    - **Confidence:** {prediction['confidence']*100:.1f}%
                    - **Severity Level:** {class_info['severity']}
                    - **Model Used:** {result['model_used']}
                    """)
                elif prediction['class_name'] == 'Insomnia':
                    st.warning(f"""
                    ### ⚠️ {prediction['class_name']}
                    
                    **{class_info['description']}**
                    
                    - **Confidence:** {prediction['confidence']*100:.1f}%
                    - **Severity Level:** {class_info['severity']}
                    - **Model Used:** {result['model_used']}
                    """)
                else:  # Sleep Apnea
                    st.error(f"""
                    ### 🚨 {prediction['class_name']}
                    
                    **{class_info['description']}**
                    
                    - **Confidence:** {prediction['confidence']*100:.1f}%
                    - **Severity Level:** {class_info['severity']}
                    - **Model Used:** {result['model_used']}
                    """)
            
            with col2:
                st.subheader("📊 Probability Scores")
                
                for class_name, prob in prediction['probabilities'].items():
                    if class_name == 'No Disorder':
                        st.success(f"**{class_name}:** {prob*100:.1f}%")
                    elif class_name == 'Insomnia':
                        st.warning(f"**{class_name}:** {prob*100:.1f}%")
                    else:
                        st.error(f"**{class_name}:** {prob*100:.1f}%")
                    st.progress(prob)
            
            st.markdown("---")
            
            # Probability Chart
            st.subheader("📈 Prediction Analysis Chart")
            
            prob_df = pd.DataFrame({
                'Disorder': list(prediction['probabilities'].keys()),
                'Probability': [p * 100 for p in prediction['probabilities'].values()]
            })
            
            fig = px.bar(
                prob_df, x='Disorder', y='Probability',
                color='Disorder',
                color_discrete_map={
                    'No Disorder': '#28a745',
                    'Insomnia': '#ffc107',
                    'Sleep Apnea': '#dc3545'
                },
                text='Probability'
            )
            fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig.update_layout(yaxis_range=[0, 100], showlegend=False, height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Ensemble results
            if use_ensemble and result['individual_model_results']:
                st.subheader("🤖 Individual Model Predictions")
                
                model_data = []
                for name, data in result['individual_model_results'].items():
                    model_data.append({
                        'Model': name,
                        'Prediction': data['prediction'],
                        'Confidence': f"{data['confidence']*100:.1f}%"
                    })
                
                st.dataframe(pd.DataFrame(model_data), use_container_width=True, hide_index=True)
            
            st.markdown("---")
            
            # =================================================================
            # RISK FACTOR ANALYSIS - FIXED (Using native components)
            # =================================================================
            st.subheader("⚠️ Risk Factor Analysis")
            
            col1, col2 = st.columns([1, 3])
            
            with col1:
                # Risk Level Display
                risk_emoji = {
                    'Very High': '🔴',
                    'High': '🟠',
                    'Moderate': '🟡',
                    'Low': '🟢',
                    'Very Low': '🟢'
                }
                
                st.metric(
                    label="Overall Risk Level",
                    value=f"{risk_emoji.get(risk['level'], '⚪')} {risk['level']}",
                    delta=f"Score: {risk['total_score']} points"
                )
            
            with col2:
                if risk['factors']:
                    st.write("**Identified Risk Factors:**")
                    
                    for factor in risk['factors']:
                        if factor['level'] == 'High':
                            st.error(f"""
                            **🔴 {factor['factor']}** - High Risk
                            
                            💡 *{factor['advice']}*
                            """)
                        else:
                            st.warning(f"""
                            **🟡 {factor['factor']}** - Moderate Risk
                            
                            💡 *{factor['advice']}*
                            """)
                else:
                    st.success("""
                    **✅ Great News!**
                    
                    No significant risk factors identified. Keep up the healthy lifestyle!
                    """)
            
            st.markdown("---")
            
            # =================================================================
            # PERSONALIZED RECOMMENDATIONS - FIXED (Using native components)
            # =================================================================
            st.subheader("💡 Personalized Recommendations")
            
            tab1, tab2, tab3 = st.tabs(["🏥 Medical Advice", "🌿 Lifestyle Tips", "⚠️ Symptoms to Watch"])
            
            with tab1:
                st.write("**Based on your assessment, here are our medical recommendations:**")
                st.write("")
                
                for i, rec in enumerate(class_info['recommendations'], 1):
                    st.info(f"**{i}.** {rec}")
            
            with tab2:
                st.write("**Lifestyle changes that can improve your sleep:**")
                st.write("")
                
                for i, tip in enumerate(class_info['lifestyle_tips'], 1):
                    st.success(f"**{i}.** {tip}")
            
            with tab3:
                if class_info['symptoms']:
                    st.write("**Monitor these symptoms and consult a doctor if they persist:**")
                    st.write("")
                    
                    for symptom in class_info['symptoms']:
                        st.warning(f"• {symptom}")
                else:
                    st.success("✅ No specific symptoms to monitor for healthy sleep patterns.")
                
                st.write("")
                st.info(f"**🩺 When to See a Doctor:** {class_info['when_to_see_doctor']}")
            
            st.markdown("---")
            
            # =================================================================
            # DOWNLOAD SECTION - FIXED (Using native components)
            # =================================================================
            st.subheader("📥 Download Your Report")
            
            st.write("Save your assessment results for future reference or to share with your healthcare provider.")
            st.write("")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if PDF_AVAILABLE:
                    pdf_bytes = generate_pdf_report(result)
                    if pdf_bytes:
                        st.download_button(
                            label="📄 Download PDF Report",
                            data=pdf_bytes,
                            file_name=f"sleep_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                            type="primary"
                        )
                        st.caption("Complete assessment report in PDF format")
                else:
                    st.info("Install fpdf2 for PDF reports")
                    st.code("pip install fpdf2")
            
            with col2:
                json_str = json.dumps(result, indent=2, default=str)
                st.download_button(
                    label="📋 Download JSON Data",
                    data=json_str,
                    file_name=f"sleep_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
                st.caption("Raw data in JSON format")
            
            with col3:
                if st.button("🔄 New Assessment", use_container_width=True):
                    st.rerun()
                st.caption("Start a fresh assessment")
            
            st.markdown("---")
            
            # =================================================================
            # DISCLAIMER - FIXED (Using native components)
            # =================================================================
            st.subheader("⚠️ Important Medical Disclaimer")
            
            st.warning("""
            **Please Read Carefully:**
            
            This assessment is generated by an AI-based prediction system and is for **informational purposes only**. 
            
            - ❌ It should **NOT** be used as a substitute for professional medical advice, diagnosis, or treatment.
            - ✅ Always seek the advice of a qualified healthcare provider with any questions regarding a medical condition.
            - ✅ Never disregard professional medical advice or delay in seeking it because of something you read here.
            - ✅ If you think you may have a medical emergency, call your doctor or emergency services immediately.
            
            The prediction accuracy depends on the quality of input data and may not account for all individual health factors.
            """)
            
            st.markdown("---")
            
            # Summary Box
            st.subheader("📝 Assessment Summary")
            
            summary_col1, summary_col2 = st.columns(2)
            
            with summary_col1:
                st.write("**Your Input Data:**")
                input_df = pd.DataFrame([
                    {"Metric": "Gender", "Value": user_data['Gender']},
                    {"Metric": "Age", "Value": f"{user_data['Age']} years"},
                    {"Metric": "Occupation", "Value": user_data['Occupation']},
                    {"Metric": "Sleep Duration", "Value": f"{user_data['Sleep Duration']} hours"},
                    {"Metric": "Sleep Quality", "Value": f"{user_data['Quality of Sleep']}/10"},
                    {"Metric": "Physical Activity", "Value": f"{user_data['Physical Activity Level']} min/day"},
                ])
                st.dataframe(input_df, use_container_width=True, hide_index=True)
            
            with summary_col2:
                st.write("**Health Metrics:**")
                health_df = pd.DataFrame([
                    {"Metric": "Stress Level", "Value": f"{user_data['Stress Level']}/10"},
                    {"Metric": "BMI Category", "Value": user_data['BMI Category']},
                    {"Metric": "Blood Pressure", "Value": f"{user_data['Blood Pressure']} mmHg"},
                    {"Metric": "Heart Rate", "Value": f"{user_data['Heart Rate']} bpm"},
                    {"Metric": "Daily Steps", "Value": f"{user_data['Daily Steps']:,}"},
                    {"Metric": "Prediction", "Value": prediction['class_name']},
                ])
                st.dataframe(health_df, use_container_width=True, hide_index=True)
    
    # =========================================================================
    # RESULTS HISTORY PAGE
    # =========================================================================
    elif page == "📊 My Results":
        st.markdown('<h1 class="main-header">📊 Prediction History</h1>', 
                    unsafe_allow_html=True)
        
        results_dir = 'results/user_predictions/'
        
        if os.path.exists(results_dir):
            files = sorted([f for f in os.listdir(results_dir) if f.endswith('.json')], reverse=True)
            
            if files:
                st.success(f"📋 Found {len(files)} saved predictions")
                
                predictions = []
                for f in files:
                    try:
                        with open(os.path.join(results_dir, f), 'r') as file:
                            predictions.append(json.load(file))
                    except:
                        pass
                
                if predictions:
                    pred_counts = {}
                    for p in predictions:
                        name = p['prediction']['class_name']
                        pred_counts[name] = pred_counts.get(name, 0) + 1
                    
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Total", len(predictions))
                    col2.metric("No Disorder", pred_counts.get('No Disorder', 0))
                    col3.metric("Insomnia", pred_counts.get('Insomnia', 0))
                    col4.metric("Sleep Apnea", pred_counts.get('Sleep Apnea', 0))
                    
                    st.markdown("---")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig = px.pie(
                            names=list(pred_counts.keys()),
                            values=list(pred_counts.values()),
                            title='Prediction Distribution',
                            color_discrete_sequence=['#28a745', '#ffc107', '#dc3545']
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        conf = [p['prediction']['confidence']*100 for p in predictions[-20:]]
                        fig = px.line(y=conf, title='Confidence Trend (Last 20)')
                        st.plotly_chart(fig, use_container_width=True)
                    
                    st.subheader("📋 Recent Predictions")
                    
                    table_data = []
                    for p in predictions[:15]:
                        table_data.append({
                            'Date': p['timestamp'][:16].replace('T', ' '),
                            'Age': p['user_data'].get('Age', 'N/A'),
                            'Sleep': f"{p['user_data'].get('Sleep Duration', 'N/A')}h",
                            'Prediction': p['prediction']['class_name'],
                            'Confidence': f"{p['prediction']['confidence']*100:.1f}%",
                            'Risk': p['risk_assessment']['level']
                        })
                    
                    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)
                    
                    st.markdown("---")
                    
                    if st.button("🗑️ Clear All History"):
                        import shutil
                        shutil.rmtree(results_dir)
                        os.makedirs(results_dir)
                        st.success("✅ History cleared!")
                        st.rerun()
            else:
                st.info("📝 No predictions saved yet. Go to 'Get Prediction' to start!")
        else:
            st.info("📝 No predictions saved yet. Go to 'Get Prediction' to start!")
    
    # =========================================================================
    # MODEL INFO PAGE
    # =========================================================================
    elif page == "📈 Model Info":
        st.markdown('<h1 class="main-header">📈 Model Information</h1>', 
                    unsafe_allow_html=True)
        
        results_path = 'results/model_comparison.csv'
        
        if os.path.exists(results_path):
            results_df = pd.read_csv(results_path)
            
            st.subheader("📊 Model Performance Comparison")
            st.dataframe(results_df, use_container_width=True, hide_index=True)
            
            fig = go.Figure()
            for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
                fig.add_trace(go.Bar(name=metric, x=results_df['Model'], y=results_df[metric]))
            
            fig.update_layout(barmode='group', title='Model Performance', height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            best = results_df.iloc[0]
            st.success(f"🏆 **Best Model: {best['Model']}** - Accuracy: {best['Accuracy']:.4f}")
        else:
            st.warning("Model results not found. Run training first.")
        
        st.markdown("---")
        st.subheader("🤖 Available Models")
        
        for model in predictor.get_available_models():
            st.success(f"✅ {model}")
    
    # =========================================================================
    # HELP PAGE
    # =========================================================================
    elif page == "❓ Help":
        st.markdown('<h1 class="main-header">❓ Help & Documentation</h1>', 
                    unsafe_allow_html=True)
        
        tab1, tab2, tab3 = st.tabs(["📖 Guide", "❓ FAQ", "🔧 Technical"])
        
        with tab1:
            st.subheader("📖 User Guide")
            
            st.write("""
            **Getting Started:**
            
            1. Navigate to **"Get Prediction"** using the sidebar
            2. Fill in all required fields in the form
            3. Click **"Analyze My Sleep Health"**
            4. Review your results and recommendations
            5. Download your report for future reference
            """)
            
            st.write("""
            **Understanding Results:**
            
            - **Prediction**: The most likely sleep condition
            - **Confidence**: How certain the AI is (higher = more reliable)
            - **Risk Factors**: Health issues that may affect sleep
            - **Recommendations**: Personalized advice based on your results
            """)
        
        with tab2:
            st.subheader("❓ Frequently Asked Questions")
            
            with st.expander("How accurate is this prediction?"):
                st.write("Our models achieve 94%+ accuracy. However, this is for informational purposes only and should not replace medical advice.")
            
            with st.expander("Is my data saved?"):
                st.write("Data is saved locally on your device. Nothing is sent to external servers.")
            
            with st.expander("Which model is best?"):
                st.write("Random Forest typically provides the best results. Use Ensemble for combined predictions from all models.")
            
            with st.expander("Can I use this for diagnosis?"):
                st.write("No. Always consult a healthcare professional for medical diagnosis and treatment.")
        
        with tab3:
            st.subheader("🔧 Technical Information")
            
            st.code("""
# Quick Setup Commands

# Install dependencies
pip install -r requirements.txt

# Train models
python train_models_fast.py

# Run application
streamlit run app.py
            """, language="bash")
    
    # Footer
    st.markdown("---")
    st.caption("🌙 Sleep Disorder Prediction System | Master's Project | ML in Healthcare | © 2024")


if __name__ == "__main__":
    main()