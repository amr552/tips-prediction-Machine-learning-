import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler

# --- Page Configuration ---
st.set_page_config(
    page_title="💰 Smart Tip Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Better UI ---
st.markdown("""
    <style>
    .main {
        padding-top: 0;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 16px rgba(0,0,0,0.2);
    }
    .feature-card {
        background-color: #f9f9f9;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #667eea;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Initialize Session State ---
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

# --- Mappings ---
sex_mapping = {'Female': 0, 'Male': 1}
smoker_mapping = {'No': 0, 'Yes': 1}
time_mapping = {'Lunch': 0, 'Dinner': 1}
day_mapping = {'Thur': 0, 'Fri': 1, 'Sat': 2, 'Sun': 3}

# --- Load Data and Scalers ---
df_raw = pd.read_csv('tips.csv')

total_bill_scaler = StandardScaler()
total_bill_scaler.fit(df_raw[['total_bill']])

tip_scaler = StandardScaler()
tip_scaler.fit(df_raw[['tip']])

# --- Load Model ---
loaded_model = joblib.load('ourmodel.pkl')

# --- Prediction Function ---
def predict_tip(sex, smoker, day, time, total_bill):
    sex_encoded = sex_mapping[sex]
    smoker_encoded = smoker_mapping[smoker]
    time_encoded = time_mapping[time]
    day_encoded = day_mapping[day]

    scaled_total_bill = total_bill_scaler.transform(np.array([[total_bill]]))[0][0]

    features = np.array([
        sex_encoded,
        smoker_encoded,
        day_encoded,
        time_encoded,
        scaled_total_bill
    ]).reshape(1, -1)

    scaled_tip_prediction = loaded_model.predict(features)[0]
    predicted_tip = tip_scaler.inverse_transform(np.array([[scaled_tip_prediction]]))[0][0]

    return max(0, predicted_tip)  # Ensure non-negative prediction

# --- Feature Impact Analysis ---
def analyze_feature_impact(base_sex, base_smoker, base_day, base_time, base_bill):
    """Analyze how each feature impacts the tip prediction"""
    base_pred = predict_tip(base_sex, base_smoker, base_day, base_time, base_bill)
    
    impacts = {}
    
    # Sex impact
    other_sex = 'Male' if base_sex == 'Female' else 'Female'
    impacts['Sex'] = abs(predict_tip(other_sex, base_smoker, base_day, base_time, base_bill) - base_pred)
    
    # Smoker impact
    other_smoker = 'Yes' if base_smoker == 'No' else 'No'
    impacts['Smoker Status'] = abs(predict_tip(base_sex, other_smoker, base_day, base_time, base_bill) - base_pred)
    
    # Day impact
    day_list = list(day_mapping.keys())
    day_idx = day_list.index(base_day)
    other_day = day_list[(day_idx + 1) % len(day_list)]
    impacts['Day of Week'] = abs(predict_tip(base_sex, base_smoker, other_day, base_time, base_bill) - base_pred)
    
    # Time impact
    other_time = 'Dinner' if base_time == 'Lunch' else 'Lunch'
    impacts['Meal Time'] = abs(predict_tip(base_sex, base_smoker, base_day, other_time, base_bill) - base_pred)
    
    return impacts

# --- Main Header ---
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown("# 💰 Smart Tip Predictor")
    st.markdown("*Advanced ML-powered tip estimation for smarter dining decisions*")
with col2:
    st.markdown("")
    st.markdown("")
    tip_pct = (df_raw['tip'].sum() / df_raw['total_bill'].sum()) * 100
    st.metric("Avg Tip %", f"{tip_pct:.1f}%")

st.divider()

# --- Sidebar Navigation ---
page = st.sidebar.radio(
    "📍 Navigation",
    ["🎯 Quick Prediction", "📊 Analysis Dashboard", "📈 Historical Predictions", "ℹ️ About"]
)

# --- PAGE 1: QUICK PREDICTION ---
if page == "🎯 Quick Prediction":
    
    col1, col2 = st.columns([1.5, 1], gap="large")
    
    with col1:
        st.subheader("💳 Enter Your Dining Details")
        
        with st.container():
            st.markdown('<div class="feature-card">', unsafe_allow_html=True)
            
            form_col1, form_col2 = st.columns(2)
            
            with form_col1:
                st.markdown("**Guest Information**")
                sex = st.selectbox(
                    "👤 Guest Sex",
                    list(sex_mapping.keys()),
                    help="Gender of the guest"
                )
                smoker = st.selectbox(
                    "🚭 Smoker Status",
                    list(smoker_mapping.keys()),
                    help="Is the guest a smoker?"
                )
            
            with form_col2:
                st.markdown("**Visit Details**")
                day = st.selectbox(
                    "📅 Day of Week",
                    list(day_mapping.keys()),
                    help="Which day of the week?"
                )
                time = st.selectbox(
                    "🕐 Meal Time",
                    list(time_mapping.keys()),
                    help="Lunch or Dinner?"
                )
            
            st.markdown("**Bill Amount**")
            total_bill = st.slider(
                "💵 Total Bill ($)",
                min_value=5.0,
                max_value=50.0,
                value=20.0,
                step=0.5,
                help="Total bill before tip"
            )
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.subheader("🎰 Real-time Preview")
        
        # Real-time prediction
        predicted_tip = predict_tip(sex, smoker, day, time, total_bill)
        tip_percentage = (predicted_tip / total_bill) * 100
        total_with_tip = total_bill + predicted_tip
        
        st.markdown(f"""
        <div class="prediction-box">
            <h3>Suggested Tip</h3>
            <h1 style="font-size: 3em; margin: 20px 0;">${predicted_tip:.2f}</h1>
            <p style="font-size: 1.2em; margin: 10px 0;">{tip_percentage:.1f}% of bill</p>
            <hr style="border-color: rgba(255,255,255,0.3); margin: 20px 0;">
            <p style="font-size: 0.9em;">Total with tip: <strong>${total_with_tip:.2f}</strong></p>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Action buttons
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("✅ Save Prediction", use_container_width=True):
                st.session_state.prediction_history.append({
                    'Sex': sex,
                    'Smoker': smoker,
                    'Day': day,
                    'Time': time,
                    'Bill': total_bill,
                    'Predicted_Tip': predicted_tip,
                    'Tip_Percentage': tip_percentage,
                    'Total': total_with_tip
                })
                st.success("✨ Prediction saved to history!")
        
        with col_btn2:
            if st.button("📋 Copy Amount", use_container_width=True):
                st.write(f"Copied: ${predicted_tip:.2f}")

# --- PAGE 2: ANALYSIS DASHBOARD ---
elif page == "📊 Analysis Dashboard":
    
    st.subheader("Feature Impact Analysis")
    st.write("See how each factor influences the predicted tip amount")
    
    col1, col2 = st.columns([1.5, 1], gap="large")
    
    with col1:
        # Input section
        with st.container():
            st.markdown('<div class="feature-card">', unsafe_allow_html=True)
            
            analyze_col1, analyze_col2 = st.columns(2)
            with analyze_col1:
                a_sex = st.selectbox("Sex", list(sex_mapping.keys()), key="a_sex")
                a_smoker = st.selectbox("Smoker", list(smoker_mapping.keys()), key="a_smoker")
            with analyze_col2:
                a_day = st.selectbox("Day", list(day_mapping.keys()), key="a_day")
                a_time = st.selectbox("Time", list(time_mapping.keys()), key="a_time")
            
            a_bill = st.slider("Total Bill", 5.0, 50.0, 20.0, 0.5, key="a_bill")
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    with col1:
        # Feature Impact Chart
        impacts = analyze_feature_impact(a_sex, a_smoker, a_day, a_time, a_bill)
        impacts_df = pd.DataFrame(list(impacts.items()), columns=['Feature', 'Impact ($)'])
        impacts_df = impacts_df.sort_values('Impact ($)', ascending=True)
        
        fig_impact = px.bar(
            impacts_df,
            y='Feature',
            x='Impact ($)',
            orientation='h',
            color='Impact ($)',
            color_continuous_scale='viridis',
            title="Feature Impact on Tip Amount",
            labels={'Impact ($)': 'Impact Amount ($)'}
        )
        fig_impact.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig_impact, use_container_width=True)
    
    with col2:
        # Base prediction stats
        base_pred = predict_tip(a_sex, a_smoker, a_day, a_time, a_bill)
        
        st.metric("Base Prediction", f"${base_pred:.2f}")
        st.metric("Tip Percentage", f"{(base_pred/a_bill)*100:.1f}%")
        
        st.divider()
        
        st.markdown("**Configuration:**")
        st.write(f"👤 {a_sex}")
        st.write(f"🚭 {'Smoker' if a_smoker == 'Yes' else 'Non-smoker'}")
        st.write(f"📅 {a_day}")
        st.write(f"🕐 {a_time}")
    
    # Distribution Analysis
    st.divider()
    st.subheader("Dataset Insights")
    
    dist_col1, dist_col2 = st.columns(2)
    
    with dist_col1:
        fig_bill_dist = px.histogram(
            df_raw,
            x='total_bill',
            nbins=30,
            title="Distribution of Total Bills",
            color_discrete_sequence=['#667eea']
        )
        st.plotly_chart(fig_bill_dist, use_container_width=True)
    
    with dist_col2:
        fig_tip_dist = px.histogram(
            df_raw,
            x='tip',
            nbins=30,
            title="Distribution of Tips",
            color_discrete_sequence=['#764ba2']
        )
        st.plotly_chart(fig_tip_dist, use_container_width=True)

# --- PAGE 3: HISTORICAL PREDICTIONS ---
elif page == "📈 Historical Predictions":
    
    st.subheader("Prediction History")
    
    if len(st.session_state.prediction_history) == 0:
        st.info("📭 No predictions saved yet. Go to 'Quick Prediction' to save some!")
    else:
        history_df = pd.DataFrame(st.session_state.prediction_history)
        
        # Summary Statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Predictions", len(history_df))
        with col2:
            st.metric("Avg Tip", f"${history_df['Predicted_Tip'].mean():.2f}")
        with col3:
            st.metric("Avg Bill", f"${history_df['Bill'].mean():.2f}")
        with col4:
            st.metric("Avg Tip %", f"{history_df['Tip_Percentage'].mean():.1f}%")
        
        st.divider()
        
        # Charts
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            fig_hist_trend = px.scatter(
                history_df.reset_index(),
                x='index',
                y='Predicted_Tip',
                color='Tip_Percentage',
                size='Bill',
                title="Prediction Trend Over Time",
                labels={'index': 'Prediction #', 'Predicted_Tip': 'Tip ($)'}
            )
            st.plotly_chart(fig_hist_trend, use_container_width=True)
        
        with chart_col2:
            fig_bill_vs_tip = px.scatter(
                history_df,
                x='Bill',
                y='Predicted_Tip',
                color='Tip_Percentage',
                size='Tip_Percentage',
                title="Bill vs Tip Relationship",
                labels={'Bill': 'Bill ($)', 'Predicted_Tip': 'Tip ($)'}
            )
            st.plotly_chart(fig_bill_vs_tip, use_container_width=True)
        
        st.divider()
        
        # Detailed table
        st.markdown("**Detailed Records:**")
        st.dataframe(
            history_df.style.format({
                'Bill': '${:.2f}',
                'Predicted_Tip': '${:.2f}',
                'Tip_Percentage': '{:.1f}%',
                'Total': '${:.2f}'
            }),
            use_container_width=True
        )
        
        # Export option
        if st.button("📥 Download as CSV"):
            csv = history_df.to_csv(index=False)
            st.download_button(
                label="Click to download",
                data=csv,
                file_name="tip_predictions.csv",
                mime="text/csv"
            )

# --- PAGE 4: ABOUT ---
else:
    st.subheader("ℹ️ About Smart Tip Predictor")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### What is this app?
        
        **Smart Tip Predictor** is an intelligent application that uses machine learning to estimate 
        appropriate tip amounts for dining scenarios. Instead of guessing, let data guide your decisions!
        
        ### How it works
        
        1. **Input Your Details** - Provide information about your dining experience
        2. **ML Model Analysis** - Our trained model analyzes patterns from real dining data
        3. **Smart Prediction** - Get a personalized tip recommendation
        4. **Track History** - Save and analyze your predictions over time
        
        ### Features
        
        ✨ **Real-time Predictions** - See tip suggestions instantly as you adjust inputs
        
        📊 **Feature Analysis** - Understand which factors affect tip amounts the most
        
        📈 **Historical Tracking** - Monitor your predictions and export data
        
        🎯 **Data-Driven** - Based on analysis of real restaurant tipping data
        
        ### Model Details
        
        - **Algorithm**: Linear Regression
        - **Features**: Guest sex, smoker status, day of week, meal time, total bill
        - **Data**: Trained on real restaurant tips dataset
        - **Accuracy**: Optimized for average tip estimation
        
        ### Tips for Best Results
        
        - Account for service quality (exceptional vs poor service)
        - Consider regional tipping norms
        - The model works best for bills between $5-50
        - Use as a starting point, adjust based on personal preferences
        """)
    
    with col2:
        st.markdown("### Quick Stats")
        
        st.metric("Dataset Records", len(df_raw))
        st.metric("Average Tip", f"${df_raw['tip'].mean():.2f}")
        st.metric("Average Bill", f"${df_raw['total_bill'].mean():.2f}")
        st.metric("Average Tip %", f"{(df_raw['tip'].sum() / df_raw['total_bill'].sum()) * 100:.1f}%")

# --- Footer ---
st.divider()
st.markdown("""
<p style='text-align: center; color: #888; font-size: 0.85em;'>
💰 Smart Tip Predictor | Powered by Machine Learning
</p>
""", unsafe_allow_html=True)
