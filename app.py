import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Customer Churn Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better visibility
st.markdown("""
    <style>
    /* Main app background */
    .main {
        padding: 0rem 1rem;
        background-color: #f8fafc;
    }
    
    /* THIS CONTROLS THE WHITE METRIC CARDS */
    div[data-testid="metric-container"] {
        background-color: #1e293b !important;  /* Change this color */
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px rgba(0,0,0,0.2);
    }
    
    /* Metric values */
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: bold;
        color: #ffffff !important;  /* White text on dark card */
    }
    
    /* Metric labels */
    div[data-testid="stMetricLabel"] {
        font-size: 16px;
        font-weight: 600;
        color: #cbd5e1 !important;  /* Light gray text */
    }
    
    /* Metric delta */
    div[data-testid="stMetricDelta"] {
        font-size: 14px;
    }
    
    /* Better headers */
    h1 {
        color: #1e293b;
        font-weight: 700;
    }
    
    h2, h3 {
        color: #334155;
        font-weight: 600;
    }
    
    h4 {
        color: #475569;
        font-weight: 600;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #334155 0%, #1e293b 100%) !important;
    border-right: 2px solid #475569;
    }

    
    section[data-testid="stSidebar"] > div {
        background-color: transparent;
        padding: 2rem 1rem;
    }
    
    /* Sidebar text */
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #ffffff !important; /* Changed to white for better visibility */
    }
    
    /* Sidebar radio buttons */
    section[data-testid="stSidebar"] .stRadio > label {
        color: #ffffff !important; /* Changed to white for better visibility */
        font-weight: 600;
        font-size: 16px;
    }
    
    section[data-testid="stSidebar"] .stRadio > div > label > div {
        color: #e2e8f0 !important; /* Adjusted for contrast */
    }
    
    /* Multiselect styling */
    section[data-testid="stSidebar"] .stMultiSelect > label {
        color: #ffffff !important; /* Changed to white for better visibility */
        font-weight: 600;
    }
    
    /* Multiselect tags - match theme colors */
    section[data-testid="stSidebar"] .stMultiSelect [data-baseweb="tag"] {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
        color: white !important;
        border: none !important;
        box-shadow: 0 2px 4px rgba(16, 185, 129, 0.3);
    }
    
    section[data-testid="stSidebar"] .stMultiSelect [data-baseweb="tag"] svg {
        fill: white !important;
    }
    
    /* THIS CONTROLS THE WHITE DROPDOWN BACKGROUND */
    [data-baseweb="popover"] {
        background-color: #1e293b !important;  /* Change this color */
        border: 1px solid #334155 !important;
        box-shadow: 0 10px 25px rgba(0,0,0,0.3) !important;
    }
    
    /* Dropdown text color */
    [data-baseweb="select"] li {
        color: #e2e8f0 !important;
    }
    
    /* Selected items in dropdown */
    [data-baseweb="select"] [aria-selected="true"] {
        background-color: #059669 !important;
        color: white !important;
    }
    
    /* Hover effect on dropdown items */
    [data-baseweb="select"] li:hover {
        background-color: #334155 !important;
    }
    
    /* Sidebar title */
    section[data-testid="stSidebar"] h1 {
        font-size: 24px;
        font-weight: 700;
        margin-bottom: 1.5rem;
        color: #ffffff !important; /* Changed to white for better visibility */
    }
    
    /* Sidebar markdown text */
    section[data-testid="stSidebar"] .element-container {
        color: #e2e8f0; /* Adjusted for contrast */
    }
    
    /* Info box styling */
    .stAlert {
        background-color: transparent !important;
        border-left: 4px solid #10b981 !important;
        color: #1e293b !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    
    /* THIS CONTROLS CHART/PLOT BACKGROUNDS */
    [data-testid="stPlotlyChart"] {
        background-color: transparent !important;
    }
    </style>
    """, unsafe_allow_html=True)

# ============================================
# LOAD DATA AND MODELS
# ============================================
@st.cache_data
def load_data():
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(0, inplace=True)
    return df

@st.cache_resource
def load_model():
    with open('best_churn_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

# Load data
df = load_data()
try:
    model, scaler = load_model()
    model_loaded = True
except:
    model_loaded = False
    st.warning("⚠️ Model files not found. Please train the model first.")

# ============================================
# SIDEBAR
# ============================================
st.sidebar.title("📊 Navigation")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Select Page",
    ["🏠 Overview", "📈 Sales Analytics", "🔮 Churn Prediction", 
     "👥 Customer Segmentation", "📊 Model Performance"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔍 Filters")
st.sidebar.markdown("")

# Gender filter
gender_filter = st.sidebar.multiselect(
    "👤 Gender",
    options=df['gender'].unique(),
    default=df['gender'].unique()
)

# Contract filter
contract_filter = st.sidebar.multiselect(
    "📄 Contract Type",
    options=df['Contract'].unique(),
    default=df['Contract'].unique()
)

# Apply filters
df_filtered = df[
    (df['gender'].isin(gender_filter)) & 
    (df['Contract'].isin(contract_filter))
]

st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 Info")
st.sidebar.info(f"""
**Dataset:** {len(df):,} customers  
**Churn Rate:** {(df['Churn']=='Yes').mean()*100:.1f}%  
**Filtered:** {len(df_filtered):,} customers
""")

# Apply filters
df_filtered = df[
    (df['gender'].isin(gender_filter)) & 
    (df['Contract'].isin(contract_filter))
]

# ============================================
# PAGE 1: OVERVIEW
# ============================================
if page == "🏠 Overview":
    st.title("📊 Customer Churn Analytics Dashboard")
    st.markdown("### Real-time insights into customer behavior and churn patterns")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    total_customers = len(df_filtered)
    churn_count = len(df_filtered[df_filtered['Churn'] == 'Yes'])
    churn_rate = (churn_count / total_customers * 100) if total_customers > 0 else 0
    avg_monthly_revenue = df_filtered['MonthlyCharges'].sum()
    
    with col1:
        st.metric(
            label="Total Customers",
            value=f"{total_customers:,}",
            delta=f"{len(df_filtered) - len(df)}" if len(df_filtered) != len(df) else None
        )
    
    with col2:
        st.metric(
            label="Churned Customers",
            value=f"{churn_count:,}",
            delta=f"-{churn_rate:.1f}%",
            delta_color="inverse"
        )
    
    with col3:
        st.metric(
            label="Churn Rate",
            value=f"{churn_rate:.1f}%",
            delta=None
        )
    
    with col4:
        st.metric(
            label="Monthly Revenue",
            value=f"${avg_monthly_revenue:,.0f}",
            delta=None
        )
    
    st.markdown("---")
    
    # Charts with better styling
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📊 Churn Distribution")
        churn_counts = df_filtered['Churn'].value_counts()
        fig = px.pie(
            values=churn_counts.values,
            names=['Retained', 'Churned'],
            color_discrete_sequence=['#10b981', '#ef4444'],
            hole=0.4
        )
        fig.update_traces(
            textposition='inside', 
            textinfo='percent+label',
            textfont_size=14,
            marker=dict(line=dict(color='#ffffff', width=2))
        )
        fig.update_layout(
            height=400,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.2,
                xanchor="center",
                x=0.5,
                font=dict(size=12, color='#1f1f1f')
            ),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### 📋 Churn by Contract Type")
        contract_churn = pd.crosstab(
            df_filtered['Contract'], 
            df_filtered['Churn'], 
            normalize='index'
        ) * 100
        fig = px.bar(
            contract_churn,
            barmode='group',
            color_discrete_sequence=['#10b981', '#ef4444'],
            labels={'value': 'Percentage (%)', 'Contract': 'Contract Type'}
        )
        fig.update_layout(
            xaxis_title="Contract Type",
            yaxis_title="Percentage (%)",
            height=400,
            showlegend=True,
            legend_title_text='Status',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.3,
                xanchor="center",
                x=0.5,
                font=dict(size=12, color='#1f1f1f')
            ),
            xaxis=dict(tickfont=dict(size=12, color='#1f1f1f')),
            yaxis=dict(tickfont=dict(size=12, color='#1f1f1f')),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#1f1f1f')
        )
        fig.update_traces(textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
    
    # Tenure analysis with better styling
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📅 Tenure Distribution by Churn")
        fig = px.histogram(
            df_filtered,
            x='tenure',
            color='Churn',
            nbins=30,
            barmode='overlay',
            color_discrete_map={'No': '#10b981', 'Yes': '#ef4444'},
            opacity=0.7,
            labels={'tenure': 'Tenure (months)', 'count': 'Count'}
        )
        fig.update_layout(
            xaxis_title="Tenure (months)",
            yaxis_title="Number of Customers",
            height=400,
            legend_title_text='Churn Status',
            legend=dict(font=dict(size=12, color='#1f1f1f')),
            xaxis=dict(tickfont=dict(size=12, color='#1f1f1f')),
            yaxis=dict(tickfont=dict(size=12, color='#1f1f1f')),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#1f1f1f')
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### 💰 Monthly Charges by Churn")
        fig = px.box(
            df_filtered,
            x='Churn',
            y='MonthlyCharges',
            color='Churn',
            color_discrete_map={'No': '#10b981', 'Yes': '#ef4444'},
            labels={'MonthlyCharges': 'Monthly Charges ($)', 'Churn': 'Churn Status'}
        )
        fig.update_layout(
            xaxis_title="Churn Status",
            yaxis_title="Monthly Charges ($)",
            height=400,
            showlegend=False,
            xaxis=dict(tickfont=dict(size=12, color='#1f1f1f')),
            yaxis=dict(tickfont=dict(size=12, color='#1f1f1f')),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#1f1f1f')
        )
        st.plotly_chart(fig, use_container_width=True)

# ============================================
# PAGE 2: SALES ANALYTICS
# ============================================
elif page == "📈 Sales Analytics":
    st.title("📈 Sales Trend Analysis")
    
    # Revenue metrics
    col1, col2, col3 = st.columns(3)
    
    total_revenue = df_filtered['TotalCharges'].sum()
    monthly_revenue = df_filtered['MonthlyCharges'].sum()
    avg_customer_value = df_filtered['TotalCharges'].mean()
    
    with col1:
        st.metric("Total Revenue", f"${total_revenue:,.0f}")
    with col2:
        st.metric("Monthly Revenue", f"${monthly_revenue:,.0f}")
    with col3:
        st.metric("Avg Customer Value", f"${avg_customer_value:,.2f}")
    
    st.markdown("---")
    
    # Revenue by service type
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Revenue by Internet Service")
        revenue_by_internet = df_filtered.groupby('InternetService')['TotalCharges'].sum().reset_index()
        fig = px.bar(
            revenue_by_internet,
            x='InternetService',
            y='TotalCharges',
            color='InternetService',
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig.update_layout(
            xaxis_title="Internet Service Type",
            yaxis_title="Total Revenue ($)",
            showlegend=False,
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### Revenue by Contract Type")
        revenue_by_contract = df_filtered.groupby('Contract')['TotalCharges'].sum().reset_index()
        fig = px.bar(
            revenue_by_contract,
            x='Contract',
            y='TotalCharges',
            color='Contract',
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        fig.update_layout(
            xaxis_title="Contract Type",
            yaxis_title="Total Revenue ($)",
            showlegend=False,
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Customer lifetime value analysis
    st.markdown("#### Customer Lifetime Value Distribution")
    fig = px.histogram(
        df_filtered,
        x='TotalCharges',
        nbins=50,
        color='Churn',
        color_discrete_map={'No': '#2ecc71', 'Yes': '#e74c3c'},
        barmode='overlay',
        opacity=0.7
    )
    fig.update_layout(
        xaxis_title="Customer Lifetime Value ($)",
        yaxis_title="Count",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Payment method analysis
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Customers by Payment Method")
        payment_counts = df_filtered['PaymentMethod'].value_counts().reset_index()
        payment_counts.columns = ['PaymentMethod', 'Count']
        fig = px.pie(
            payment_counts,
            values='Count',
            names='PaymentMethod',
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### Avg Monthly Charges by Payment Method")
        avg_charges = df_filtered.groupby('PaymentMethod')['MonthlyCharges'].mean().reset_index()
        fig = px.bar(
            avg_charges,
            x='PaymentMethod',
            y='MonthlyCharges',
            color='MonthlyCharges',
            color_continuous_scale='Blues'
        )
        fig.update_layout(
            xaxis_title="Payment Method",
            yaxis_title="Avg Monthly Charges ($)",
            height=400,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

# ============================================
# PAGE 3: CHURN PREDICTION
# ============================================
# Replace the Churn Prediction section in your app.py with this:

elif page == "🔮 Churn Prediction":
    st.title("🔮 Customer Churn Prediction")
    
    if not model_loaded:
        st.error("❌ Model not loaded. Please train the model first.")
    else:
        st.markdown("### Predict churn probability for a new customer")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
        
        with col2:
            phone_service = st.selectbox("Phone Service", ["No", "Yes"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        
        with col3:
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
            payment_method = st.selectbox("Payment Method", 
                                         ["Electronic check", "Mailed check", 
                                          "Bank transfer (automatic)", 
                                          "Credit card (automatic)"])
            monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 150.0, 70.0)
            total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 1000.0)
        
        if st.button("🔮 Predict Churn Probability", type="primary"):
            try:
                # Create input dataframe with all features
                input_data = pd.DataFrame({
                    'gender': [gender],
                    'SeniorCitizen': [1 if senior_citizen == "Yes" else 0],
                    'Partner': [partner],
                    'Dependents': [dependents],
                    'tenure': [tenure],
                    'PhoneService': [phone_service],
                    'MultipleLines': [multiple_lines],
                    'InternetService': [internet_service],
                    'OnlineSecurity': [online_security],
                    'OnlineBackup': [online_backup],
                    'DeviceProtection': [device_protection],
                    'TechSupport': [tech_support],
                    'StreamingTV': [streaming_tv],
                    'StreamingMovies': [streaming_movies],
                    'Contract': [contract],
                    'PaperlessBilling': [paperless_billing],
                    'PaymentMethod': [payment_method],
                    'MonthlyCharges': [monthly_charges],
                    'TotalCharges': [total_charges]
                })
                
                # Encode categorical variables (match your training preprocessing)
                categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 
                                  'MultipleLines', 'InternetService', 'OnlineSecurity',
                                  'OnlineBackup', 'DeviceProtection', 'TechSupport',
                                  'StreamingTV', 'StreamingMovies', 'Contract',
                                  'PaperlessBilling', 'PaymentMethod']
                
                # One-hot encode categorical variables
                input_encoded = pd.get_dummies(input_data, columns=categorical_cols)
                
                # Get the feature names from training
                # Load a sample from training data to get all possible columns
                df_sample = pd.read_csv('X_train.csv', nrows=1)
                
                # Align columns with training data
                for col in df_sample.columns:
                    if col not in input_encoded.columns:
                        input_encoded[col] = 0
                
                # Reorder columns to match training data
                input_encoded = input_encoded[df_sample.columns]
                
                # Scale the features
                input_scaled = scaler.transform(input_encoded)
                
                # Make prediction
                prediction = model.predict(input_scaled)[0]
                prediction_proba = model.predict_proba(input_scaled)[0]
                
                # Display results
                st.markdown("---")
                st.markdown("### 📊 Prediction Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    churn_prob = prediction_proba[1] * 100
                    st.metric(
                        label="Churn Probability",
                        value=f"{churn_prob:.1f}%",
                        delta=None
                    )
                
                with col2:
                    retain_prob = prediction_proba[0] * 100
                    st.metric(
                        label="Retention Probability",
                        value=f"{retain_prob:.1f}%",
                        delta=None
                    )
                
                with col3:
                    risk_level = "🔴 High Risk" if churn_prob > 70 else "🟡 Medium Risk" if churn_prob > 40 else "🟢 Low Risk"
                    st.metric(
                        label="Risk Level",
                        value=risk_level,
                        delta=None
                    )
                
                # Visualization
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = churn_prob,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Churn Risk", 'font': {'size': 24}},
                    gauge = {
                        'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                        'bar': {'color': "darkblue"},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 40], 'color': '#10b981'},
                            {'range': [40, 70], 'color': '#fbbf24'},
                            {'range': [70, 100], 'color': '#ef4444'}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': churn_prob
                        }
                    }
                ))
                
                fig.update_layout(
                    height=400,
                    paper_bgcolor='rgba(0,0,0,0)',
                    font={'color': "#1f1f1f", 'family': "Arial"}
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Recommendations
                st.markdown("### 💡 Recommendations")
                
                if churn_prob > 70:
                    st.error("""
                    **High Churn Risk - Immediate Action Required!**
                    - Offer personalized retention incentives
                    - Schedule immediate customer success call
                    - Consider contract upgrade offers
                    - Provide exclusive loyalty benefits
                    """)
                elif churn_prob > 40:
                    st.warning("""
                    **Medium Churn Risk - Proactive Engagement Needed**
                    - Monitor customer satisfaction closely
                    - Offer additional services or upgrades
                    - Improve customer engagement
                    - Consider targeted promotions
                    """)
                else:
                    st.success("""
                    **Low Churn Risk - Customer is Satisfied**
                    - Continue excellent service
                    - Consider upselling opportunities
                    - Request referrals
                    - Maintain regular communication
                    """)
                
            except FileNotFoundError:
                st.error("❌ Training data (X_train.csv) not found. Please ensure the file exists.")
            except Exception as e:
                st.error(f"❌ Prediction error: {str(e)}")
                st.info("💡 Make sure your model was trained with the same features and preprocessing.")

# ============================================
# PAGE 4: CUSTOMER SEGMENTATION
# ============================================
elif page == "👥 Customer Segmentation":
    st.title("👥 Customer Segmentation Analysis")
    
    st.markdown("### Customer Segments Overview")
    
    # Segment customers by value and tenure
    df_filtered['Customer_Segment'] = pd.cut(
        df_filtered['TotalCharges'],
        bins=[0, 1000, 3000, 10000],
        labels=['Low Value', 'Medium Value', 'High Value']
    )
    
    segment_stats = df_filtered.groupby('Customer_Segment').agg({
        'customerID': 'count',
        'TotalCharges': 'sum',
        'MonthlyCharges': 'mean',
        'tenure': 'mean'
    }).reset_index()
    segment_stats.columns = ['Segment', 'Count', 'Total Revenue', 'Avg Monthly Charges', 'Avg Tenure']
    
    st.dataframe(segment_stats, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Churn Rate by Customer Segment")
        segment_churn = pd.crosstab(
            df_filtered['Customer_Segment'],
            df_filtered['Churn'],
            normalize='index'
        ) * 100
        fig = px.bar(
            segment_churn,
            barmode='group',
            color_discrete_sequence=['#2ecc71', '#e74c3c']
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### Customer Distribution by Segment")
        segment_counts = df_filtered['Customer_Segment'].value_counts()
        fig = px.pie(
            values=segment_counts.values,
            names=segment_counts.index,
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

# ============================================
# PAGE 5: MODEL PERFORMANCE
# ============================================
elif page == "📊 Model Performance":
    st.title("📊 Machine Learning Model Performance")
    
    try:
        results_df = pd.read_csv('model_results.csv')
        
        st.markdown("### Model Comparison")
        st.dataframe(results_df, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Model Accuracy Comparison")
            fig = px.bar(
                results_df,
                x='Model',
                y='Accuracy',
                color='Accuracy',
                color_continuous_scale='Blues'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### F1-Score Comparison")
            fig = px.bar(
                results_df,
                x='Model',
                y='F1-Score',
                color='F1-Score',
                color_continuous_scale='Oranges'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance
        try:
            feature_imp = pd.read_csv('feature_importance.csv')
            st.markdown("### Top 15 Feature Importances")
            fig = px.bar(
                feature_imp.head(15),
                x='Importance',
                y='Feature',
                orientation='h',
                color='Importance',
                color_continuous_scale='Viridis'
            )
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)
        except:
            st.info("Feature importance data not available")
            
    except:
        st.error("❌ Model results not found. Please train the models first.")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Customer Churn Prediction Dashboard | Built with Streamlit & Plotly</p>
    </div>
    """,
    unsafe_allow_html=True)