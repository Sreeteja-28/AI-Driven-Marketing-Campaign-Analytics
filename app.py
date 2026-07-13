# app.py - Main Streamlit Dashboard Application
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from database import DatabaseManager
from simulator import AnalyticsEngine, GPT4Copilot

# Page Configuration for Wide Layout & Title
st.set_page_config(
    page_title="AI-Driven Marketing Campaign Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark Mode & Premium Styles
st.markdown("""
    <style>
    .metric-card {
        background-color: #121626;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    .badge-positive {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        padding: 4px 8px;
        border-radius: 12px;
        font-weight: bold;
    }
    .badge-neutral {
        background-color: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        padding: 4px 8px;
        border-radius: 12px;
        font-weight: bold;
    }
    .badge-negative {
        background-color: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        padding: 4px 8px;
        border-radius: 12px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR CONFIG -----------------
st.sidebar.title("⚙️ System Control Panel")

# Oracle DB Connection Section
st.sidebar.subheader("🔌 Oracle DB Connection")
use_oracle = st.sidebar.checkbox("Connect to Oracle Database", value=False)

oracle_host = ""
oracle_port = 1521
oracle_user = ""
oracle_pass = ""
oracle_sid = ""

if use_oracle:
    oracle_host = st.sidebar.text_input("Host Address", placeholder="e.g. 192.168.1.100")
    col1, col2 = st.sidebar.columns(2)
    oracle_port = col1.number_input("Port", value=1521)
    oracle_sid = col2.text_input("SID / Service", placeholder="orcl")
    oracle_user = st.sidebar.text_input("DB Username", placeholder="system")
    oracle_pass = st.sidebar.text_input("DB Password", type="password")

# GPT-4 API Key Section
st.sidebar.subheader("🧠 OpenAI GPT-4 API Key")
openai_key = st.sidebar.text_input("API Key (Optional)", type="password", placeholder="sk-proj-...")

# Initialize Database Manager
dsn = f"{oracle_host}:{oracle_port}/{oracle_sid}" if oracle_host else ""
db = DatabaseManager(use_oracle=use_oracle, username=oracle_user, password=oracle_pass, dsn=dsn)

# Display database connection status
if db.use_oracle:
    st.sidebar.success(f"Connected to Oracle Database.")
else:
    st.sidebar.info(f"SQLite Mode Enabled (Local DB)")

# Initialize GPT-4 Client
copilot = GPT4Copilot(api_key=openai_key if openai_key else None)
if copilot.client:
    st.sidebar.success("GPT-4 Copilot Active (Live API)")
else:
    st.sidebar.warning("Simulation Mode (No API Key)")

# Team Header
st.sidebar.markdown("---")
st.sidebar.info("👥 **Team Members**:\nPrathamesh, Sreeteja, Shruti")

# ----------------- APP CONTENT / TABS -----------------
st.title("📊 AI-Driven Marketing Analytics Platform")
st.markdown("Optimize campaign performance and customer targeting in real time.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Dashboard", 
    "👥 Customer Segments", 
    "🔮 Predictive Sandbox", 
    "✨ GenAI Copilot", 
    "💬 NLP Sentiment"
])

# ----------------- TAB 1: DASHBOARD -----------------
with tab1:
    st.header("Campaign Overview & Live Recommendations")

    # Fetch Campaigns from DB
    cursor = db.get_connection().cursor()
    cursor.execute("SELECT name, channel, budget, spent, ctr, conv_rate, roi, status FROM campaigns")
    campaign_rows = cursor.fetchall()
    campaign_cols = ['Campaign Name', 'Channel', 'Budget ($)', 'Spent ($)', 'CTR (%)', 'Conv. Rate (%)', 'ROI', 'Status']
    df_campaigns = pd.DataFrame(campaign_rows, columns=campaign_cols)

    # Sum Totals
    total_spend = df_campaigns['Spent ($)'].sum()
    total_budget = df_campaigns['Budget ($)'].sum()
    
    # Simple mathematical aggregation
    total_revenue = (df_campaigns['Spent ($)'] * df_campaigns['ROI']).sum()
    blended_roi = round(total_revenue / total_spend, 2) if total_spend > 0 else 0.0

    # UI Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <p style="color:#94a3b8; margin:0; font-size:0.9rem;">Blended ROI</p>
                <h2 style="margin:5px 0 0 0; color:#8b5cf6; font-size:2rem;">{blended_roi}x</h2>
                <p style="color:#10b981; font-size:0.75rem; margin:0;">↑ 8.2% vs Last Week</p>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <p style="color:#94a3b8; margin:0; font-size:0.9rem;">Total Revenue</p>
                <h2 style="margin:5px 0 0 0; color:#10b981; font-size:2rem;">${int(total_revenue):,}</h2>
                <p style="color:#10b981; font-size:0.75rem; margin:0;">↑ 12.5% vs Baseline</p>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
            <div class="metric-card">
                <p style="color:#94a3b8; margin:0; font-size:0.9rem;">Budget Allocation</p>
                <h2 style="margin:5px 0 0 0; color:#06b6d4; font-size:2rem;">${int(total_budget):,}</h2>
                <p style="color:#94a3b8; font-size:0.75rem; margin:0;">Spent: ${int(total_spend):,}</p>
            </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
            <div class="metric-card">
                <p style="color:#94a3b8; margin:0; font-size:0.9rem;">Avg Click-through Rate</p>
                <h2 style="margin:5px 0 0 0; color:#f59e0b; font-size:2rem;">{round(df_campaigns['CTR (%)'].mean(), 2)}%</h2>
                <p style="color:#10b981; font-size:0.75rem; margin:0;">↑ 0.5% optimization lift</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Grid: Active Table & AI suggestions
    gcol1, gcol2 = st.columns([3, 2])
    
    with gcol1:
        st.subheader("📋 Active Marketing Campaigns")
        # Format table presentation
        st.dataframe(df_campaigns, use_container_width=True, hide_index=True)

    with gcol2:
        st.subheader("💡 GPT-4 Real-Time Recommendations")
        with st.spinner("AI checking campaign metrics..."):
            recommendations = copilot.generate_campaign_insights(df_campaigns)
            
        for rec in recommendations:
            with st.chat_message("assistant", avatar="🧠"):
                st.write(f"**{rec['title']}**")
                st.write(rec['message'])
                st.success(f"Expected outcome: {rec['impact']}")

    # Plotly Charts
    ccol1, ccol2 = st.columns(2)
    with ccol1:
        st.subheader("📊 Channel Spending vs Generated Revenue")
        # Pre-process for channel summary
        ch_spend = df_campaigns.groupby('Channel')['Spent ($)'].sum().reset_index()
        ch_rev = df_campaigns.groupby('Channel').apply(lambda x: (x['Spent ($)'] * x['ROI']).sum()).reset_index(name='Revenue ($)')
        channel_merged = pd.merge(ch_spend, ch_rev, on='Channel')
        
        melted = pd.melt(channel_merged, id_vars=['Channel'], value_vars=['Spent ($)', 'Revenue ($)'], var_name='Metric', value_name='Amount')
        fig1 = px.bar(melted, x='Channel', y='Amount', color='Metric', barmode='group', color_discrete_sequence=['#06b6d4', '#10b981'])
        fig1.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig1, use_container_width=True)

    with ccol2:
        st.subheader("📈 Blended Return Trends (Optimization Liftoff)")
        # Mock trend timelines
        dates = ['Jul 07', 'Jul 08', 'Jul 09', 'Jul 10', 'Jul 11', 'Jul 12', 'Jul 13']
        trends_df = pd.DataFrame({
            'Date': dates * 2,
            'ROI': [3.1, 3.2, 3.1, 3.3, 3.2, 3.4, 3.3, 3.1, 3.4, 3.6, 3.9, 4.2, 4.5, 4.8],
            'Variant': ['Baseline'] * 7 + ['AI-Optimized'] * 7
        })
        fig2 = px.line(trends_df, x='Date', y='ROI', color='Variant', markers=True, color_discrete_sequence=['#64748b', '#8b5cf6'])
        fig2.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

# ----------------- TAB 2: CUSTOMER SEGMENTS -----------------
with tab2:
    st.header("Scikit-Learn Customer Cohorts (K-Means Clustering)")

    with st.spinner("Executing Unsupervised K-Means clustering algorithm on database..."):
        df_clusters = AnalyticsEngine.run_customer_segmentation(db)

    # Plot customer data points
    fig_scatter = px.scatter(
        df_clusters, 
        x="spend_score", 
        y="loyalty_score", 
        color="persona",
        size="purchase_freq",
        hover_name="name",
        hover_data=["clv_value", "age", "preferred_channel"],
        color_discrete_sequence=['#10b981', '#06b6d4', '#8b5cf6', '#f59e0b', '#ef4444'],
        labels={"spend_score": "Spend Score (0-100)", "loyalty_score": "Loyalty Score (0-100)"}
    )
    fig_scatter.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    
    sc1, sc2 = st.columns([3, 2])
    with sc1:
        st.subheader("🎯 Customer Cluster Map")
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    with sc2:
        st.subheader("💡 Persona Strategy Guidelines")
        # Render dynamic strategy brief
        personas = df_clusters['persona'].unique()
        selected_p = st.selectbox("Choose Segment to Inspect", options=personas)
        
        # Display specific metrics
        subset = df_clusters[df_clusters['persona'] == selected_p]
        count = len(subset)
        avg_clv = subset['clv_value'].mean()
        avg_age = subset['age'].mean()

        st.markdown(f"### {selected_p}")
        st.write(f"**Cohort Volume:** {count} Customers")
        st.write(f"**Average Customer Lifetime Value:** ${int(avg_clv):,}")
        st.write(f"**Average Customer Age:** {int(avg_age)} Years")

        st.markdown("#### Suggested Targeting Policy")
        if selected_p == 'Loyal Champions':
            st.info("High Loyalty & High Spend. Target with premium beta launches, VIP points multipliers, and automated appreciation communications.")
        elif selected_p == 'Tech Enthusiasts':
            st.info("Mid Loyalty, High Spend. Target with early-spec tech highlights, detailed feature lists, and SMS flash releases.")
        elif selected_p == 'Price-Sensitive Bargain Hunters':
            st.info("Low Loyalty, Low-Mid Spend. Respond heavily to cart abandonments with discount promo codes and holiday sales newsletters.")
        else:
            st.info("Average or onboarding clients. Deploy simple product educational walkthroughs and welcome newsletter drips.")

    st.subheader("🔍 Cohort Details Table")
    st.dataframe(df_clusters[['name', 'spend_score', 'loyalty_score', 'purchase_freq', 'age', 'gender', 'preferred_channel', 'clv_value', 'persona']], use_container_width=True, hide_index=True)

# ----------------- TAB 3: PREDICTIVE SANDBOX -----------------
with tab3:
    st.header("Pre-Deployment Predictive Sandbox")
    st.markdown("Adjust settings to evaluate expected channel performance indicators.")

    icol1, icol2 = st.columns([2, 3])
    
    with icol1:
        st.subheader("🛠️ Parameters")
        
        sim_budget = st.number_input("Campaign Budget Allocation ($)", min_value=1000, max_value=100000, value=20000, step=1000)
        
        sim_persona = st.selectbox("Target Audience Cluster", options=['Loyal Champions', 'Tech Enthusiasts', 'Price-Sensitive Bargain Hunters', 'New Explorers'])
        
        sim_tone = st.selectbox("Ad Voice / Creative Tone", options=['Professional', 'Humorous', 'Urgency-based', 'Educational'])
        
        st.markdown("**Channel Weight Percentages** (Total will normalize automatically)")
        w_email = st.slider("Email Weight", 0, 100, 25)
        w_social = st.slider("Social Media Weight", 0, 100, 35)
        w_search = st.slider("Search Engine Weight", 0, 100, 25)
        w_sms = st.slider("SMS Weight", 0, 100, 15)

        # AI Optimizer Solver trigger
        if st.button("🚀 Calculate Optimal Channel Mix"):
            # Set sliders to logical optimized allocations based on segment
            if sim_persona == 'Tech Enthusiasts':
                w_email, w_social, w_search, w_sms, sim_tone = 5, 60, 30, 5, 'Educational'
            elif sim_persona == 'Loyal Champions':
                w_email, w_social, w_search, w_sms, sim_tone = 65, 5, 10, 20, 'Professional'
            elif sim_persona == 'Price-Sensitive Bargain Hunters':
                w_email, w_social, w_search, w_sms, sim_tone = 20, 10, 10, 60, 'Urgency-based'
            else:
                w_email, w_social, w_search, w_sms, sim_tone = 5, 25, 65, 5, 'Professional'
            
            # Simple rerun hack to force Streamlit updates
            st.rerun()

    with icol2:
        st.subheader("🔮 Predictive Output Outcomes")
        
        # Calculate outputs
        w_dict = {'Email': w_email, 'Social Media': w_social, 'Search Engine': w_search, 'SMS': w_sms}
        pred = AnalyticsEngine.run_campaign_prediction(sim_budget, sim_persona, sim_tone, w_dict)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Expected ROI", f"{pred['roi']}x")
            st.metric("Estimated Revenue", f"${pred['revenue']:,}")
            st.metric("Conversions", f"{pred['conversions']}")
        with col2:
            st.metric("Est. CPA", f"${pred['cpa']}")
            st.metric("Predicted Reach", f"{pred['reach']:,}")
            st.metric("Composite CTR", f"{pred['ctr']}%")

        # Conversion efficiency bars
        st.markdown("#### Predicted Efficiency Ratios")
        st.
        write("Click-Through Rate (CTR)")
        st.progress(min(pred['ctr'] / 22.0, 1.0))
        st.write("Conversion Rate")
        st.progress(min(pred['conv_rate'] / 15.0, 1.0))

        st.info("💡 Pro Tip: Optimize budget distribution or change the Creative Voice to increase conversion lifts.")

# ----------------- TAB 4: GENAI COPILOT -----------------
with tab4:
    st.header("✨ GenAI Copywriting Copilot (GPT-4)")
    st.markdown("Use GPT-4 to generate highly customized, persona-targeted creative copy.")

    # Ingestion Form
    with st.form("gen_copy_form"):
        prod_brief = st.text_area("Product Brief & Offer Specifics", value="Smart active noise-canceling headphones with 35 hours battery life")
        
        col1, col2 = st.columns(2)
        target_channel = col1.selectbox("Publishing Channel", options=['Email', 'Social Media', 'SMS'])
        target_seg = col2.selectbox("Audience Cohort", options=['Loyal Champions', 'Tech Enthusiasts', 'Price-Sensitive Bargain Hunters', 'New Explorers'])
        
        submit_btn = st.form_submit_button("Generate Copywriting Suggestions")

    if submit_btn:
        with st.spinner("Querying GPT-4 Engine..."):
            copy = copilot.generate_marketing_copy(prod_brief, target_channel, target_seg)
            
        col1, col2 = st.columns([3, 2])
        with col1:
            st.subheader("📝 AI Output Copy")
            st.markdown(f"**Headline / Subject:**")
            st.info(copy['headline'])
            st.markdown(f"**Body Copy Message:**")
            st.code(copy['body'], language="text")
            st.markdown(f"**Call To Action (CTA):**")
            st.warning(copy['cta'])
        with col2:
            st.subheader("💡 Behavioral Rationale")
            st.success(copy['reasoning'])

# ----------------- TAB 5: NLP SENTIMENT -----------------
with tab5:
    st.header("💬 Feedback Sentiment Analytics (NLP)")

    # Read records from DB
    cursor = db.get_connection().cursor()
    cursor.execute("SELECT timestamp, source, username, text, sentiment, score, topics FROM feedback ORDER BY id DESC")
    feedback_rows = cursor.fetchall()
    
    feed_cols = ['Time', 'Source', 'Username', 'Comment Text', 'Sentiment', 'Score', 'Topics']
    df_feed = pd.DataFrame(feedback_rows, columns=feed_cols)

    # NLP stats summary
    pos_count = len(df_feed[df_feed['Sentiment'] == 'positive'])
    neu_count = len(df_feed[df_feed['Sentiment'] == 'neutral'])
    neg_count = len(df_feed[df_feed['Sentiment'] == 'negative'])
    avg_score = df_feed['Score'].mean()

    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("📊 Sentiment Distribution")
        fig_pie = px.pie(
            values=[pos_count, neu_count, neg_count], 
            names=['Positive', 'Neutral', 'Negative'],
            color=['Positive', 'Neutral', 'Negative'],
            color_discrete_map={'Positive':'#10b981', 'Neutral':'#f59e0b', 'Negative':'#ef4444'}
        )
        fig_pie.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_pie, use_container_width=True)
        
        st.metric("Avg Sentiment Score", f"{avg_score:+.2f}")

    with col2:
        st.subheader("🧪 NLP Sandbox Testing")
        
        with st.form("nlp_form"):
            new_user = st.text_input("Username", value="@user_1234")
            new_source = st.selectbox("Feedback Channel", options=['Twitter', 'App Store', 'Google Reviews', 'Support Chat'])
            new_text = st.text_input("Review Text", placeholder="Paste or type customer product feedback here...")
            nlp_btn = st.form_submit_button("Analyze & Save to DB")
            
        if nlp_btn and new_text.strip():
            # Run local sentiment analyzer
            res = AnalyticsEngine.analyze_sentiment_local(new_text)
            
            # Save to database
            insert_query = "INSERT INTO feedback (timestamp, source, username, text, sentiment, score, topics) VALUES (?, ?, ?, ?, ?, ?, ?)"
            if db.use_oracle:
                insert_query = "INSERT INTO feedback (timestamp, source, username, text, sentiment, score, topics) VALUES (:1, :2, :3, :4, :5, :6, :7)"
                
            db.execute_query(insert_query, (
                'Just now',
                new_source,
                new_user,
                new_text,
                res['sentiment'],
                res['score'],
                res['topics']
            ))
            
            st.success(f"Review added! Calculated Sentiment: {res['sentiment'].upper()} (Score: {res['score']:+.2f})")
            st.rerun()

    st.subheader("📰 Recent Customer Feedback Feed")
    
    # Custom display list for readability
    for idx, row in df_feed.iterrows():
        sentiment_style = "badge-positive"
        if row['Sentiment'] == 'neutral':
            sentiment_style = "badge-neutral"
        elif row['Sentiment'] == 'negative':
            sentiment_style = "badge-negative"
            
        st.markdown(f"""
            <div style="border: 1px solid rgba(255,255,255,0.04); padding:16px; border-radius:8px; margin-bottom:12px; background-color:#12162633;">
                <div style="display:flex; justify-content:space-between;">
                    <strong>{row['Username']}</strong>
                    <span class="{sentiment_style}">{row['Sentiment'].upper()} ({row['Score']:+.2f})</span>
                </div>
                <p style="margin:8px 0; color:#94a3b8; font-size:0.9rem;">"{row['Comment Text']}"</p>
                <div style="display:flex; gap:6px; font-size:0.75rem; color:#06b6d4;">
                    {', '.join(['#' + t.strip() for t in row['Topics'].split(',') if t.strip()])}
                </div>
            </div>
        """, unsafe_allow_html=True)
