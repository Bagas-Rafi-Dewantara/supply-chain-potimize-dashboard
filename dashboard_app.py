# dashboard_app.py - Kinetic Command Supply Chain Center
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from datetime import date

# --- 1. Page Configuration ---
st.set_page_config(
    layout="wide", 
    page_title="SCM | Supply Chain Command Center", 
    page_icon="🌐",
    initial_sidebar_state="expanded"
)

# --- 2. Advanced Custom Theming (CSS) ---
st.markdown("""
    <style>
    /* Global Background & Typography */
    .stApp {
        background-color: #1A1A1A;
        color: #F2E2E2;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #131313 !important;
        border-right: 1px solid rgba(255, 36, 0, 0.2);
    }
    
    /* Metric Card Styling */
    div[data-testid="metric-container"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 20px;
        border-radius: 12px;
        transition: all 0.3s ease;
    }
    div[data-testid="metric-container"]:hover {
        border: 1px solid rgba(255, 36, 0, 0.4);
        background: rgba(255, 36, 0, 0.02);
    }
    
    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: transparent;
        border-bottom: 2px solid transparent;
        color: #888888;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #F2E2E2;
    }
    .stTabs [aria-selected="true"] {
        color: #FF2400 !important;
        border-bottom: 2px solid #FF2400 !important;
    }

    /* Custom Header & Subtitles */
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        letter-spacing: -0.05rem;
        color: #F2E2E2;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        color: #888888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    
    /* Alerts & Success */
    .stAlert {
        background-color: rgba(255, 36, 0, 0.1) !important;
        color: #FF2400 !important;
        border: 1px solid rgba(255, 36, 0, 0.3) !important;
    }
    div[data-testid="stNotificationSuccess"] {
        background-color: rgba(40, 167, 69, 0.1) !important;
        color: #28a745 !important;
        border: 1px solid rgba(40, 167, 69, 0.3) !important;
    }
    
    /* Plotly Backgrounds */
    .js-plotly-plot .plotly .main-svg {
        background: transparent !important;
    }
    
    /* DataFrame/Table styling override for dark theme */
    div[data-testid="stDataFrame"] {
        background-color: transparent;
    }

    /* Insight card */
    .insight-card {
        background: rgba(255, 36, 0, 0.05);
        border: 1px solid rgba(255, 36, 0, 0.18);
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
        font-size: 0.88rem;
        color: #F2E2E2;
        line-height: 1.6;
    }
    .insight-card b { color: #FF2400; }

    /* Neutral insight card */
    .insight-card-neutral {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
        font-size: 0.88rem;
        color: #F2E2E2;
        line-height: 1.6;
    }
    .insight-card-neutral b { color: #FFB85F; }

    /* Good insight card */
    .insight-card-good {
        background: rgba(40, 167, 69, 0.05);
        border: 1px solid rgba(40, 167, 69, 0.18);
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
        font-size: 0.88rem;
        color: #F2E2E2;
        line-height: 1.6;
    }
    .insight-card-good b { color: #28a745; }
    </style>
""", unsafe_allow_html=True)

# --- 3. Configuration & Data Loading ---
DASHBOARD_DATA_PATH = 'dashboard_data/'
SOURCE_DATA_PATH = 'data/'

@st.cache_data
def load_data(file_path, parse_dates=None, id_columns=None):
    if not os.path.exists(file_path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(file_path, parse_dates=parse_dates)
        if id_columns:
            for col in id_columns:
                if col in df.columns:
                    df[col] = df[col].astype(str)
        return df
    except Exception as e:
        return pd.DataFrame()

with st.spinner("Synchronizing Network..."):
    forecasts_df = load_data(os.path.join(DASHBOARD_DATA_PATH, 'fact_demand_forecasts.csv'), parse_dates=['forecast_date'], id_columns=['product_id', 'location_id'])
    if not forecasts_df.empty: forecasts_df.rename(columns={'forecast_date': 'ds', 'forecasted_units': 'yhat'}, inplace=True)

    metrics_df = load_data(os.path.join(DASHBOARD_DATA_PATH, 'metrics_forecast_accuracy.csv'), id_columns=['product_id', 'location_id'])
    
    historical_demand_df = load_data(os.path.join(SOURCE_DATA_PATH, 'demand.csv'), parse_dates=['date'], id_columns=['product_id', 'location_id'])
    if not historical_demand_df.empty: historical_demand_df.rename(columns={'date': 'ds', 'units_sold': 'y'}, inplace=True)

    products_df = load_data(os.path.join(SOURCE_DATA_PATH, 'dim_products.csv'), id_columns=['product_id'])
    locations_df = load_data(os.path.join(SOURCE_DATA_PATH, 'dim_locations.csv'), id_columns=['location_id'])
    suppliers_df = load_data(os.path.join(SOURCE_DATA_PATH, 'dim_suppliers.csv'), id_columns=['supplier_id'])

    inventory_df = load_data(os.path.join(DASHBOARD_DATA_PATH, 'inventory_insights.csv'), id_columns=['product_id', 'location_id'])
    purchases_df = load_data(os.path.join(SOURCE_DATA_PATH, 'fact_purchases.csv'), parse_dates=['order_date', 'delivery_date'], id_columns=['purchase_id', 'product_id', 'location_id', 'supplier_id'])

# --- 4. Data Preprocessing ---
if not products_df.empty:
    products_info = products_df[['product_id', 'product_name']].copy()
    if not forecasts_df.empty: forecasts_df = pd.merge(forecasts_df, products_info, on='product_id', how='left')
    if not historical_demand_df.empty: historical_demand_df = pd.merge(historical_demand_df, products_info, on='product_id', how='left')
    if not inventory_df.empty: inventory_df = pd.merge(inventory_df, products_info, on='product_id', how='left')
    if not purchases_df.empty: purchases_df = pd.merge(purchases_df, products_info, on='product_id', how='left')

if not suppliers_df.empty and not purchases_df.empty:
    suppliers_info = suppliers_df[['supplier_id', 'supplier_name']].copy()
    purchases_df = pd.merge(purchases_df, suppliers_info, on='supplier_id', how='left')

# Compute ABC classification if not already present
if not inventory_df.empty and 'abc_class' not in inventory_df.columns:
    if not historical_demand_df.empty:
        revenue_proxy = historical_demand_df.groupby('product_id')['y'].sum().reset_index()
        revenue_proxy.columns = ['product_id', 'total_units']
        revenue_proxy = revenue_proxy.sort_values('total_units', ascending=False)
        revenue_proxy['cum_pct'] = revenue_proxy['total_units'].cumsum() / revenue_proxy['total_units'].sum() * 100
        def _abc(row):
            if row['cum_pct'] <= 70: return 'A'
            elif row['cum_pct'] <= 90: return 'B'
            else: return 'C'
        revenue_proxy['abc_class'] = revenue_proxy.apply(_abc, axis=1)
        inventory_df = inventory_df.merge(revenue_proxy[['product_id', 'abc_class']], on='product_id', how='left')
        inventory_df['abc_class'] = inventory_df['abc_class'].fillna('C')

unique_locations = sorted(locations_df['location_id'].unique().tolist()) if not locations_df.empty else []

# --- 5. Sidebar: Command Controls ---
with st.sidebar:
    # 1. Header Utama & Deskripsi
    st.markdown("""
        <div style="padding-bottom: 15px;">
            <h1 style='color:#FF2400; margin-bottom: 5px; font-weight: 900; font-size: 2.1rem; line-height: 1.1; letter-spacing: -1px;'>
                Supply Chain<br>Dashboard
            </h1>
            <p style='color:#A0A0A0; font-size:0.85rem; line-height:1.4; font-weight: 400; margin-top: 10px;'>
                Real-time operational visibility and predictive inventory tracking network.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # 2. Dropdown Lokasi
    st.markdown("<p style='color:#F2E2E2; font-weight:600; font-size:13px; margin-bottom:5px;'>📍 OPERATIONAL SECTOR</p>", unsafe_allow_html=True)
    global_location = st.selectbox(
        "Sector", 
        options=['All Facilities'] + unique_locations,
        label_visibility="collapsed"
    )
    
    
    # 4. Tombol Aksi
    st.button("⚡ Run Diagnostics & Sync", type="primary", use_container_width=True)

horizon_days = 30

# Apply Global Filter
if global_location != 'All Facilities':
    if not historical_demand_df.empty: historical_demand_df = historical_demand_df[historical_demand_df['location_id'] == global_location]
    if not forecasts_df.empty: forecasts_df = forecasts_df[forecasts_df['location_id'] == global_location]
    if not inventory_df.empty: inventory_df = inventory_df[inventory_df['location_id'] == global_location]
    if not purchases_df.empty: purchases_df = purchases_df[purchases_df['location_id'] == global_location]

# --- 6. Main Viewport ---
st.markdown("<div class='main-header'>Supply Chain Command Center</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>Real-time network oversight & predictive demand modeling</div>", unsafe_allow_html=True)

tab_exec, tab_inv, tab_demand, tab_supplier = st.tabs([
    "📈 EXECUTIVE SUMMARY", 
    "📦 INVENTORY & ABC", 
    "🔮 DEMAND INTELLIGENCE", 
    "🚚 SUPPLIER QUALITY"
])

# Helper function for Plotly dark theme
def apply_kinetic_layout(fig):
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', 
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#888888'),
        xaxis=dict(showgrid=False, gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        margin=dict(t=40)
    )
    return fig

def insight_card(text, kind="alert"):
    cls = {"alert": "insight-card", "neutral": "insight-card-neutral", "good": "insight-card-good"}.get(kind, "insight-card")
    st.markdown(f"<div class='{cls}'>{text}</div>", unsafe_allow_html=True)

# ==========================================
# TAB 1: EXECUTIVE SUMMARY
# ==========================================
with tab_exec:
    # Calculate macro metrics
    total_sku = inventory_df.shape[0] if not inventory_df.empty else 0
    stockout_risk = inventory_df[inventory_df['inventory_status'] == 'Out of Stock'].shape[0] if not inventory_df.empty else 0
    overstock_risk = inventory_df[inventory_df['inventory_status'] == 'Overstock'].shape[0] if not inventory_df.empty else 0
    avg_otd = (purchases_df['on_time_delivery'].mean() * 100) if not purchases_df.empty else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("TOTAL ACTIVE SKUs", f"{total_sku:,}")
    m2.metric("CRITICAL STOCKOUTS", stockout_risk, "Action Req.", delta_color="inverse")
    m3.metric("OVERSTOCK RISK", overstock_risk, "Alert", delta_color="inverse")
    m4.metric("GLOBAL ON-TIME DELIVERY", f"{avg_otd:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)
    
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.markdown("#### 30-Day Demand Projection vs Historical")
        if not historical_demand_df.empty and not forecasts_df.empty:
            hist_vol = historical_demand_df.groupby('ds')['y'].sum().reset_index().tail(30)
            fore_vol = forecasts_df.groupby('ds')['yhat'].sum().reset_index().head(30)
            
            fig_macro_trend = go.Figure()
            fig_macro_trend.add_trace(go.Bar(x=hist_vol['ds'], y=hist_vol['y'], name='Historical', marker_color='#333333'))
            fig_macro_trend.add_trace(go.Scatter(x=fore_vol['ds'], y=fore_vol['yhat'], mode='lines+markers', name='Forecast', line=dict(color='#FF2400', width=3)))
            
            fig_macro_trend = apply_kinetic_layout(fig_macro_trend)
            st.plotly_chart(fig_macro_trend, use_container_width=True)

    with col_right:
        st.markdown("#### Inventory Health")
        if not inventory_df.empty:
            health_counts = inventory_df['inventory_status'].value_counts().reset_index()
            health_counts.columns = ['Status', 'Count']
            
            color_map = {
                'Optimal': '#F2E2E2', 
                'Reorder Needed': '#FFB85F', 
                'Critical': '#FF2400', 
                'Critical (Below Safety Stock)': '#FF2400',
                'Out of Stock': '#990000', 
                'Overstock': '#555555',
                'Potential Overstock': '#555555'
            }
            
            fig_health = px.pie(health_counts, names='Status', values='Count', hole=0.6,
                                color='Status', color_discrete_map=color_map)
            
            fig_health = apply_kinetic_layout(fig_health)
            fig_health.update_layout(showlegend=True, legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5))
            st.plotly_chart(fig_health, use_container_width=True)

    # ── INSIGHT BLOCK: Executive Auto-Commentary ──────────────────────────
    st.markdown("---")
    st.markdown("#### Command Intelligence")

    if not inventory_df.empty and not purchases_df.empty:
        total = len(inventory_df)
        pct_oos    = stockout_risk / total * 100 if total else 0
        pct_crit   = inventory_df[inventory_df['inventory_status'].str.contains('Critical', na=False)].shape[0] / total * 100 if total else 0
        pct_opt    = inventory_df[inventory_df['inventory_status'] == 'Optimal'].shape[0] / total * 100 if total else 0

        b1, b2 = st.columns(2)
        with b1:
            if pct_oos > 5:
                insight_card(f"<b>Stockout Exposure:</b> {pct_oos:.1f}% of SKU-locations are Out of Stock. Above the 5% critical threshold. Immediate replenishment deployment recommended.", "alert")
            else:
                insight_card(f"<b>Stockout Exposure:</b> Only {pct_oos:.1f}% of SKU-locations are Out of Stock. Within the acceptable 5% floor.", "good")

            if avg_otd < 85:
                insight_card(f"<b>Delivery Reliability:</b> OTD rate is {avg_otd:.1f}%, below the 85% SLA baseline. Supplier review recommended.", "alert")
            elif avg_otd < 90:
                insight_card(f"<b>Delivery Reliability:</b> OTD rate is {avg_otd:.1f}%, near the 90% target. Monitor closely.", "neutral")
            else:
                insight_card(f"<b>Delivery Reliability:</b> OTD rate is {avg_otd:.1f}%, exceeding the 90% target.", "good")

        with b2:
            if pct_crit > 10:
                insight_card(f"<b>Critical Stock:</b> {pct_crit:.1f}% of positions are below Safety Stock levels. High stockout risk in next {int(suppliers_df['lead_time_days'].mean()) if not suppliers_df.empty else 7} days.", "alert")
            else:
                insight_card(f"<b>Critical Stock:</b> {pct_crit:.1f}% of positions are below Safety Stock. Risk is manageable.", "good")

            insight_card(f"<b>Fleet Health:</b> {pct_opt:.1f}% of all SKU-locations are at Optimal inventory levels.", "neutral")

    # ── Demand Momentum ──────────────────────────────────────────────────
    if not historical_demand_df.empty:
        st.markdown("#### Demand Momentum: Week-over-Week Change by Category")
        if not products_df.empty:
            demand_cat = historical_demand_df.merge(products_df[['product_id','category']], on='product_id', how='left')
            demand_cat['week'] = demand_cat['ds'].dt.to_period('W').apply(lambda r: r.start_time)
            weekly = demand_cat.groupby(['week','category'])['y'].sum().reset_index()
            last2 = weekly.groupby('category').tail(2)
            wow = last2.groupby('category').apply(
                lambda g: (g.iloc[-1]['y'] - g.iloc[0]['y']) / (g.iloc[0]['y'] + 1) * 100
            ).reset_index()
            wow.columns = ['category', 'wow_change']
            wow = wow.sort_values('wow_change')

            fig_wow = go.Figure(go.Bar(
                x=wow['category'],
                y=wow['wow_change'],
                marker_color=['#FF2400' if v < 0 else '#28a745' for v in wow['wow_change']],
                text=[f"{v:+.1f}%" for v in wow['wow_change']],
                textposition='outside',
                textfont=dict(color='#F2E2E2')
            ))
            fig_wow = apply_kinetic_layout(fig_wow)
            fig_wow.update_layout(yaxis_title="WoW Change (%)", height=280, margin=dict(t=10, b=10))
            st.plotly_chart(fig_wow, use_container_width=True)

            top_up = wow[wow['wow_change'] > 0].tail(1)
            top_dn = wow[wow['wow_change'] < 0].head(1)
            if not top_up.empty:
                insight_card(f"<b>Fastest Growing:</b> <b>{top_up.iloc[0]['category']}</b> is up <b>{top_up.iloc[0]['wow_change']:+.1f}%</b> WoW. Consider pre-positioning stock.", "good")
            if not top_dn.empty:
                insight_card(f"<b>Sharpest Decline:</b> <b>{top_dn.iloc[0]['category']}</b> is down <b>{top_dn.iloc[0]['wow_change']:+.1f}%</b> WoW. Watch for accumulating overstock.", "alert")


# ==========================================
# TAB 2: INVENTORY & ABC ANALYSIS
# ==========================================
with tab_inv:
    st.markdown("### Strategic Asset Positioning (ABC Analysis)")
    st.markdown("<p class='sub-header'>Applying the Pareto Principle: Prioritizing capital allocation to Class A items.</p>", unsafe_allow_html=True)
    
    if not inventory_df.empty and 'abc_class' in inventory_df.columns:

        # ── INSIGHT: ABC summary KPIs ──────────────────────────────────────
        abc_counts = inventory_df['abc_class'].value_counts()
        n_a = abc_counts.get('A', 0)
        n_b = abc_counts.get('B', 0)
        n_c = abc_counts.get('C', 0)
        total_inv = len(inventory_df)

        ka, kb, kc, ke = st.columns(4)
        ka.metric("Class A SKUs", n_a, f"{n_a/total_inv*100:.0f}% of portfolio", help="High-velocity, high-value. Requires tightest control.")
        kb.metric("Class B SKUs", n_b, f"{n_b/total_inv*100:.0f}% of portfolio")
        kc.metric("Class C SKUs", n_c, f"{n_c/total_inv*100:.0f}% of portfolio")
        
        a_unhealthy = inventory_df[(inventory_df['abc_class']=='A') & 
                                    (~inventory_df['inventory_status'].isin(['Optimal']))].shape[0]
        ke.metric("Class A At-Risk", a_unhealthy, 
                  "Needs attention" if a_unhealthy > 0 else "All healthy",
                  delta_color="inverse" if a_unhealthy > 0 else "normal")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── ABC Stock Value Distribution ───────────────────────────────────
        if not historical_demand_df.empty and not products_df.empty:
            revenue_by_abc = (
                historical_demand_df
                .merge(products_df[['product_id','unit_cost']], on='product_id', how='left')
                .merge(inventory_df[['product_id','abc_class']].drop_duplicates(), on='product_id', how='left')
            )
            revenue_by_abc['revenue'] = revenue_by_abc['y'] * revenue_by_abc['unit_cost']
            abc_rev = revenue_by_abc.groupby('abc_class')['revenue'].sum().reset_index()
            abc_rev['pct'] = abc_rev['revenue'] / abc_rev['revenue'].sum() * 100

            col_abc1, col_abc2 = st.columns([1, 2])
            with col_abc1:
                st.markdown("#### Revenue Concentration")
                fig_abc_pie = px.pie(abc_rev, names='abc_class', values='revenue',
                                     color='abc_class',
                                     color_discrete_map={'A':'#FF2400','B':'#FFB85F','C':'#555555'},
                                     hole=0.55)
                fig_abc_pie = apply_kinetic_layout(fig_abc_pie)
                fig_abc_pie.update_layout(showlegend=True, height=260, margin=dict(t=0,b=0,l=0,r=0))
                st.plotly_chart(fig_abc_pie, use_container_width=True)

                for _, row in abc_rev.sort_values('abc_class').iterrows():
                    cls_color = {'A':'#FF2400','B':'#FFB85F','C':'#888888'}.get(row['abc_class'],'#888')
                    st.markdown(f"<span style='color:{cls_color};font-weight:700;'>Class {row['abc_class']}</span>"
                                f" → <span style='color:#F2E2E2;'>{row['pct']:.1f}% of revenue</span>",
                                unsafe_allow_html=True)

            with col_abc2:
                st.markdown("#### Stock Status by ABC Class")
                status_abc = inventory_df.groupby(['abc_class','inventory_status']).size().reset_index(name='count')
                color_map_status = {
                    'Optimal':'#F2E2E2','Reorder Needed':'#FFB85F',
                    'Critical (Below Safety Stock)':'#FF2400','Out of Stock':'#990000',
                    'Potential Overstock':'#555555'
                }
                fig_stacked = px.bar(status_abc, x='abc_class', y='count', color='inventory_status',
                                     color_discrete_map=color_map_status,
                                     labels={'count':'SKU-Locations','abc_class':'ABC Class','inventory_status':'Status'})
                fig_stacked = apply_kinetic_layout(fig_stacked)
                fig_stacked.update_layout(height=260, barmode='stack', legend=dict(orientation='h', y=-0.35))
                fig_stacked.update_traces(marker_line_width=0)
                st.plotly_chart(fig_stacked, use_container_width=True)

        # ── Auto-Insights ──────────────────────────────────────────────────
        st.markdown("#### ABC Intelligence Briefing")
        icol1, icol2 = st.columns(2)
        with icol1:
            if a_unhealthy > 0:
                insight_card(f"<b>{a_unhealthy} Class A SKUs</b> are not at Optimal levels. These represent your highest-velocity items. Stockouts here have disproportionate revenue impact.", "alert")
            else:
                insight_card("<b>All Class A SKUs</b> are at Optimal inventory levels. Highest-value assets are protected.", "good")

            c_overstock = inventory_df[(inventory_df['abc_class']=='C') & 
                                        (inventory_df['inventory_status'].str.contains('Overstock', na=False))].shape[0]
            if c_overstock > 0:
                insight_card(f"<b>{c_overstock} Class C SKUs</b> show Overstock risk. Low-value, slow-moving items. Consider markdown or reallocation to free up working capital.", "neutral")

        with icol2:
            if not abc_rev.empty:
                top_cls = abc_rev.sort_values('pct', ascending=False).iloc[0]
                insight_card(f"<b>Pareto Concentration:</b> Class {top_cls['abc_class']} drives <b>{top_cls['pct']:.1f}%</b> of total demand value. "
                             f"Justify tighter cycle counts and higher service-level targets for this class.", "neutral")
            
            avg_stock_a = inventory_df[inventory_df['abc_class']=='A']['current_stock'].mean()
            avg_rop_a   = inventory_df[inventory_df['abc_class']=='A']['reorder_point'].mean()
            if not np.isnan(avg_stock_a) and not np.isnan(avg_rop_a):
                cover_ratio = avg_stock_a / avg_rop_a if avg_rop_a > 0 else 0
                card_type = "good" if cover_ratio >= 1.2 else "alert"
                insight_card(f"<b>Class A Coverage Ratio:</b> Avg stock is <b>{cover_ratio:.2f}×</b> the Reorder Point. "
                             f"{'Healthy buffer.' if cover_ratio >= 1.2 else 'Dangerously close to ROP. Accelerate replenishment.'}", card_type)

        st.markdown("---")

        # --- 1. ACTION ITEMS (DITARUH PALING ATAS) ---
        st.markdown("#### Action Items for Class A")
        class_a_critical = inventory_df[(inventory_df['abc_class'] == 'A') & (inventory_df['inventory_status'].isin(['Critical', 'Out of Stock', 'Critical (Below Safety Stock)']))]
        if not class_a_critical.empty:
            st.error(f"**{len(class_a_critical)} Class A items are at risk!**")
            display_cols = ['product_name','current_stock','inventory_status','reorder_point','safety_stock']
            display_cols = [c for c in display_cols if c in class_a_critical.columns]
            st.dataframe(class_a_critical[display_cols], hide_index=True, use_container_width=True)
        else:
            st.success("All Class A items are healthy.")
            
        st.markdown("---")

        # --- 2. MATRIKS TREEMAP ---
        st.markdown("#### ABC Distribution Matrix")
        
        abc_summary = inventory_df.groupby(['abc_class', 'product_name'])['current_stock'].sum().reset_index()
        abc_summary = abc_summary[abc_summary['current_stock'] > 0]
        
        if not abc_summary.empty:
            colors = {'A': '#FF2400', 'B': '#FFB85F', 'C': '#555555'}
            
            for cls in ['A', 'B', 'C']:
                df_cls = abc_summary[abc_summary['abc_class'] == cls]
                
                if not df_cls.empty:
                    st.markdown(f"<div style='color:{colors[cls]}; font-weight:800; font-size:16px; margin-top:20px; margin-bottom:5px; letter-spacing: 1px;'>CLASS {cls}</div>", unsafe_allow_html=True)
                    
                    fig_treemap = px.treemap(
                        df_cls, 
                        path=['product_name'], 
                        values='current_stock'
                    )
                    
                    fig_treemap.update_traces(
                        marker=dict(colors=[colors[cls]] * len(df_cls), line=dict(width=3, color='#1A1A1A')),
                        textinfo="label+value",
                        textfont=dict(family="Inter", size=14, color="#FFFFFF"), 
                        hovertemplate="<b>%{label}</b><br>Stock: %{value}<extra></extra>"
                    )
                    
                    fig_treemap = apply_kinetic_layout(fig_treemap)
                    fig_treemap.update_layout(
                        margin=dict(t=0, l=0, r=0, b=0),
                        height=500
                    )
                    
                    st.plotly_chart(fig_treemap, use_container_width=True)
        
        st.markdown("---")
        
        # --- 3. FULL INVENTORY LEDGER ---
        st.markdown("#### Full Inventory Ledger")

        # Build ledger from ALL inventory rows (not filtered subset)
        ledger_cols = ['abc_class', 'product_name', 'location_id', 'inventory_status',
                       'current_stock', 'reorder_point', 'safety_stock', 'reorder_quantity']
        ledger_cols = [c for c in ledger_cols if c in inventory_df.columns]
        df_ledger = inventory_df[ledger_cols].copy().sort_values(['abc_class', 'inventory_status'])
        df_ledger = df_ledger.reset_index(drop=True)

        # Rename for display
        rename_map = {
            'abc_class': 'Class', 'product_name': 'Product', 'location_id': 'Location',
            'inventory_status': 'Status', 'current_stock': 'Stock',
            'reorder_point': 'ROP', 'safety_stock': 'Safety Stock', 'reorder_quantity': 'Order Qty'
        }
        df_ledger.rename(columns=rename_map, inplace=True)

        # Status color map applied via pandas Styler only (no column_config mixing)
        def style_status(val):
            if val == 'Optimal':                        return 'color: #00CC66; font-weight: 600;'
            elif val == 'Reorder Needed':               return 'color: #FFB85F; font-weight: 600;'
            elif 'Critical' in str(val):                return 'color: #FF2400; font-weight: 600;'
            elif val == 'Out of Stock':                 return 'color: #990000; font-weight: 600;'
            elif 'Overstock' in str(val):               return 'color: #888888; font-weight: 600;'
            return ''

        def style_class(val):
            colors = {'A': 'color: #FF2400; font-weight: 700;',
                      'B': 'color: #FFB85F; font-weight: 700;',
                      'C': 'color: #888888; font-weight: 700;'}
            return colors.get(val, '')

        styled = df_ledger.style
        if 'Status' in df_ledger.columns:
            try:
                styled = styled.map(style_status, subset=['Status'])
            except AttributeError:
                styled = styled.applymap(style_status, subset=['Status'])
        if 'Class' in df_ledger.columns:
            try:
                styled = styled.map(style_class, subset=['Class'])
            except AttributeError:
                styled = styled.applymap(style_class, subset=['Class'])

        # Render without column_config to avoid Styler conflict; show all rows via height
        st.dataframe(
            styled,
            use_container_width=True,
            hide_index=True,
            height=min(35 * len(df_ledger) + 38, 600),  # auto-size, cap at 600px
        )
    else:
        st.warning("ABC Classification data not found.")


# ==========================================
# TAB 3: DEMAND INTELLIGENCE
# ==========================================
with tab_demand:
    st.markdown("### Micro-Level Demand Forecasting")
    
    unique_prods = sorted(historical_demand_df['product_id'].unique()) if not historical_demand_df.empty else []
    sel_prod = st.selectbox("Select Product for Drill-down Forecast", options=unique_prods)
    
    if sel_prod and not historical_demand_df.empty and not forecasts_df.empty:
        prod_hist = historical_demand_df[historical_demand_df['product_id'] == sel_prod].sort_values('ds')
        prod_fore = forecasts_df[forecasts_df['product_id'] == sel_prod].sort_values('ds')
        prod_metrics = metrics_df[(metrics_df['product_id'] == sel_prod)] if not metrics_df.empty else pd.DataFrame()

        if not prod_metrics.empty:
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            mape_val = prod_metrics[prod_metrics['Metric'] == 'MAPE']['Value'].values
            rmse_val = prod_metrics[prod_metrics['Metric'] == 'RMSE']['Value'].values
            mae_val  = prod_metrics[prod_metrics['Metric'] == 'MAE']['Value'].values
            
            if len(mape_val) > 0 and not np.isnan(mape_val[0]):
                m_col1.metric("Model MAPE", f"{mape_val[0]:.2f}%", 
                              delta="High Risk" if mape_val[0] > 40 else "Reliable", delta_color="inverse")
                m_col4.metric("Forecast Accuracy", f"{max(0,100-mape_val[0]):.1f}%")
            if len(rmse_val) > 0 and not np.isnan(rmse_val[0]):
                m_col2.metric("RMSE (Units)", f"{rmse_val[0]:.2f}")
            if len(mae_val) > 0 and not np.isnan(mae_val[0]):
                m_col3.metric("MAE (Units)", f"{mae_val[0]:.2f}")

        # ── Demand trend last 90 days vs forecast ──────────────────────────
        fig_forecast = go.Figure()
        fig_forecast.add_trace(go.Scatter(x=prod_hist['ds'], y=prod_hist['y'], mode='lines', name='Actual Sales', line=dict(color='#888888')))
        fig_forecast.add_trace(go.Scatter(x=prod_fore['ds'], y=prod_fore['yhat'], mode='lines', name='Prophet Forecast', line=dict(color='#FF2400', dash='dot', width=3)))
        
        if 'yhat_lower' in prod_fore.columns and 'yhat_upper' in prod_fore.columns:
            fig_forecast.add_trace(go.Scatter(
                x=pd.concat([prod_fore['ds'], prod_fore['ds'].iloc[::-1]]),
                y=pd.concat([prod_fore['yhat_upper'], prod_fore['yhat_lower'].iloc[::-1]]),
                fill='toself', fillcolor='rgba(255, 36, 0, 0.1)', line=dict(color='rgba(255,255,255,0)'),
                name='Confidence Interval', showlegend=True
            ))

        if not prod_hist.empty:
            cutoff_str = prod_hist['ds'].max().strftime("%Y-%m-%d")
            fig_forecast.add_shape(type="line", x0=cutoff_str, x1=cutoff_str,
                                   y0=0, y1=1, yref="paper",
                                   line=dict(color="#FFB85F", width=1, dash="dash"))
            fig_forecast.add_annotation(x=cutoff_str, y=1, yref="paper",
                                        text="Forecast Start", showarrow=False,
                                        xanchor="left", font=dict(color="#FFB85F", size=11))

        fig_forecast = apply_kinetic_layout(fig_forecast)
        pname = prod_hist['product_name'].iloc[0] if 'product_name' in prod_hist.columns and not prod_hist.empty else sel_prod
        fig_forecast.update_layout(title=f"Demand Trajectory: {pname}", hovermode="x unified", height=420)
        st.plotly_chart(fig_forecast, use_container_width=True)

        # ── NEW: Seasonality Decomposition ────────────────────────────────
        if len(prod_hist) > 60:
            sc1, sc2 = st.columns(2)

            with sc1:
                st.markdown("#### Weekly Demand Pattern")
                prod_hist_copy = prod_hist.copy()
                prod_hist_copy['weekday'] = prod_hist_copy['ds'].dt.day_name()
                wd_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
                wd_avg = prod_hist_copy.groupby('weekday')['y'].mean().reindex(wd_order).reset_index()
                wd_avg.columns = ['Weekday','Avg Units']
                peak_day = wd_avg.loc[wd_avg['Avg Units'].idxmax(), 'Weekday']
                fig_wd = px.bar(wd_avg, x='Weekday', y='Avg Units',
                                color='Avg Units',
                                color_continuous_scale=['#333333','#FF2400'])
                fig_wd.update_coloraxes(showscale=False)
                fig_wd.update_traces(marker_line_width=0)
                fig_wd = apply_kinetic_layout(fig_wd)
                fig_wd.update_layout(height=250, margin=dict(t=10,b=10))
                st.plotly_chart(fig_wd, use_container_width=True)
                insight_card(f"<b>Peak Day:</b> Demand is highest on <b>{peak_day}</b>. Pre-position stock by the preceding day to avoid intraday shortages.", "neutral")

            with sc2:
                st.markdown("#### Monthly Seasonality Index")
                prod_hist_copy['month'] = prod_hist_copy['ds'].dt.month
                monthly_avg = prod_hist_copy.groupby('month')['y'].mean()
                global_avg = monthly_avg.mean()
                seas_idx = (monthly_avg / global_avg * 100).reset_index()
                seas_idx.columns = ['Month','Index']
                month_names = {1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',
                               7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}
                seas_idx['Month'] = seas_idx['Month'].map(month_names)
                fig_seas = px.bar(seas_idx, x='Month', y='Index',
                                  color='Index',
                                  color_continuous_scale=['#333333','#FF2400'])
                fig_seas.update_coloraxes(showscale=False)
                fig_seas.update_traces(marker_line_width=0)
                fig_seas.add_hline(y=100, line_dash="dash", line_color="#555555",
                                   annotation_text="Baseline 100", annotation_font_color="#888888")
                fig_seas = apply_kinetic_layout(fig_seas)
                fig_seas.update_layout(height=250, margin=dict(t=10,b=10), yaxis_title="Seasonality Index")
                st.plotly_chart(fig_seas, use_container_width=True)
                peak_month = seas_idx.loc[seas_idx['Index'].idxmax(), 'Month']
                peak_idx   = seas_idx['Index'].max()
                insight_card(f"<b>Peak Month:</b> <b>{peak_month}</b> shows a seasonality index of <b>{peak_idx:.0f}</b> (100 = average). "
                             f"Build safety stock {int(suppliers_df['lead_time_days'].mean()) if not suppliers_df.empty else 7}+ days ahead of this window.", "neutral")

        # ── NEW: 30-day Demand Forecast Summary ───────────────────────────
        if not prod_fore.empty:
            st.markdown("#### 30-Day Forward Demand Summary")
            fore_30 = prod_fore.head(30)
            total_30 = int(fore_30['yhat'].sum())
            avg_30   = fore_30['yhat'].mean()
            trend_slope = (fore_30['yhat'].iloc[-1] - fore_30['yhat'].iloc[0]) if len(fore_30) > 1 else 0

            f1, f2, f3 = st.columns(3)
            f1.metric("Total Forecasted Units (30d)", f"{total_30:,}")
            f2.metric("Avg Daily Forecast", f"{avg_30:.1f} units")
            f3.metric("Forecast Trend", f"{'↑' if trend_slope > 0 else '↓'} {abs(trend_slope):.1f} units/period",
                      delta=f"{'Uptrend' if trend_slope > 0 else 'Downtrend'}", 
                      delta_color="normal" if trend_slope > 0 else "inverse")

            if trend_slope > avg_30 * 0.1:
                insight_card(f"<b>Accelerating Demand:</b> Forecast trend is rising at <b>{trend_slope:.1f} units</b> over the 30-day window. "
                             f"Consider increasing reorder quantity by 10–15% to absorb growth.", "neutral")
            elif trend_slope < -avg_30 * 0.1:
                insight_card(f"<b>Decelerating Demand:</b> Forecast trend is declining. Avoid over-ordering. "
                             f"Current inventory may last longer than the reorder period suggests.", "alert")
            else:
                insight_card(f"<b>Stable Demand:</b> Forecast is flat over 30 days. Standard replenishment cycles apply.", "good")

            # Confidence width analysis
            if 'yhat_lower' in prod_fore.columns:
                avg_width = (fore_30['yhat_upper'] - fore_30['yhat_lower']).mean()
                insight_card(f"<b>Forecast Uncertainty:</b> Avg 90% confidence band width = <b>{avg_width:.0f} units/day</b>. "
                             f"{'Wide band. Add extra safety stock buffer.' if avg_width > avg_30 * 0.5 else 'Narrow band. Model is confident in this range.'}", 
                             "alert" if avg_width > avg_30 * 0.5 else "good")


# ==========================================
# TAB 4: SUPPLIER QUALITY
# ==========================================
with tab_supplier:
    st.markdown("### Vendor Quality & Reliability Matrix")
    
    if not purchases_df.empty:
        purchases_df['actual_lead_days'] = (purchases_df['delivery_date'] - purchases_df['order_date']).dt.days

        sup_agg = purchases_df.groupby('supplier_name').agg(
            total_orders=('purchase_id', 'count'),
            on_time_rate=('on_time_delivery', 'mean'),
            avg_lead_time=('actual_lead_days', 'mean'),
            total_spend=('unit_price', lambda x: (x * purchases_df.loc[x.index, 'ordered_quantity']).sum())
        ).reset_index()
        
        sup_agg['on_time_rate'] = sup_agg['on_time_rate'] * 100
        sup_agg['lead_time_variance'] = purchases_df.groupby('supplier_name')['actual_lead_days'].std().values

        # ── KPIs ──────────────────────────────────────────────────────────
        best_sup  = sup_agg.loc[sup_agg['on_time_rate'].idxmax(), 'supplier_name']
        worst_sup = sup_agg.loc[sup_agg['on_time_rate'].idxmin(), 'supplier_name']
        best_otd  = sup_agg['on_time_rate'].max()
        worst_otd = sup_agg['on_time_rate'].min()
        fleet_otd = purchases_df['on_time_delivery'].mean() * 100

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Fleet OTD Rate",    f"{fleet_otd:.1f}%")
        k2.metric("Best Supplier OTD", f"{best_otd:.1f}%", best_sup)
        k3.metric("Worst Supplier OTD",f"{worst_otd:.1f}%", worst_sup, delta_color="inverse")
        k4.metric("Total POs Analyzed",f"{len(purchases_df):,}")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<p class='sub-header'>Target: <b>Top Left</b> (Fast Delivery, High On-Time Rate).</p>", unsafe_allow_html=True)
        
        fig_scatter = px.scatter(sup_agg, x='avg_lead_time', y='on_time_rate', size='total_orders', 
                                 color='on_time_rate', hover_name='supplier_name',
                                 hover_data={'total_spend': ':.0f', 'lead_time_variance': ':.1f'},
                                 color_continuous_scale=['#FF2400', '#FFB85F', '#F2E2E2'],
                                 labels={'avg_lead_time': 'Avg Lead Time (Days)', 'on_time_rate': 'On-Time Delivery (%)'},
                                 title="Lead Time vs On-Time Delivery (Bubble = Volume)")
        
        fig_scatter.add_vline(x=sup_agg['avg_lead_time'].median(), line_dash="dash", line_color="#555555",
                              annotation_text=f"Median LT: {sup_agg['avg_lead_time'].median():.1f}d",
                              annotation_font_color="#888888")
        fig_scatter.add_hline(y=sup_agg['on_time_rate'].median(), line_dash="dash", line_color="#555555",
                              annotation_text=f"Median OTD: {sup_agg['on_time_rate'].median():.1f}%",
                              annotation_font_color="#888888")
        
        fig_scatter = apply_kinetic_layout(fig_scatter)
        fig_scatter.update_layout(height=400)
        st.plotly_chart(fig_scatter, use_container_width=True)

        # ── Quadrant auto-labels ───────────────────────────────────────────
        med_lt  = sup_agg['avg_lead_time'].median()
        med_otd = sup_agg['on_time_rate'].median()
        stars    = sup_agg[(sup_agg['avg_lead_time'] <= med_lt) & (sup_agg['on_time_rate'] >= med_otd)]
        laggards = sup_agg[(sup_agg['avg_lead_time'] > med_lt)  & (sup_agg['on_time_rate'] < med_otd)]

        ic1, ic2 = st.columns(2)
        with ic1:
            if not stars.empty:
                names = ", ".join(f"<b>{n}</b>" for n in stars['supplier_name'].tolist())
                insight_card(f"<b>Star Suppliers</b> (fast + reliable): {names}. Prioritise for Class A replenishment.", "good")
            if fleet_otd < 90:
                insight_card(f"Fleet OTD of <b>{fleet_otd:.1f}%</b> is below the 90% SLA target. Escalate with underperforming vendors.", "alert")
        with ic2:
            if not laggards.empty:
                names = ", ".join(f"<b>{n}</b>" for n in laggards['supplier_name'].tolist())
                insight_card(f"<b>Laggard Suppliers</b> (slow + unreliable): {names}. Consider dual-sourcing or penalty clauses.", "alert")

        st.markdown("---")

        # ── NEW: Lead Time Variance Bar ────────────────────────────────────
        st.markdown("#### Lead Time Reliability (Lower Variance = More Predictable)")
        sup_agg_sorted = sup_agg.sort_values('lead_time_variance', ascending=True)
        fig_var = go.Figure(go.Bar(
            y=sup_agg_sorted['supplier_name'],
            x=sup_agg_sorted['lead_time_variance'],
            orientation='h',
            marker_color=['#28a745' if v <= sup_agg['lead_time_variance'].median() else '#FF2400'
                          for v in sup_agg_sorted['lead_time_variance']],
            text=[f"σ={v:.1f}d" for v in sup_agg_sorted['lead_time_variance']],
            textposition='outside', textfont=dict(color='#F2E2E2')
        ))
        fig_var = apply_kinetic_layout(fig_var)
        fig_var.update_layout(height=300, xaxis_title="Std Dev of Lead Time (days)", yaxis_title="")
        st.plotly_chart(fig_var, use_container_width=True)

        most_consistent = sup_agg_sorted.iloc[0]
        insight_card(f"<b>Most Consistent Supplier:</b> <b>{most_consistent['supplier_name']}</b> has lead time σ = "
                     f"<b>{most_consistent['lead_time_variance']:.1f} days</b>. Lowest variance in the network, easiest to plan around. "
                     f"High variance suppliers force larger safety stock buffers.", "neutral")

        # ── NEW: Monthly OTD Trend ─────────────────────────────────────────
        st.markdown("#### OTD Trend Over Time (All Suppliers)")
        purchases_df['month'] = purchases_df['order_date'].dt.to_period('M').astype(str)
        monthly_otd = purchases_df.groupby('month')['on_time_delivery'].mean().reset_index()
        monthly_otd.columns = ['Month', 'OTD']
        monthly_otd['OTD_pct'] = monthly_otd['OTD'] * 100

        fig_otd_trend = go.Figure()
        fig_otd_trend.add_trace(go.Scatter(
            x=monthly_otd['Month'], y=monthly_otd['OTD_pct'],
            mode='lines+markers', name='Monthly OTD %',
            line=dict(color='#FF2400', width=2),
            marker=dict(size=5)
        ))
        fig_otd_trend.add_hline(y=90, line_dash="dash", line_color="#555555",
                                annotation_text="90% Target", annotation_font_color="#888888")
        fig_otd_trend = apply_kinetic_layout(fig_otd_trend)
        fig_otd_trend.update_layout(height=240, yaxis_title="OTD %", yaxis_range=[0, 105],
                                    xaxis=dict(tickangle=-45, showgrid=False, gridcolor='rgba(255,255,255,0.05)'))
        st.plotly_chart(fig_otd_trend, use_container_width=True)

        recent_otd = monthly_otd.tail(3)['OTD_pct'].mean()
        older_otd  = monthly_otd.head(len(monthly_otd)-3)['OTD_pct'].mean() if len(monthly_otd) > 3 else recent_otd
        trend_dir  = recent_otd - older_otd
        if trend_dir > 2:
            insight_card(f"<b>Improving Trend:</b> Recent 3-month OTD avg is <b>{recent_otd:.1f}%</b>, up {trend_dir:.1f}pp vs prior period. Supplier relationships are strengthening.", "good")
        elif trend_dir < -2:
            insight_card(f"<b>Deteriorating Trend:</b> Recent 3-month OTD avg is <b>{recent_otd:.1f}%</b>, down {abs(trend_dir):.1f}pp vs prior period. Initiate supplier performance review.", "alert")
        else:
            insight_card(f"<b>Stable OTD:</b> Recent 3-month avg is <b>{recent_otd:.1f}%</b>. No significant trend shift.", "neutral")

        st.markdown("#### Supplier Scorecard")
        st.dataframe(
            sup_agg.sort_values('on_time_rate', ascending=False).rename(columns={
                'supplier_name':'Supplier','total_orders':'Total POs',
                'on_time_rate':'OTD %','avg_lead_time':'Avg LT (days)',
                'lead_time_variance':'LT Variance (σ)','total_spend':'Total Spend ($)'
            }).style.format({'OTD %': '{:.1f}%', 'Avg LT (days)': '{:.1f}',
                             'LT Variance (σ)': '{:.1f}', 'Total Spend ($)': '${:,.0f}'}),
            use_container_width=True, hide_index=True
        )
    else:
        st.info("Purchase Order data not available.")

# Documentation Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888888; font-size: 0.9rem;'>
    Supply Chain Analytics Dashboard &middot; Developed by <b>Bagas Rafi Dewantara</b> &middot; 
    <a href='https://www.linkedin.com/in/bagasrafidewantara/' target='_blank' style='color:#FF2400; text-decoration:none;'>LinkedIn</a> &middot; 
    <a href='https://github.com/Bagas-Rafi-Dewantara' target='_blank' style='color:#FF2400; text-decoration:none;'>GitHub</a>
</div>
""", unsafe_allow_html=True)