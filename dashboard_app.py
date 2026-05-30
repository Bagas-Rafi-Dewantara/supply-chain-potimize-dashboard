# dashboard_app.py - Enterprise-Grade Supply Chain Dashboard

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
from datetime import date

# --- 1. Page Configuration & Custom CSS ---
st.set_page_config(layout="wide", page_title="Supply Chain Command Center", page_icon="🌐")

# Custom CSS to make metric cards look like a real BI tool (e.g., Power BI / Tableau)
st.markdown("""
    <style>
    div[data-testid="metric-container"] {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

# --- 2. Configuration & Data Loading ---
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
        st.error(f"Error loading {file_path}: {e}")
        return pd.DataFrame()

with st.spinner("Initializing Enterprise Dashboard..."):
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

# --- 3. Data Preprocessing ---
if not products_df.empty:
    products_info = products_df[['product_id', 'product_name']].copy()
    if not forecasts_df.empty: forecasts_df = pd.merge(forecasts_df, products_info, on='product_id', how='left')
    if not historical_demand_df.empty: historical_demand_df = pd.merge(historical_demand_df, products_info, on='product_id', how='left')
    if not inventory_df.empty: inventory_df = pd.merge(inventory_df, products_info, on='product_id', how='left')
    if not purchases_df.empty: purchases_df = pd.merge(purchases_df, products_info, on='product_id', how='left')

if not suppliers_df.empty and not purchases_df.empty:
    suppliers_info = suppliers_df[['supplier_id', 'supplier_name']].copy()
    purchases_df = pd.merge(purchases_df, suppliers_info, on='supplier_id', how='left')

unique_locations = sorted(locations_df['location_id'].unique().tolist()) if not locations_df.empty else []

# --- 4. Sidebar: Global Context ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3067/3067258.png", width=100) # Placeholder Icon
st.sidebar.title("Global Controls")
st.sidebar.markdown("Filter the entire command center by location.")

global_location = st.sidebar.selectbox("📍 Select Facility/Location", options=['All'] + unique_locations)

st.sidebar.markdown("---")
st.sidebar.info("💡 **BI Insight:** Use 'All' to see macro trends, or select a specific facility to drill down into operational bottlenecks.")

# Apply Global Filter
if global_location != 'All':
    if not historical_demand_df.empty: historical_demand_df = historical_demand_df[historical_demand_df['location_id'] == global_location]
    if not forecasts_df.empty: forecasts_df = forecasts_df[forecasts_df['location_id'] == global_location]
    if not inventory_df.empty: inventory_df = inventory_df[inventory_df['location_id'] == global_location]
    if not purchases_df.empty: purchases_df = purchases_df[purchases_df['location_id'] == global_location]

# --- 5. Main Dashboard Layout ---
st.title("🌐 Supply Chain Command Center")
st.markdown("Advanced analytics for Demand Forecasting, ABC Inventory Optimization, and Supplier Performance.")

tab_exec, tab_inv, tab_demand, tab_supplier = st.tabs([
    "📈 Executive Summary", 
    "📦 Inventory & ABC Analysis", 
    "🔮 Demand Intelligence", 
    "🚚 Supplier Performance"
])

# ==========================================
# TAB 1: EXECUTIVE SUMMARY (The "Wow" Factor)
# ==========================================
with tab_exec:
    st.subheader("Key Performance Indicators")
    
    # Calculate macro metrics
    total_sku = inventory_df.shape[0] if not inventory_df.empty else 0
    stockout_risk = inventory_df[inventory_df['inventory_status'] == 'Out of Stock'].shape[0] if not inventory_df.empty else 0
    overstock_risk = inventory_df[inventory_df['inventory_status'] == 'Overstock'].shape[0] if not inventory_df.empty else 0
    
    avg_otd = (purchases_df['on_time_delivery'].mean() * 100) if not purchases_df.empty else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Active SKUs", f"{total_sku:,}")
    col2.metric("Critical Stockouts (Action Req.)", stockout_risk, delta_color="inverse")
    col3.metric("Capital Tied in Overstock", overstock_risk, delta_color="inverse")
    col4.metric("Global On-Time Delivery", f"{avg_otd:.1f}%")

    st.markdown("---")
    
    # 2-Column Layout for macro charts
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🚨 Inventory Health Distribution")
        if not inventory_df.empty:
            health_counts = inventory_df['inventory_status'].value_counts().reset_index()
            health_counts.columns = ['Status', 'Count']
            fig_health = px.pie(health_counts, names='Status', values='Count', hole=0.4,
                                color='Status', 
                                color_discrete_map={'Optimal':'#28a745', 'Reorder Needed':'#ffc107', 
                                                    'Critical':'#fd7e14', 'Out of Stock':'#dc3545', 'Overstock':'#17a2b8'})
            st.plotly_chart(fig_health, use_container_width=True)
            
    with c2:
        st.markdown("#### 📅 30-Day Demand Projection vs Historical")
        if not historical_demand_df.empty and not forecasts_df.empty:
            hist_vol = historical_demand_df.groupby('ds')['y'].sum().reset_index().tail(30)
            fore_vol = forecasts_df.groupby('ds')['yhat'].sum().reset_index().head(30)
            
            fig_macro_trend = go.Figure()
            fig_macro_trend.add_trace(go.Bar(x=hist_vol['ds'], y=hist_vol['y'], name='Historical', marker_color='#6c757d'))
            fig_macro_trend.add_trace(go.Scatter(x=fore_vol['ds'], y=fore_vol['yhat'], mode='lines+markers', name='Forecast', line=dict(color='#007bff', width=3)))
            fig_macro_trend.update_layout(plot_bgcolor='rgba(0,0,0,0)', yaxis_title="Total Units")
            st.plotly_chart(fig_macro_trend, use_container_width=True)

# ==========================================
# TAB 2: INVENTORY & ABC ANALYSIS
# ==========================================
with tab_inv:
    st.subheader("Strategic Inventory Positioning (ABC Analysis)")
    st.markdown("Applying the Pareto Principle: Prioritizing capital allocation to Class A items (highest value/volume).")
    
    if not inventory_df.empty and 'abc_class' in inventory_df.columns:
        c1, c2 = st.columns([2, 1])
        
        with c1:
            # Treemap for ABC Classification
            abc_summary = inventory_df.groupby(['abc_class', 'product_name'])['current_stock'].sum().reset_index()
            abc_summary = abc_summary[abc_summary['current_stock'] > 0]
            
            if not abc_summary.empty:
                fig_treemap = px.treemap(abc_summary, path=[px.Constant("All Products"), 'abc_class', 'product_name'], values='current_stock',
                                         color='abc_class', color_discrete_map={'A': '#dc3545', 'B': '#ffc107', 'C': '#28a745'},
                                         title="Stock Distribution by ABC Priority")
                st.plotly_chart(fig_treemap, use_container_width=True)
            
        with c2:
            st.markdown("#### Action Items for Class A (High Priority)")
            class_a_critical = inventory_df[(inventory_df['abc_class'] == 'A') & (inventory_df['inventory_status'].isin(['Critical', 'Out of Stock']))]
            if not class_a_critical.empty:
                st.error(f"⚠️ **{len(class_a_critical)} Class A items are at risk!**")
                st.dataframe(class_a_critical[['product_name', 'current_stock', 'inventory_status']], hide_index=True)
            else:
                st.success("✅ All Class A items are healthy.")
                
        st.markdown("---")
        st.markdown("#### Full Inventory Ledger")
        display_cols = ['abc_class', 'product_name', 'location_id', 'inventory_status', 'current_stock', 'reorder_point', 'safety_stock', 'reorder_quantity']
        st.dataframe(inventory_df[display_cols].sort_values('abc_class'), use_container_width=True, hide_index=True)
    else:
        st.warning("ABC Classification data not found. Please ensure `inventory_optimizer.py` has been updated and run.")

# ==========================================
# TAB 3: DEMAND INTELLIGENCE
# ==========================================
with tab_demand:
    st.subheader("Micro-Level Demand Forecasting")
    
    unique_prods = sorted(historical_demand_df['product_id'].unique()) if not historical_demand_df.empty else []
    sel_prod = st.selectbox("Select Product for Drill-down Forecast", options=unique_prods)
    
    if sel_prod and not historical_demand_df.empty and not forecasts_df.empty:
        # Filter data
        prod_hist = historical_demand_df[historical_demand_df['product_id'] == sel_prod].sort_values('ds')
        prod_fore = forecasts_df[forecasts_df['product_id'] == sel_prod].sort_values('ds')
        prod_metrics = metrics_df[(metrics_df['product_id'] == sel_prod)] if not metrics_df.empty else pd.DataFrame()

        # Metrics Row
        if not prod_metrics.empty:
            m_col1, m_col2, m_col3 = st.columns(3)
            mape_val = prod_metrics[prod_metrics['Metric'] == 'MAPE']['Value'].values
            rmse_val = prod_metrics[prod_metrics['Metric'] == 'RMSE']['Value'].values
            
            if len(mape_val) > 0:
                m_col1.metric("Model MAPE (Error Rate)", f"{mape_val[0]:.2f}%", 
                              delta="High Risk" if mape_val[0] > 40 else "Reliable", delta_color="inverse")
            if len(rmse_val) > 0:
                m_col2.metric("RMSE (Units)", f"{rmse_val[0]:.2f}")

        # Forecast Chart
        fig_forecast = go.Figure()
        fig_forecast.add_trace(go.Scatter(x=prod_hist['ds'], y=prod_hist['y'], mode='lines', name='Actual Sales', line=dict(color='#212529')))
        fig_forecast.add_trace(go.Scatter(x=prod_fore['ds'], y=prod_fore['yhat'], mode='lines', name='Prophet Forecast', line=dict(color='#dc3545', dash='dot')))
        
        # Confidence Intervals
        if 'yhat_lower' in prod_fore.columns and 'yhat_upper' in prod_fore.columns:
            fig_forecast.add_trace(go.Scatter(
                x=pd.concat([prod_fore['ds'], prod_fore['ds'].iloc[::-1]]),
                y=pd.concat([prod_fore['yhat_upper'], prod_fore['yhat_lower'].iloc[::-1]]),
                fill='toself', fillcolor='rgba(220, 53, 69, 0.15)', line=dict(color='rgba(255,255,255,0)'),
                name='Confidence Interval', showlegend=True
            ))
            
        fig_forecast.update_layout(title=f"Demand Trajectory for {sel_prod}", hovermode="x unified", height=450, plot_bgcolor='white')
        fig_forecast.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#f8f9fa')
        fig_forecast.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#f8f9fa')
        st.plotly_chart(fig_forecast, use_container_width=True)

# ==========================================
# TAB 4: SUPPLIER PERFORMANCE
# ==========================================
with tab_supplier:
    st.subheader("Vendor Quality & Reliability Matrix")
    
    if not purchases_df.empty:
        # Aggregate supplier data
        sup_agg = purchases_df.groupby('supplier_name').agg(
            total_orders=('purchase_id', 'count'),
            on_time_rate=('on_time_delivery', 'mean'),
            avg_lead_time=('delivery_date', lambda x: (x - purchases_df.loc[x.index, 'order_date']).dt.days.mean())
        ).reset_index()
        
        sup_agg['on_time_rate'] = sup_agg['on_time_rate'] * 100
        
        # Quadrant Analysis (Scatter)
        st.markdown("#### Supplier Reliability Quadrant")
        st.markdown("Target: **Top Left** (Fast Delivery, High On-Time Rate). Suppliers in the Bottom Right require contract renegotiation.")
        
        fig_scatter = px.scatter(sup_agg, x='avg_lead_time', y='on_time_rate', size='total_orders', 
                                 color='on_time_rate', hover_name='supplier_name',
                                 color_continuous_scale='RdYlGn',
                                 labels={'avg_lead_time': 'Avg Lead Time (Days)', 'on_time_rate': 'On-Time Delivery (%)'},
                                 title="Lead Time vs On-Time Delivery")
        
        # Add quadrant lines (average medians)
        fig_scatter.add_vline(x=sup_agg['avg_lead_time'].median(), line_dash="dash", line_color="gray")
        fig_scatter.add_hline(y=sup_agg['on_time_rate'].median(), line_dash="dash", line_color="gray")
        
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        st.markdown("#### Supplier Raw Data")
        st.dataframe(sup_agg.sort_values('on_time_rate', ascending=False).style.background_gradient(subset=['on_time_rate'], cmap='RdYlGn'), use_container_width=True, hide_index=True)
    else:
        st.info("Purchase Order data not available.")

st.markdown("---")
st.caption(f"Developed for Portfolio | Data generated based on predictive modeling.")