# inventory_optimizer.py

import pandas as pd
import numpy as np
import os
from scipy.stats import norm
from datetime import timedelta

class InventoryOptimizer:
    def __init__(self, data_path='data/', dashboard_data_path='dashboard_data/'):
        self.data_path = data_path
        self.dashboard_data_path = dashboard_data_path
        
        self.demand_df = None
        self.forecasts_df = None
        self.inventory_df = None
        self.products_df = None
        self.suppliers_df = None

        self._load_data()

    def _load_data(self):
        try:
            self.demand_df = pd.read_csv(os.path.join(self.data_path, 'demand.csv'), parse_dates=['date'])
            self.demand_df.rename(columns={'date': 'ds', 'units_sold': 'y'}, inplace=True)
            self.demand_df = self.demand_df.dropna(subset=['ds', 'y'])
            self.demand_df['y'] = self.demand_df['y'].astype(int)

            self.forecasts_df = pd.read_csv(os.path.join(self.dashboard_data_path, 'fact_demand_forecasts.csv'), parse_dates=['forecast_date'])
            self.forecasts_df.rename(columns={'forecast_date': 'ds', 'forecasted_units': 'yhat'}, inplace=True)
            self.forecasts_df = self.forecasts_df.dropna(subset=['ds', 'yhat'])

            self.inventory_df = pd.read_csv(os.path.join(self.data_path, 'inventory.csv'), parse_dates=['inventory_date'])
            self.inventory_df.rename(columns={'quantity_on_hand': 'current_stock'}, inplace=True)
            self.inventory_df = self.inventory_df.dropna(subset=['current_stock'])
            self.inventory_df['current_stock'] = self.inventory_df['current_stock'].astype(int)

            self.products_df = pd.read_csv(os.path.join(self.data_path, 'dim_products.csv'))
            self.suppliers_df = pd.read_csv(os.path.join(self.data_path, 'dim_suppliers.csv'))
            print("Data loaded successfully.")
        except Exception as e:
            print(f"Error loading data: {e}")
            raise

    def calculate_inventory_metrics(self, service_level=0.95, default_lead_time_days=7, reorder_period_days=30):
        if self.demand_df.empty:
            return pd.DataFrame()

        z_score = norm.ppf(service_level)

        # 1. Base Aggregates
        historical_agg = self.demand_df.groupby(['product_id', 'location_id'])['y'].agg(
            avg_daily_demand='mean', std_dev_daily_demand='std'
        ).reset_index().fillna(0)

        # 2. ABC Classification Logic (Business Value Addition)
        product_costs = self.products_df[['product_id', 'unit_cost']]
        abc_df = pd.merge(historical_agg, product_costs, on='product_id', how='left')
        abc_df['annual_value'] = (abc_df['avg_daily_demand'] * 365) * abc_df['unit_cost']
        
        # Sort and calculate cumulative percentage
        abc_df = abc_df.sort_values('annual_value', ascending=False)
        abc_df['cum_percent'] = abc_df['annual_value'].cumsum() / abc_df['annual_value'].sum()
        
        conditions = [
            (abc_df['cum_percent'] <= 0.80),
            (abc_df['cum_percent'] > 0.80) & (abc_df['cum_percent'] <= 0.95),
            (abc_df['cum_percent'] > 0.95)
        ]
        abc_df['abc_class'] = np.select(conditions, ['A', 'B', 'C'], default='C')
        historical_agg = pd.merge(historical_agg, abc_df[['product_id', 'location_id', 'abc_class']], on=['product_id', 'location_id'])

        # 3. Forecasts
        forecast_start = self.demand_df['ds'].max() + timedelta(days=1)
        forecast_end = forecast_start + timedelta(days=reorder_period_days)
        future_forecasts = self.forecasts_df[(self.forecasts_df['ds'] >= forecast_start) & (self.forecasts_df['ds'] < forecast_end)]
        future_sum = future_forecasts.groupby(['product_id', 'location_id'])['yhat'].sum().reset_index()
        future_sum.rename(columns={'yhat': 'forecasted_sum'}, inplace=True)

        # 4. Merge Everything
        df = pd.merge(historical_agg, self.inventory_df[['product_id', 'location_id', 'current_stock']], on=['product_id', 'location_id'], how='left').fillna(0)
        df = pd.merge(df, future_sum, on=['product_id', 'location_id'], how='left').fillna(0)
        
        df['current_stock'] = df['current_stock'].astype(int)
        df['avg_lead_time_days'] = int(round(self.suppliers_df['lead_time_days'].mean() if not self.suppliers_df.empty else default_lead_time_days))

        # 5. Core Calculations
        df['safety_stock'] = (z_score * df['std_dev_daily_demand'] * np.sqrt(df['avg_lead_time_days'])).clip(lower=0).astype(int)
        df['reorder_point'] = ((df['avg_daily_demand'] * df['avg_lead_time_days']) + df['safety_stock']).clip(lower=0).astype(int)
        df['reorder_quantity'] = df['forecasted_sum'].clip(lower=1).astype(int)

        # 6. Status Determination
        def get_status(row):
            c, r, s, q = row['current_stock'], row['reorder_point'], row['safety_stock'], row['reorder_quantity']
            if c == 0: return "Out of Stock"
            if c < s: return "Critical"
            if c <= r: return "Reorder Needed"
            if c > (r + q * 1.5): return "Overstock"
            return "Optimal"

        df['inventory_status'] = df.apply(get_status, axis=1)

        return df[['product_id', 'location_id', 'abc_class', 'current_stock', 'avg_daily_demand', 'avg_lead_time_days', 'safety_stock', 'reorder_point', 'reorder_quantity', 'inventory_status']]

if __name__ == "__main__":
    opt = InventoryOptimizer()
    df = opt.calculate_inventory_metrics()
    if not df.empty:
        df.to_csv(os.path.join(opt.dashboard_data_path, 'inventory_insights.csv'), index=False)
        print("Updated inventory_insights.csv with ABC Classification saved!")