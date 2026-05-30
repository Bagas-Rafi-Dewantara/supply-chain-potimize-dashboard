"""
data_generator.py
=================
Synthetic supply-chain data generator for the Supply Chain Optimization Dashboard.

Generates six CSV files that form the project's data foundation:
  - dim_products.csv     : product master (100 SKUs)
  - dim_locations.csv    : warehouse / store locations (20 sites)
  - dim_suppliers.csv    : supplier master (10 vendors)
  - demand.csv           : daily sales demand fact table  (~3 years)
  - inventory.csv        : point-in-time stock snapshot
  - fact_purchases.csv   : purchase-order history

All business parameters live in the ``GeneratorConfig`` dataclass so they
can be overridden in tests or CI without touching this file.

Author : [Your Name]
License: MIT
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Optional

import numpy as np
import pandas as pd
from faker import Faker

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclass – single source of truth for all magic numbers
# ---------------------------------------------------------------------------
@dataclass
class GeneratorConfig:
    """All tuneable parameters for data generation."""

    num_products: int = 100
    num_locations: int = 20
    num_suppliers: int = 10
    start_date: str = "2022-01-01"
    end_date: str = "2024-12-31"
    forecast_horizon_days: int = 90          # extra days appended to demand

    # Demand simulation
    base_demand: float = 50.0
    daily_variation: float = 20.0
    seasonal_strength: float = 0.30
    trend_strength: float = 0.05
    zero_demand_prob: float = 0.05           # probability of a zero-sales day

    # Purchase order simulation
    purchase_week_start_offset_days: int = 60
    po_weekly_prob: float = 0.30             # P(order placed in a given week)
    late_delivery_prob: float = 0.10

    # Inventory simulation
    initial_stock_mean_multiplier: float = 10.0
    initial_stock_std_multiplier: float = 3.0

    # I/O
    data_output_dir: str = "data/"
    random_seed: Optional[int] = 42          # set to None for non-deterministic

    # Categories / choices – defined as fields so they are easily swapped
    product_categories: list = field(default_factory=lambda: [
        "Electronics", "Hardware", "Software", "Peripherals", "Networking", "Storage"
    ])
    product_types: list = field(default_factory=lambda: [
        "Gadget", "Tool", "Accessory", "Component", "Device", "Module"
    ])
    regions: list = field(default_factory=lambda: [
        "North", "South", "East", "West", "Central"
    ])
    supplier_suffixes: list = field(default_factory=lambda: [
        "Supplies", "Solutions", "Global", "Corp"
    ])


# ---------------------------------------------------------------------------
# Main generator class
# ---------------------------------------------------------------------------
class SupplyChainDataGenerator:
    """
    Generates synthetic supply-chain data and writes CSVs to ``config.data_output_dir``.

    Usage
    -----
    >>> gen = SupplyChainDataGenerator()
    >>> gen.run()

    Or with a custom config:
    >>> cfg = GeneratorConfig(num_products=10, num_locations=5, random_seed=99)
    >>> SupplyChainDataGenerator(cfg).run()
    """

    def __init__(self, config: Optional[GeneratorConfig] = None) -> None:
        self.cfg = config or GeneratorConfig()
        self._apply_seed()
        self.fake = Faker()
        if self.cfg.random_seed is not None:
            Faker.seed(self.cfg.random_seed)

        os.makedirs(self.cfg.data_output_dir, exist_ok=True)

        # DataFrames populated incrementally so downstream methods can reference them
        self.products_df: pd.DataFrame = pd.DataFrame()
        self.locations_df: pd.DataFrame = pd.DataFrame()
        self.suppliers_df: pd.DataFrame = pd.DataFrame()
        self.demand_df: pd.DataFrame = pd.DataFrame()
        self.inventory_df: pd.DataFrame = pd.DataFrame()
        self.purchases_df: pd.DataFrame = pd.DataFrame()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self) -> dict[str, pd.DataFrame]:
        """Execute the full generation pipeline and return all DataFrames."""
        log.info("Starting data generation pipeline…")
        self._generate_products()
        self._generate_locations()
        self._generate_suppliers()
        self._generate_demand()
        self._generate_inventory()
        self._generate_purchases()
        log.info("✅  All data generation complete.  Files saved → %s", self.cfg.data_output_dir)
        self._print_summary()
        return {
            "dim_products": self.products_df,
            "dim_locations": self.locations_df,
            "dim_suppliers": self.suppliers_df,
            "demand": self.demand_df,
            "inventory": self.inventory_df,
            "fact_purchases": self.purchases_df,
        }

    # ------------------------------------------------------------------
    # Dimension tables
    # ------------------------------------------------------------------
    def _generate_products(self) -> None:
        log.info("Generating dim_products …")
        rows = [
            {
                "product_id": f"P{i:03d}",
                "product_name": (
                    self.fake.word().capitalize()
                    + " "
                    + random.choice(self.cfg.product_types)
                ),
                "category": random.choice(self.cfg.product_categories),
                "unit_cost": round(random.uniform(10, 500), 2),
            }
            for i in range(1, self.cfg.num_products + 1)
        ]
        self.products_df = pd.DataFrame(rows)
        self._save(self.products_df, "dim_products.csv")

    def _generate_locations(self) -> None:
        log.info("Generating dim_locations …")
        rows = [
            {
                "location_id": f"L{i:02d}",
                "city": self.fake.city(),
                "state": self.fake.state_abbr(),
                "region": random.choice(self.cfg.regions),
            }
            for i in range(1, self.cfg.num_locations + 1)
        ]
        self.locations_df = pd.DataFrame(rows)
        self._save(self.locations_df, "dim_locations.csv")

    def _generate_suppliers(self) -> None:
        log.info("Generating dim_suppliers …")
        rows = [
            {
                "supplier_id": f"S{i:02d}",
                "supplier_name": (
                    self.fake.company() + " " + random.choice(self.cfg.supplier_suffixes)
                ),
                "contact_person": self.fake.name(),
                "phone": self.fake.phone_number(),
                "email": self.fake.email(),
                "address": self.fake.address().replace("\n", ", "),
                "lead_time_days": random.randint(3, 20),
            }
            for i in range(1, self.cfg.num_suppliers + 1)
        ]
        self.suppliers_df = pd.DataFrame(rows)
        self._save(self.suppliers_df, "dim_suppliers.csv")

    # ------------------------------------------------------------------
    # Fact tables
    # ------------------------------------------------------------------
    def _generate_demand(self) -> None:
        """
        Generates daily demand for every product × location combination.

        Demand components:
          • Random noise around ``base_demand``
          • Weekly seasonality (higher Fri-Sun)
          • Yearly seasonality (higher Nov-Feb, mixed Jun-Jul)
          • Linear long-term trend
          • ~5 % zero-demand days (sparse sales)
        """
        log.info("Generating demand (this takes a moment for large configs) …")
        extended_end = pd.to_datetime(self.cfg.end_date) + timedelta(
            days=self.cfg.forecast_horizon_days
        )
        date_range = pd.date_range(start=self.cfg.start_date, end=extended_end, freq="D")
        n_dates = len(date_range)

        # Precompute date-level seasonal / trend arrays (vectorised, ~10× faster than per-row)
        idx = np.arange(n_dates)
        trend_factor = (idx / n_dates) * self.cfg.trend_strength * 100  # %

        is_weekend = np.array([d.weekday() >= 4 for d in date_range])
        is_winter = np.array([d.month in (11, 12, 1, 2) for d in date_range])
        is_summer = np.array([d.month in (6, 7) for d in date_range])

        rows = []
        base = self.cfg.base_demand
        var = self.cfg.daily_variation
        ss = self.cfg.seasonal_strength

        for product_row in self.products_df.itertuples(index=False):
            for loc_row in self.locations_df.itertuples(index=False):
                # Vectorised demand computation per product-location pair
                noise = np.random.uniform(-var, var, size=n_dates)
                demand = base + noise

                # Weekly seasonality
                weekend_mult = np.where(is_weekend, 1 + ss * np.random.uniform(0.5, 1.5, n_dates), 1 - ss * np.random.uniform(0.1, 0.5, n_dates))
                # Yearly seasonality
                season_mult = np.ones(n_dates)
                season_mult = np.where(is_winter, season_mult * (1 + ss * np.random.uniform(0.3, 0.8, n_dates)), season_mult)
                season_mult = np.where(is_summer, season_mult * (1 + ss * np.random.uniform(-0.2, 0.2, n_dates)), season_mult)

                demand = demand * weekend_mult * season_mult * (1 + trend_factor / 100)
                units = np.maximum(0, np.round(demand)).astype(int)

                # Inject zero-demand days
                zero_mask = np.random.random(n_dates) < self.cfg.zero_demand_prob
                units[zero_mask] = 0

                for i, dt in enumerate(date_range):
                    rows.append(
                        {
                            "date": dt.strftime("%Y-%m-%d"),
                            "product_id": product_row.product_id,
                            "location_id": loc_row.location_id,
                            "units_sold": int(units[i]),
                        }
                    )

        self.demand_df = pd.DataFrame(rows)
        self._save(self.demand_df, "demand.csv")

    def _generate_inventory(self) -> None:
        """Point-in-time stock snapshot as of ``end_date``."""
        log.info("Generating inventory snapshot …")
        snap_date = pd.to_datetime(self.cfg.end_date).strftime("%Y-%m-%d")
        mu = self.cfg.base_demand * self.cfg.initial_stock_mean_multiplier
        sigma = self.cfg.base_demand * self.cfg.initial_stock_std_multiplier

        rows = [
            {
                "inventory_date": snap_date,
                "product_id": p.product_id,
                "location_id": l.location_id,
                "quantity_on_hand": max(0, int(round(random.gauss(mu, sigma)))),
            }
            for p in self.products_df.itertuples(index=False)
            for l in self.locations_df.itertuples(index=False)
        ]
        self.inventory_df = pd.DataFrame(rows)
        self._save(self.inventory_df, "inventory.csv")

    def _generate_purchases(self) -> None:
        """
        Simulates weekly purchase-order decisions across the historical period.

        Each product-location combination has a ``po_weekly_prob`` chance of
        placing an order in a given ISO week.  A random supplier is assigned;
        the planned delivery date is derived from the supplier's lead time.
        10 % of orders are marked as late with an additional 1-7 day delay.
        """
        log.info("Generating fact_purchases …")
        po_start = pd.to_datetime(self.cfg.start_date) + timedelta(
            days=self.cfg.purchase_week_start_offset_days
        )
        po_end = pd.to_datetime(self.cfg.end_date)

        # Build a lookup for supplier lead times (O(1) per access)
        lead_times: dict[str, int] = dict(
            zip(self.suppliers_df["supplier_id"], self.suppliers_df["lead_time_days"].astype(int))
        )
        supplier_ids = self.suppliers_df["supplier_id"].tolist()
        product_costs = dict(
            zip(self.products_df["product_id"], self.products_df["unit_cost"])
        )

        rows = []
        po_counter = 1
        base = self.cfg.base_demand

        for week_start in pd.date_range(start=po_start, end=po_end, freq="7D"):
            for p in self.products_df.itertuples(index=False):
                for l in self.locations_df.itertuples(index=False):
                    if random.random() > self.cfg.po_weekly_prob:
                        continue

                    supplier_id = random.choice(supplier_ids)
                    lead_days = lead_times[supplier_id]
                    unit_cost = product_costs[p.product_id]

                    qty = max(10, int(round(random.gauss(base * 7, base * 3))))
                    price = round(unit_cost * random.uniform(0.9, 1.2), 2)
                    delivery_dt = week_start + timedelta(days=lead_days)
                    on_time = True

                    if random.random() < self.cfg.late_delivery_prob:
                        delivery_dt += timedelta(days=random.randint(1, 7))
                        on_time = False

                    rows.append(
                        {
                            "purchase_id": f"PO{po_counter:06d}",
                            "order_date": week_start.strftime("%Y-%m-%d"),
                            "product_id": p.product_id,
                            "location_id": l.location_id,
                            "supplier_id": supplier_id,
                            "ordered_quantity": qty,
                            "unit_price": price,
                            "delivery_date": delivery_dt.strftime("%Y-%m-%d"),
                            "on_time_delivery": on_time,
                        }
                    )
                    po_counter += 1

        self.purchases_df = pd.DataFrame(rows)
        self._save(self.purchases_df, "fact_purchases.csv")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _save(self, df: pd.DataFrame, filename: str) -> None:
        path = os.path.join(self.cfg.data_output_dir, filename)
        df.to_csv(path, index=False)
        log.info("  Saved %s  (%d rows)", filename, len(df))

    def _apply_seed(self) -> None:
        if self.cfg.random_seed is not None:
            random.seed(self.cfg.random_seed)
            np.random.seed(self.cfg.random_seed)

    def _print_summary(self) -> None:
        summary = {
            "dim_products": len(self.products_df),
            "dim_locations": len(self.locations_df),
            "dim_suppliers": len(self.suppliers_df),
            "demand": len(self.demand_df),
            "inventory": len(self.inventory_df),
            "fact_purchases": len(self.purchases_df),
        }
        log.info("── Generation summary ──────────────────")
        for name, rows in summary.items():
            log.info("  %-22s  %10d rows", name, rows)
        log.info("────────────────────────────────────────")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    generator = SupplyChainDataGenerator()
    generator.run()