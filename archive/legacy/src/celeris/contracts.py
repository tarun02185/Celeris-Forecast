from datetime import datetime
import re

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

KEY = ["month", "sku_id", "region"]
SUBMISSION_COLUMNS = ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
REGIONS = ("North America", "Europe", "Asia Pacific", "India", "Latin America", "Middle East & Africa")
CHANNELS = ("Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export")
MONTH_FORMATS = ("%Y-%m", "%Y/%m", "%Y-%m-%d", "%m-%Y", "%m/%Y", "%b-%Y", "%b %Y")
RENAME = {"Date": "month", "SKU_ID": "sku_id", "Region": "region",
          "Product_Family": "family", "Business_Unit": "business_unit",
          "Customer_Name": "customer_name", "Sales_Channel": "channel",
          "SKU_Description": "description"}


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    history_start: str = "2019-01"
    cutoff_month: str = "2026-10"
    forecast_end: str = "2028-05"
    expected_test_rows: int = Field(default=58219, gt=0)
    seed: int = 42
    baseline: str = "B1"
    device: str = "CPU"
    experiment_enabled: bool = False
    evaluate_baselines: bool = False
    evaluate_m1: bool = False
    model_iterations: int = Field(default=300, ge=1, le=600)
    model_depth: int = Field(default=6, ge=2, le=8)
    model_threads: int = Field(default=4, ge=1, le=16)

    @model_validator(mode="after")
    def validate_protocol(self):
        for value in (self.history_start, self.cutoff_month, self.forecast_end):
            if not re.fullmatch(r"\d{4}-\d{2}", value) or parse_month(value) is None:
                raise ValueError("Months must be YYYY-MM")
        if not self.history_start <= self.cutoff_month < self.forecast_end:
            raise ValueError("Invalid history/forecast window")
        if self.experiment_enabled:
            raise ValueError("The DishTS-inspired experiment is permanently on hold and cannot be enabled")
        if self.baseline not in {"B1", "B2"} or self.device != "CPU":
            raise ValueError("This checkpoint supports CPU models with a baseline submission")
        return self


def parse_month(value):
    for fmt in MONTH_FORMATS:
        try:
            return pd.Timestamp(datetime.strptime(str(value).strip(), fmt)).replace(day=1)
        except ValueError:
            continue
    return None


def months(values):
    return pd.to_datetime(values.map({v: parse_month(v) for v in values.unique()}))


def normalize_sku(value):
    value = str(value).strip().upper().replace("_", "-")
    match = re.fullmatch(r"([A-Z]+)-?(\d+)", value)
    return f"{match[1]}-{match[2].zfill(3)}" if match else None


def normalize_label(value, kind):
    token = str(value).strip().casefold()
    labels = REGIONS if kind == "region" else CHANNELS
    mapping = {x.casefold(): x for x in labels}
    mapping.update({"apac": "Asia Pacific", "asia-pacific": "Asia Pacific",
                    "eu": "Europe", "latam": "Latin America", "latin-america": "Latin America",
                    "na": "North America", "n. america": "North America",
                    "mea": "Middle East & Africa", "me&a": "Middle East & Africa",
                    "middle east and africa": "Middle East & Africa"} if kind == "region" else
                   {"tier 1 distributor": "Tier-1 Distributor", "t1 distributor": "Tier-1 Distributor",
                    "direct-oem": "Direct OEM", "oem direct": "Direct OEM", "after-market": "Aftermarket"})
    return mapping.get(token)


def numeric(values):
    # Accept actual thousands groups, not malformed decimal/group separators.
    valid = values.str.strip().str.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?")
    return pd.to_numeric(values.where(valid).str.replace(",", "", regex=False), errors="coerce")
