"""
Store Sales: merge the five Kaggle files and build the features for a DAILY SALES model.

WHAT THIS CODE PRODUCES
    df          one row per date, store and product family, with all features
    features    the list of input columns for the model
    sales_log   the target column: log(1 + units sold that day)
    preprocessing  a ColumnTransformer to put at the start of a scikit-learn Pipeline

NO PAST-SALES FEATURES
    No lags and no rolling averages. Each row is described only by its store, product, date,
    holidays, promotions and the oil price.

DATA LEAKAGE RULES (keep them when you continue)
    1. Split train and test BY DATE (test = the last period), never at random.
    2. Never use the day's own sales or transactions as inputs. Transactions are counted at
       the same time as sales, so they would almost give the answer away.
    3. Oil gaps are filled only from the past (last known price copied forward).
    4. Fit "preprocessing" only on training rows: put it inside a Pipeline with the model.
    5. Use TimeSeriesSplit for cross-validation (train on the past, validate on the future).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder

DATA_FOLDER = Path(__file__).resolve().parent / "files"   # folder with the five Kaggle CSV files
RANDOM_STATE = 42

# =====================================================================================
# 1. LOAD THE FIVE FILES
# =====================================================================================
print("1. Loading the files ...")
train = pd.read_csv(DATA_FOLDER / "train.csv", parse_dates=["date"])
stores = pd.read_csv(DATA_FOLDER / "stores.csv")
transactions = pd.read_csv(DATA_FOLDER / "transactions.csv", parse_dates=["date"])
oil = pd.read_csv(DATA_FOLDER / "oil.csv", parse_dates=["date"])
holidays = pd.read_csv(DATA_FOLDER / "holidays_events.csv", parse_dates=["date"])
print(f"   train {train.shape}, stores {stores.shape}, transactions {transactions.shape}, "
      f"oil {oil.shape}, holidays {holidays.shape}")

# =====================================================================================
# 2. MERGE EVERYTHING INTO ONE TABLE
#    The sales table is always on the left, so no sales row can be lost.
#    validate="many_to_one" stops the merge if a key appears twice in the right table.
# =====================================================================================
print("2. Merging ...")
rows_before = len(train)
stores = stores.rename(columns={"type": "store_type"})
df = train.merge(stores, on="store_nbr", how="left", validate="many_to_one")
df = df.merge(transactions, on=["date", "store_nbr"], how="left", validate="many_to_one")  # kept for analysis, NOT a model input

# Oil: weekends have no price. Copy the last known price FORWARD (only the past is used).
all_days = pd.DataFrame({"date": pd.date_range(oil["date"].min(), df["date"].max())})
oil = all_days.merge(oil, on="date", how="left")
oil["oil_price"] = oil["dcoilwtico"].ffill()
df = df.merge(oil[["date", "oil_price"]], on="date", how="left", validate="many_to_one")

# Holidays: turn the holiday list into simple 0/1 columns.
# A holiday moved to another day ("transferred") is a normal day.
# "Work Day" is an extra working day and "Event" is handled separately, so neither counts as a holiday.
real_holidays = holidays[(holidays["transferred"] == False) & (holidays["type"] != "Work Day") & (holidays["type"] != "Event")]  # noqa: E712

# National holidays apply to every store
national_days = real_holidays[real_holidays["locale"] == "National"]["date"].unique()
df["is_national_holiday"] = df["date"].isin(national_days).astype(int)

# Regional holidays apply to the stores in that state
regional = real_holidays[real_holidays["locale"] == "Regional"][["date", "locale_name"]].drop_duplicates()
regional = regional.rename(columns={"locale_name": "state"})
regional["is_regional_holiday"] = 1
df = df.merge(regional, on=["date", "state"], how="left", validate="many_to_one")
df["is_regional_holiday"] = df["is_regional_holiday"].fillna(0).astype(int)

# Local holidays apply to the stores in that city
local = real_holidays[real_holidays["locale"] == "Local"][["date", "locale_name"]].drop_duplicates()
local = local.rename(columns={"locale_name": "city"})
local["is_local_holiday"] = 1
df = df.merge(local, on=["date", "city"], how="left", validate="many_to_one")
df["is_local_holiday"] = df["is_local_holiday"].fillna(0).astype(int)

# Events (for example sports events) and extra working days
event_days = holidays[holidays["type"] == "Event"]["date"].unique()
df["is_event"] = df["date"].isin(event_days).astype(int)
work_days = holidays[holidays["type"] == "Work Day"]["date"].unique()
df["is_work_day"] = df["date"].isin(work_days).astype(int)

assert len(df) == rows_before, "a merge changed the number of rows"
print(f"   merged table: {df.shape[0]:,} rows, {df.shape[1]} columns (row count unchanged)")

# =====================================================================================
# 3. FEATURES THAT DESCRIBE THE DAY (no past sales, no transactions)
# =====================================================================================
print("3. Building features ...")

# Calendar (always known in advance)
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["day_of_week"] = df["date"].dt.dayofweek                      # 0 = Monday, 6 = Sunday
df["day_of_year"] = df["date"].dt.dayofyear
df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
df["days_since_start"] = (df["date"] - df["date"].min()).dt.days  # lets a model follow the slow growth in sales
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["is_payday"] = ((df["day"] == 15) | df["date"].dt.is_month_end).astype(int)   # public wages: 15th and month end
df["is_month_start"] = df["date"].dt.is_month_start.astype(int)

# Days until the next Christmas (sales build up in December)
christmas = pd.to_datetime(df["year"].astype(str) + "-12-25")
df["days_to_christmas"] = (christmas - df["date"]).dt.days
df.loc[df["days_to_christmas"] < 0, "days_to_christmas"] = df["days_to_christmas"] + 365

# The April 2016 earthquake: a known event in the calendar
df["is_earthquake_period"] = ((df["date"] >= "2016-04-16") & (df["date"] <= "2016-05-16")).astype(int)

# Promotions are planned in advance, so the same day's value is allowed
df["promo_log"] = np.log1p(df["onpromotion"])

# One label for each store and product, e.g. "44_BEVERAGES". The preprocessing below turns it
# into that pair's usual sales level, learned from training rows only (target encoding).
df["store_family"] = df["store_nbr"].astype(str) + "_" + df["family"].astype(str)

# =====================================================================================
# 4. THE TARGET: DAILY UNITS SOLD, as log(1 + sales)
#    Sales are very skewed; the log keeps the few huge days from dominating.
#    Turn predictions back into units with np.expm1(prediction).
# =====================================================================================
print("4. Building the target ...")
df["sales_log"] = np.log1p(df["sales"])

# Time order: needed for a date-based split and for TimeSeriesSplit
df = df.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)

# =====================================================================================
# 5. FEATURE LISTS
# =====================================================================================
categorical_features = ["store_nbr", "family", "city", "state", "store_type", "cluster"]
numeric_features = ["onpromotion", "promo_log", "year", "month", "day", "day_of_week", "day_of_year", "week_of_year",
                    "days_since_start", "is_weekend", "is_payday", "is_month_start", "days_to_christmas",
                    "is_earthquake_period", "is_national_holiday", "is_regional_holiday", "is_local_holiday",
                    "is_event", "is_work_day", "oil_price"]
pair_feature = ["store_family"]
features = categorical_features + numeric_features + pair_feature
for column in categorical_features + pair_feature:
    df[column] = df[column].astype(str)
print(f"   {len(df):,} rows, {len(features)} features, target: sales_log")

# =====================================================================================
# 6. PREPROCESSING (put it as the first step of a Pipeline, so it is fitted on training rows only)
#    numbers      -> missing values filled with the median
#    categories   -> number codes
#    store_family -> that pair's usual (average log) sales; TargetEncoder cross-fits inside
#                    the training rows, so a row never sees its own sales
# =====================================================================================
preprocessing = ColumnTransformer([
    ("numbers", SimpleImputer(strategy="median"), numeric_features),
    ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical_features),
    ("usual_level", TargetEncoder(target_type="continuous", random_state=RANDOM_STATE), pair_feature),
])
