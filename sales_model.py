"""
Store Sales: merge the data, prepare it, and train a model that predicts DAILY SALES.

WHAT THE MODEL PREDICTS (the original Kaggle problem)
    For one store, one product family and one day: how many units will be sold?
    Example: Store 44, Beverages, 20 June 2017 -> about 9,200 units.
    This is regression: the answer is a number, not a yes/no.

    The model learns log(1 + sales) instead of sales. Sales are very skewed (most rows sell a
    little, a few sell a lot), and the log keeps the big rows from dominating. Predictions are
    turned back into units at the end. This is also how the Kaggle competition scores (RMSLE).

NO PAST-SALES FEATURES
    The model does not use past sales (no lags, no rolling averages). It predicts a day's sales
    only from what describes that day: the store, the product, the date, holidays, promotions
    and the oil price.

HOW DATA LEAKAGE IS PREVENTED (the most important part)
    1. The test set is the LAST months of data, not random rows. The model never sees the future.
    2. The day's own sales and transactions are never used as inputs. Transactions are counted
       at the same time as sales, so they would almost give the answer away.
    3. Oil: weekend gaps are filled only from the past (last known price copied forward).
    4. The "usual level" of each store and product (target encoding) is learned inside the
       Pipeline, from training rows only, and with internal cross-fitting so a row never sees
       its own sales.
    5. Missing-value filling and encoding sit inside the Pipeline, so they learn only from the
       rows they are trained on (inside every cross-validation fold too).
    6. Cross-validation uses TimeSeriesSplit: always train on the past, validate on the future.

"""
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder


matplotlib.use("Agg")  # save the pictures to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
start_time = time.time()

# =====================================================================================
# 0. SETTINGS
# =====================================================================================
DATA_FOLDER = Path(__file__).resolve().parent / "files"
TEST_START = "2017-06-01"        # everything from this date on is the test set (about 2.5 months)
TRAIN_FROM = "2015-01-01"        # chosen on a validation period inside training (see the top of this file)
NEAR_BEST = 0.01                 # settings this close to the best validation RMSLE count as equally good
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
df = df.merge(transactions, on=["date", "store_nbr"], how="left", validate="many_to_one")

# Oil: weekends have no price. Copy the last known price FORWARD (only the past is used).
all_days = pd.DataFrame({"date": pd.date_range(oil["date"].min(), df["date"].max())})
oil = all_days.merge(oil, on="date", how="left")
oil["oil_price"] = oil["dcoilwtico"].ffill()
df = df.merge(oil[["date", "oil_price"]], on="date", how="left", validate="many_to_one")

# Holidays: turn the holiday list into simple 0/1 columns.
# A holiday that was moved to another day ("transferred") is a normal day.
# "Work Day" is an extra working day, so it is not a holiday.
real_holidays = holidays[(holidays["transferred"] == False) & (holidays["type"] != "Work Day") & (holidays["type"] != "Event")]  # noqa: E712

national_days = real_holidays[real_holidays["locale"] == "National"]["date"].unique()
df["is_national_holiday"] = df["date"].isin(national_days).astype(int)

regional = real_holidays[real_holidays["locale"] == "Regional"][["date", "locale_name"]].drop_duplicates()
regional = regional.rename(columns={"locale_name": "state"})
regional["is_regional_holiday"] = 1
df = df.merge(regional, on=["date", "state"], how="left", validate="many_to_one")
df["is_regional_holiday"] = df["is_regional_holiday"].fillna(0).astype(int)

local = real_holidays[real_holidays["locale"] == "Local"][["date", "locale_name"]].drop_duplicates()
local = local.rename(columns={"locale_name": "city"})
local["is_local_holiday"] = 1
df = df.merge(local, on=["date", "city"], how="left", validate="many_to_one")
df["is_local_holiday"] = df["is_local_holiday"].fillna(0).astype(int)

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
df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_year"] = df["date"].dt.dayofyear
df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
df["days_since_start"] = (df["date"] - df["date"].min()).dt.days   # lets the model follow the slow growth in sales
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["is_payday"] = ((df["day"] == 15) | df["date"].dt.is_month_end).astype(int)
df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
christmas = pd.to_datetime(df["year"].astype(str) + "-12-25")
df["days_to_christmas"] = (christmas - df["date"]).dt.days
df.loc[df["days_to_christmas"] < 0, "days_to_christmas"] = df["days_to_christmas"] + 365

# The April 2016 earthquake: a known event in the calendar
df["is_earthquake_period"] = ((df["date"] >= "2016-04-16") & (df["date"] <= "2016-05-16")).astype(int)

# Promotions are planned in advance
df["promo_log"] = np.log1p(df["onpromotion"])

# One label for each store and product, e.g. "44_BEVERAGES". The pipeline turns it into that
# pair's usual sales level, learned from training rows only (target encoding).
df["store_family"] = df["store_nbr"].astype(str) + "_" + df["family"].astype(str)

# =====================================================================================
# 4. THE TARGET: DAILY UNITS SOLD (learned as log(1 + sales))
# =====================================================================================
print("4. Building the target ...")
df["sales_log"] = np.log1p(df["sales"])

# A product that never sold at a store in the training period is always 0, which is too easy
# to predict. Those rows are removed so they cannot make the scores look better than they are.
max_train_sales = df[df["date"] < TEST_START].groupby(["store_nbr", "family"], observed=True)["sales"].max()
max_train_sales = max_train_sales.rename("max_train_sales").reset_index()
df = df.merge(max_train_sales, on=["store_nbr", "family"], how="left", validate="many_to_one")
never_sold = df["max_train_sales"] == 0
print(f"   removed {never_sold.sum():,} rows of store-families that never sold in the training period")
df = df[~never_sold]

df = df[df["date"] >= TRAIN_FROM]
df = df.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)  # time order for TimeSeriesSplit

categorical_features = ["store_nbr", "family", "city", "state", "store_type", "cluster"]
numeric_features = ["onpromotion", "promo_log", "year", "month", "day", "day_of_week", "day_of_year", "week_of_year",
                    "days_since_start", "is_weekend", "is_payday", "is_month_start", "days_to_christmas",
                    "is_earthquake_period", "is_national_holiday", "is_regional_holiday", "is_local_holiday",
                    "is_event", "is_work_day", "oil_price"]
pair_feature = ["store_family"]
features = categorical_features + numeric_features + pair_feature
for column in categorical_features + pair_feature:
    df[column] = df[column].astype(str)


# =====================================================================================
# 6. PIPELINE: PREPROCESSING + MODEL IN ONE OBJECT
#    numbers    -> missing values filled with the median
#    categories -> number codes
#    store_family -> that pair's usual (average log) sales, learned from training rows only
#    Inside cross-validation the whole pipeline is re-fitted on each training fold.
# =====================================================================================
preprocessing = ColumnTransformer([
    ("numbers", SimpleImputer(strategy="median"), numeric_features),
    ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical_features),
    ("usual_level", TargetEncoder(target_type="continuous", random_state=RANDOM_STATE), pair_feature),
])
