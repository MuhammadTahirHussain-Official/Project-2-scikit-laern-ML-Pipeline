import joblib
import numpy as np
import pandas as pd

model = joblib.load("sales_pipeline.joblib")

new_row = pd.DataFrame([{
    "store_nbr": "1", "family": "AUTOMOTIVE", "city": "Quito", "state": "Pichincha",
    "store_type": "D", "cluster": "13",
    "onpromotion": 0, "promo_log": 0.0, "year": 2017, "month": 8, "day": 1,
    "day_of_week": 1, "day_of_year": 213, "week_of_year": 31, "days_since_start": 1673,
    "is_weekend": 0, "is_payday": 0, "is_month_start": 1, "days_to_christmas": 146,
    "is_earthquake_period": 0, "is_national_holiday": 0, "is_regional_holiday": 0,
    "is_local_holiday": 0, "is_event": 0, "is_work_day": 0,
    "oil_price": 49.19, "days_to_holiday": 10.0, "days_since_holiday": 30.0,
}])

pred = np.clip(np.expm1(model.predict(new_row)), 0, None)
print("Predicted sales:", round(float(pred[0]), 2))