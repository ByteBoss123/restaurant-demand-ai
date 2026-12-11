# Getting the data

Source: Kaggle competition "Recruit Restaurant Visitor Forecasting" (Recruit Holdings, 2017).
Real, anonymized records from two Japanese restaurant systems: AirREGI (point of sale /
reservations) and Hot Pepper Gourmet.

1. Accept the competition rules at https://www.kaggle.com/c/recruit-restaurant-visitor-forecasting
2. `kaggle competitions download -c recruit-restaurant-visitor-forecasting`
3. Unzip `air_visit_data.csv`, `air_reserve.csv`, `air_store_info.csv` into `data/raw/`.

`src/rda/ingest.py` checks the SHA-256 of `air_visit_data.csv` and refuses a file that
differs from the original. Files used here: 252,108 visit rows (829 restaurants,
2016-01-01 to 2017-04-22), 92,378 reservations (314 restaurants), 829 store rows.
