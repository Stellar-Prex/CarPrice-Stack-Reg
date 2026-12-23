<h1 align="center">Team Analytics Avengers</h1>

# Used Car Price Prediction — Stacking Regressor Ensemble

End-to-end supervised regression pipeline that predicts used car resale prices (`selling_price`) using a two-level **Stacking Regressor** (`RandomForestRegressor`, `GradientBoostingRegressor`, and `XGBRegressor` as Level-0 base learners, combined by a `Ridge` Level-1 meta-regressor).

## Project Structure

- [used_car_price_stacking.ipynb](used_car_price_stacking.ipynb) — Full interactive Jupyter / Google Colab notebook covering EDA, preprocessing, feature engineering, stacking model training, evaluation (`RMSE`, `MAE`, `R²`), feature importance explainability, and sample inference.
- [car_price_pipeline.py](car_price_pipeline.py) — Modular Python script & CLI for training, saving, and running inference with the stacking pipeline.
- [requirements.txt](requirements.txt) — Required Python packages.

## Quick Start

1. Place your dataset (`cardekho_imputated.csv` or `cardekho_imputated.xlsx`) in this directory.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the Jupyter Notebook**:
   ```bash
   jupyter notebook used_car_price_stacking.ipynb
   ```
   Or upload `used_car_price_stacking.ipynb` to Google Colab (the data loader includes a Colab file-upload fallback).
4. **Or run via CLI**:
   ```bash
   python car_price_pipeline.py --data cardekho_imputated.xlsx
   ```
