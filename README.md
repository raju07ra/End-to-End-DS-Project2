# End-to-End Retail Sales Forecasting

## Project Overview
This repository contains a complete data science pipeline designed to forecast daily sales for retail stores. The project addresses the "inventory distortion" problem—balancing the risk of stockouts against the cost of overstocking.

Using the **Rossmann Store Sales** dataset, I built a supervised learning model to predict 6 weeks of future sales. The solution utilizes a **LightGBM** regressor, chosen for its efficiency with tabular data and ability to handle categorical features.

## Problem Statement
Store managers often rely on historical averages to order stock. This method fails to account for complex factors like:
- Interactions between promotions and holidays.
- Seasonality (weekly and annual patterns).
- Competitor proximity.

The goal of this project was to improve forecast accuracy over a naïve baseline to directly support better inventory decision-making.

## Methodology
The project follows a standard data science workflow:

1.  **Data Preprocessing**:
    - Merged store metadata (type, assortment, competition distance) with daily sales records.
    - Filtered out closed days (zero sales) to focus on operational demand.
    - Imputed missing values in `CompetitionDistance` using the median, assuming missing data implies typical market conditions.

2.  **Feature Engineering**:
    - **Time-Series Features**: Generated Lag-7 (sales from last week) and Rolling Mean-14 (average of last two weeks) to capture trends.
    - **Date Features**: Extracted Day, Month, Year, and WeekOfYear to capture seasonality.
    - **Note**: A time-based split was strictly enforced. The model was trained on past data and validated on the final 6 weeks to prevent data leakage.

3.  **Modeling**:
    - Used **LightGBM (Gradient Boosting)**.
    - Tuned hyperparameters (learning rate, tree depth) to prevent overfitting.
    - Evaluated using **Mean Absolute Error (MAE)** and **RMSE**.

4.  **Explainability**:
    - Applied **SHAP (SHapley Additive exPlanations)** to interpret the "black box" model and identify that Promotions and Competitor Distance are the top drivers of sales.

## Results
The model was tested on a hold-out set of the final 6 weeks of data.

| Model | MAE (Mean Absolute Error) | Interpretation |
| :--- | :--- | :--- |
| Naïve Baseline | ~1,492 | Predicts sales will be exactly the same as last week. |
| **LightGBM Model** | **~746** | **Reduced error by ~50%.** |

## Repository Structure

- **`retail_forecast.ipynb`**: The main notebook. It handles everything from downloading the data (automatically) to training the model and generating the final SHAP plots.
- **`requirements.txt`**: Lists the exact library versions used to ensure the code runs on any machine.

## How to Run This Code
1.  Clone this repository.
2.  Install the required libraries:
    ```bash
    pip install -r requirements.txt
    ```
3.  Open `retail_forecast.ipynb` in Jupyter Lab, Jupyter Notebook, or Google Colab.
4.  Run all cells. The notebook includes a script to download the dataset directly from a public mirror, so you do not need to manually download CSV files.

## Future Improvements
- **External Data**: Integrating local weather data or Google Trends could further improve accuracy.
- **Granularity**: The current model predicts total store sales. A future version could predict sales per product category (SKU level).
