#Demand-Driven Inventory Forecasting for Retail

##Project Overview
Effective inventory management is critical for retail profitability. This project delivers an end-to-end machine learning solution to predict daily product demand for individual stores. By leveraging historical sales data from the Rossmann Store Sales dataset, we developed a supervised learning pipeline using -LightGBM- and -time-series feature engineering-

The goal is to move beyond naïve averages and capture complex patterns like seasonality, holidays, and promotional impacts to reduce stockouts and overstock waste.

# Key Features
 :Robust Data Pipeline: Automatic data acquisition and cleaning of store sales and metadata.
:Advanced Feature Engineering: Implementation of time-series specific features including:
    -Autoregressive Lags (Sales_Lag_7)
    - Rolling Window Statistics (14-day Moving Averages)
    -Date-part extraction (Year, Month, Day, WeekOfYear)
Model:Gradient Boosting Decision Tree (LightGBM) optimized for regression tasks.
Validation:Time-Series Cross-Validation (training on past, testing on future) to prevent data leakage.
Interpretability:SHAP (SHapley Additive exPlanations) analysis to identify key drivers of sales.

## 📂 Repository Structure
* `retail_forecast.ipynb`: The main Jupyter Notebook containing the full workflow (Data Loading -> EDA -> Modeling -> Evaluation).
* `requirements.txt`: List of Python dependencies required to run the project.
* `README.md`: Project documentation.

## 🛠️ Installation & Usage
1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/raju07ra/End-to-End-DS-Project2.git](https://github.com/raju07ra/End-to-End-DS-Project2.git)
    ```
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Run the analysis:**
    Open `retail_forecast.ipynb` in Jupyter Notebook or Google Colab and run all cells.
    *Note: The notebook includes a script to automatically download the necessary dataset from a public mirror, so no manual data download is required.*

## 📊 Results
The model was evaluated on the final 6 weeks of sales data:
* **Baseline Error (Naïve):** ~1,492 units (MAE)
* **Model Error (LightGBM):** ~746 units (MAE)

**Impact:** The model reduced forecast error by approximately **50%**, offering significant potential for optimizing inventory levels and reducing daily operational risk.

## 📜 License
This project is for educational purposes as part of the End-to-End Data Science Module.
