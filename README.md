# Nairobi Property Price Explorer

A Streamlit web application for exploring Nairobi apartment and townhouse prices. The app cleans and analyzes property listings, estimates prices from property characteristics, and ranks locations by a configurable value score.

The dashboard is intended for general market exploration and should not be used as a substitute for professional property valuation.

## Features

- **Explore the market:** Compare median prices by location and bedroom count for apartments and townhouses.
- **Price estimator:** Predict a price from property type, location, bedrooms, bathrooms, and house size.
- **Likely price range:** Display an estimated range based on 10th and 90th percentile residual values from out-of-fold predictions.
- **Best place to buy:** Rank locations by affordability, value per bedroom, and market depth. Each ranking factor can be adjusted with sliders.
- **Automatic data preparation:** Converts house sizes in square meters, hectares, or acres and excludes vacant land and commercial listings.

## Technology

- Python
- Streamlit
- pandas and NumPy
- Matplotlib
- scikit-learn

The prediction model is a log-transformed `GradientBoostingRegressor` inside a scikit-learn pipeline. Categorical features are one-hot encoded, while numeric features are median-imputed.

## Project Structure

```text
.
|-- app.py                            # Streamlit dashboard
|-- app.ipynb                         # Data analysis notebook
|-- data/
|   `-- Nairobi propertyprices.csv    # Source listing data
|-- outputs/
|   |-- homes_clean.csv               # Processed apartment/townhouse listings
|   |-- location_summary.csv          # Location-level summary
|   `-- price_model.joblib            # Saved model from the notebook workflow
|-- correlation_matrix.png            # Analysis visualization
`-- README.md
```

The Streamlit app loads and trains directly from `data/Nairobi propertyprices.csv`; it does not currently load `outputs/price_model.joblib` at runtime.

## Getting Started

### Prerequisites

- Python 3.10 or newer
- pip

### Installation

1. Clone the repository:

   ```powershell
   git clone https://github.com/patience9kyalo/house-pred.git
   cd house-pred
   ```

2. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the required packages:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install streamlit pandas numpy matplotlib scikit-learn
   ```

## Run the App

From the project root, run:

```powershell
streamlit run app.py
```

Streamlit will print a local URL, normally `http://localhost:8501`.

## Data Requirements

The app expects the source CSV at:

```text
data/Nairobi propertyprices.csv
```

The CSV should contain these columns:

| Column | Description |
|---|---|
| `Price` | Listing price, with or without currency formatting |
| `propertyType` | Property type, such as Apartment or Townhouse |
| `Location` | Property location |
| `Bedroom` | Number of bedrooms |
| `bathroom` | Number of bathrooms |
| `House size` | House area in square meters, hectares, or acres |

The app normalizes the misspelled property type `Townhuse` to `Townhouse`. House values above `2000 m²` are treated as likely mis-filed land values and excluded from size-based calculations.

## Model and Value-Score Behavior

- Listings with fewer than five entries for a location are grouped as `Other` in the prediction model.
- The price range is estimated from residuals produced by 5-fold cross-validation.
- A location appears in the value-ranking table only when it has at least five listings and at least three listings with known house size.
- The value score combines:
  - 40% affordability per square meter by default
  - 30% value per bedroom by default
  - 30% market depth by default

Weights can be changed in the **Best place to buy** tab.

## Notes

- Results depend on the quality and currency of the source dataset.
- The model is trained each time the app starts.
- Unknown locations are handled as `Other` for prediction.
- Missing house size is supported and displayed to the model as an unknown value.
