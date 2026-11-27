# Air Quality Analysis in Poland (ESA Network)

Cross-sectional data cleaning, geospatial exploratory data analysis (EDA), and machine learning pipeline for outdoor $\text{PM}_{2.5}$ air quality monitoring across **1,620 school stations** in Poland.

**Data source:** Educational Anti-Smog Network (ESA) by NASK-PIB via `dane.gov.pl` (CC0 1.0 license; snapshot from `2026-11-14 20:00:00`).

---

## Project Structure

```text
esa-air-quality-ml/
├── data/
│   ├── external/          # Cached Poland GeoJSON boundary (auto-downloaded)
│   ├── processed/         # Cleaned dataset for visual EDA (smog_clean.csv)
│   └── raw/               # Raw ESA dataset (smog.csv)
├── figures/               # Exported high-DPI charts and maps
├── notebooks/
│   ├── 01_data_cleaning_fe.ipynb   # Data audit, anomaly detection, feature engineering
│   ├── 02_eda.ipynb                # Spatial & statistical EDA, GIOŚ index analysis
│   └── 03_ml_modeling.ipynb        # [In Progress] Spatial CV regression modeling
├── src/
│   ├── __init__.py
│   ├── preprocessing.py   # Reusable cleaning, imputation & feature engineering utilities
│   └── visualization.py   # Plotting and geospatial mapping utilities
├── .gitignore
├── README.md
└── requirements.txt
```

## Key Methodology & Findings
### 1. Domain-Aware Anomaly Detection (No Blind IQR Clipping)
* Verified permanent ASCII `?` encoding corruption in source text columns across 4 encodings; dropped corrupted identifiers in favor of exact GPS coordinates.
* Removed 18 physically invalid records (4 indoor sensors with $T > 15^\circ\text{C}$, 8 zero-PM readings, 5 inverted $\text{PM}_{2.5} > \text{PM}_{10}$ readings, 1 malfunctioning particulate sensor) while **preserving genuine extreme smog episodes** ($>300\ \mu\text{g/m}^3$).
* Used a spatial **BallTree (Haversine distance, 7 nearest neighbors)** to detect faulty lowland barometers without falsely flagging valid mountain stations.

### 2. Leakage-Free Design
* Confirmed `PM10_AVG` and `PM25_AVG` collinearity ($r = 0.99$) and excluded `PM10_AVG` from candidate predictors to prevent target leakage.
* Separated EDA imputation (`impute_weather_for_eda`) from downstream ML modeling, where imputation will be fitted strictly inside cross-validation pipelines.

### 3. Exploratory Insights
* **North–South Divide:** 52.5% of stations recorded Good or Very Good air quality (mostly northern/northeastern Poland), while 16.5% experienced Bad or Very Bad air quality ($>75\ \mu\text{g/m}^3$), concentrated in southern valleys.
* **Heating-Season Effect:** Median $\text{PM}_{2.5}$ jumps from 7.39 $\mu\text{g/m}^3$ ($T > 6^\circ\text{C}$) to 56.66 $\mu\text{g/m}^3$ ($T < 2^\circ\text{C}$)


![Spatial Distribution of PM2.5 in Poland](figures/eda_map_pm25.png)
![PM2.5 vs Temperature and PM10 Collinearity](figures/eda_bivariate.png)

---
## Limitations
* **Single-point-in-time snapshot:** Data was collected during a single November evening (`2026-11-14 20:00:00`), meaning the analysis captures a spatial cross-section rather than diurnal cycles, multi-day accumulation episodes, or full seasonal dynamics.
* **Missing meteorological & emission covariates:** The dataset lacks wind speed/direction, planetary boundary-layer height, explicit elevation above sea level (represented only indirectly via unreduced station pressure), and direct local emission inventories (e.g., solid-fuel heating density or traffic).
* **Raw source artifacts:** Polish diacritics in text columns are permanently corrupted as ? in the upstream CSV file, and 8 pairs of distinct schools share locality-centroid coordinates.

---
## Setup & Usage

```bash
# 1. Clone the repository
git clone https://github.com/katarzynabalos/esa-air-quality-ml.git
cd esa-air-quality-ml

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook
```
Run the notebooks in order: 01_data_cleaning_fe.ipynb $\to$ 02_eda.ipynb

## Roadmap

* [x] Data quality audit, spatial anomaly detection & feature engineering (01_data_cleaning_fe.ipynb)
* [x] Geospatial & statistical EDA (02_eda.ipynb)
* [ ] Regression modeling (03_ml_modeling.ipynb): baseline vs. tree-based models, spatial cross-validation, and SHAP error analysis