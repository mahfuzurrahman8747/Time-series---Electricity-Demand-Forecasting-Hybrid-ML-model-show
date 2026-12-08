# Hourly Electricity-Demand Forecasting for Bangladesh

**A comparative, time-ordered evaluation of statistical, machine-learning, and neural-network forecasting models**

## Abstract

This project develops and evaluates hourly electricity-demand forecasts for Bangladesh by integrating national electricity-system observations with division-level meteorological data. The study compares an exogenous StatsForecast AutoARIMA model, Gradient Boosting, XGBoost, and a residual artificial neural network (ANN). Predictor variables include cyclic hour-of-day indicators, mean temperature, mean wind speed, and demand lags of one and 23 rows. Model performance is assessed using three chronological six-month test windows rather than random train-test sampling. The saved metrics are rolling one-step/next-retained-observation scores using observed test-period demand lags and weather, not fixed-origin six-month forecasts.

Across the saved seed-0 holdout results, the residual ANN achieved the lowest MAE in all three experiments: 175.583 MW for 2023, 173.363 MW for 2024, and 168.763 MW for 2025. The corresponding RMSE values were 306.265 MW, 249.468 MW, and 239.343 MW, while R² ranged from 0.9801 to 0.9884. The ANN also outperformed persistence and seasonal-naive baselines in every test window. Results are period-specific out-of-sample estimates and do not establish causality or guarantee future accuracy.

**Keywords:** electricity demand; time-series forecasting; Bangladesh; load shedding; weather variables; AutoARIMA; XGBoost; gradient boosting; artificial neural network

> **Current-source note:** Use the files at the project root as the active
> documentation and results. `_audit_backup/` is a historical snapshot with
> older metrics, metadata, and at least one outdated wind-speed unit; do not
> cite it as the current run.

---

## 1. Research Objective

The principal objective is to forecast national hourly electricity demand using information available at forecast time:

1. combine national demand and load-shedding observations with hourly weather observations;
2. construct a chronology-aware feature matrix containing cyclic time indicators, weather summaries, and historical demand lags;
3. tune candidate model configurations using time-ordered data;
4. evaluate all models on three cumulative chronological holdout periods;
5. preserve trained estimators and preprocessing objects for reuse and interactive forecasting.

The target variable is `demand_mw`, and the analysis distinguishes recorded demand from latent unconstrained demand. Because load shedding may constrain observed consumption, `load_shedding` is retained for diagnostics and is not used as a forecast predictor.

---

## 2. Data Sources and Study Period

### 2.1 Electricity-system data

The EDA notebook describes the electricity-system source as a Mendeley dataset containing hourly PGCB-derived generation, demand, load-shedding, and fuel-mix observations. The raw PGCB file used by the checked-in workflow is `pgcb_V1_raw.csv`, but that file is stored outside this project directory and is not redistributed here.

### 2.2 Weather data

Hourly weather observations were obtained for Dhaka, Chattogram, Rajshahi, Khulna, Sylhet, and Barishal through Meteostat for 2020-01-01 through 2025-12-31. Meteostat wind speed is stored in km/h. For each timestamp, temperature and wind speed were averaged across the six available regional series. The resulting variables are `temp_mean` and `wspd_mean`.

| Location | Meteostat station |
|---|---:|
| Dhaka | 41923 |
| Chattogram | 41978 |
| Rajshahi | 41895 |
| Khulna | 41947 |
| Sylhet | 41891 |
| Barishal | 41950 |
| Rangpur | 41859 |

The checked-in workflow code and `merged_all_divisions_weather_data.csv` include Dhaka, Barishal, Chattogram, Khulna, Rajshahi, and Sylhet. The Rangpur station is listed in the EDA narrative but is not represented in the weather merge as checked in.

### 2.3 Prepared datasets

| Dataset | Rows | Range | Purpose |
|---|---:|---|---|
| `merged_all_divisions_weather_data.csv` | 45,697 | 2020-01-01 00:00 to 2025-12-31 23:00 | Regional weather merge |
| `cleaned_combined_data.csv` | 42,611 | 2020-01-01 03:00 to 2025-12-31 23:00 | Demand, load-shedding, and weather records |
| `cleaned_min_hours_23.csv` | 36,547 | 2021-01-02 01:00 to 2025-12-31 23:00 | Modeling input satisfying the 23-distinct-hours-per-day criterion |

After lag feature construction removes initial observations, the full-history model metadata reports 36,524 usable modeling rows.

### 2.4 Cleaning and completeness rules

The EDA notebook applies the following screening rules:

- weather tables are merged on timestamp and reduced to complete rows;
- demand below 3,500 MW is removed;
- demand above 20,000 MW is removed;
- load shedding above 1,500 MW is removed;
- mean wind speed above 30 km/h is removed;
- retained dates must contain at least 23 distinct hour-of-day values.

These thresholds are data-specific screening rules in the notebook, not general or meteorological severity thresholds.

---

## 3. Feature Engineering

The final six-predictor feature matrix is:

| Feature | Definition |
|---|---|
| `hour_sin` | `sin(2π × hour / 23)` |
| `hour_cos` | `cos(2π × hour / 23)` |
| `temp_mean` | Mean temperature across the included regional weather observations |
| `wspd_mean` | Mean wind speed across the included regional weather observations |
| `lag1` | Demand recorded one row earlier |
| `lag23` | Demand recorded 23 rows earlier |

The lag features are row shifts, not timestamp-interval guarantees. In the
checked-in modeling dataset, 1,588 consecutive-row intervals are longer than
one hour. Of the 36,524 usable `lag23` values, none is exactly 23 elapsed
hours earlier: 33,902 are 24 hours earlier, and the rest span longer gaps.
Therefore, `lag23` means the value 23 retained rows earlier, not a guaranteed
23-hour lag. The model also declares an hourly frequency, so its time-step
interpretation is approximate on this irregular row sequence.

```mermaid
flowchart LR
    A[Demand and load shedding] --> C[National hourly dataset]
    B[Six regional weather series] --> D[Weather aggregation]
    D --> C
    C --> E[Cleaning and daily completeness]
    E --> F[Hour encoding and row-lag features]
    F --> G[Chronological train-test experiments]
    G --> H[Comparative metrics and saved artifacts]
```

![Analytical and modeling workflow](paper_figures/Fig1_workflow.png)

*Figure 1. End-to-end project workflow: data integration, preprocessing, feature engineering, model comparison, and artifact generation.*

---

## 4. Exploratory Analysis

The historical demand profile contains both strong intraday variation and longer-term changes. The EDA plots support cycle identification and motivate time-respecting validation.

![Long-term national electricity demand](paper_figures/Fig1_long_term_demand.png)

*Figure 2. National hourly electricity-demand series across the study period.*

![Hourly demand distribution](paper_figures/Fig2_demand_distribution.png)

*Figure 3. Distribution of hourly demand observations.*

![Mean demand by hour of day](paper_figures/Fig2_hourly_demand_profile.png)

*Figure 4. Mean electricity demand for each hour of the day. The profile is a historical aggregate, not an individual forecast.*

![Demand by hour and day of week](paper_figures/Fig3_hour_day_heatmap.png)

*Figure 5. Combined intraday and weekday demand patterns.*

![Monthly mean demand](paper_figures/Fig4_monthly_demand.png)

*Figure 6. Monthly average demand; it summarizes seasonal level changes in the prepared series.*

![Temperature-demand relationship](paper_figures/Fig5_temperature_demand.png)

*Figure 7. Relationship between aggregated temperature and electricity demand. The figure is exploratory and does not establish causality.*

![Feature correlation diagnostics](paper_figures/Fig6_feature_correlation_diagnostics.png)

*Figure 8. Correlation diagnostics among demand, weather, lag, and time-derived variables.*

---

## 5. Forecasting Models

### 5.1 Gradient Boosting

The final notebook uses `GradientBoostingRegressor` with:

- 450 estimators;
- learning rate 0.06911732876051693;
- maximum depth 6;
- minimum samples split 8;
- minimum samples per leaf 12;
- subsample 0.6863169479272837;
- Huber loss;
- random state 42.

### 5.2 XGBoost

The final notebook uses `XGBRegressor` with the explicit configuration recorded in `model_hyperparameters.csv`, including 900 estimators, learning rate 0.046544298270924635, maximum depth 4, and regularized squared-error objective.

### 5.3 Residual ANN

The ANN is a residual MLP with dense widths 256, 256, 128, 64, and 32, GELU activations, AdamW optimization, learning rate 0.001, weight decay 0.00001, batch size 256, and 300 epochs. The training loop is not shuffled and uses MSE loss.

### 5.4 StatsForecast AutoARIMA

The final SARIMA-labeled artifact is a StatsForecast AutoARIMA fit with hourly frequency, season length 23, and six exogenous regressors: `hour_sin`, `hour_cos`, `temp_mean`, `wspd_mean`, `lag1`, and `lag23`. This matches the columns passed to AutoARIMA in `final_model.ipynb` and the saved `M_SF.pkl` artifact. The checked-in hyperparameter reference specifies:

- `max_p = 4`
- `max_q = 4`
- `max_P = 2`
- `max_Q = 2`
- `max_order = 6`
- approximation enabled

---

## 6. Experimental Design

The final model notebook uses three cumulative, chronological experiments:

| Experiment | Training and prior data | Test period |
|---:|---|---|
| 1 | 2021-01-01 to 2023-06-30 | 2023-07-01 to 2023-12-31 |
| 2 | 2021-01-01 to 2024-06-30 | 2024-07-01 to 2024-12-31 |
| 3 | 2021-01-01 to 2025-06-30 | 2025-07-01 to 2025-12-31 |

The tree-based and ANN models fit a `StandardScaler` on training features
only; AutoARIMA receives the six raw features as exogenous regressors. The
target values in each test window are not used to fit that experiment's model.
However, the notebook constructs lag features on the full ordered
dataset before splitting it. Consequently, every model—including Gradient
Boosting, XGBoost, ANN, and AutoARIMA—uses observed `lag1` and `lag23` values
for test rows. The temperature and wind-speed inputs are also observed test
weather, not archived weather forecasts.

These scores describe rolling one-step/next-retained-observation evaluation
across six-calendar-month test windows, conditional on observed prior demand
and observed weather. They are not fixed-origin forecasts recursively
generated for six months, and they do not measure end-to-end operational
forecast accuracy when future demand lags and weather must be predicted. The
Streamlit inference path instead recursively constructs future demand lags
from predictions and holds the user-entered weather constant.

### 6.1 Evaluation metrics

- **MAE:** mean absolute prediction error, in MW;
- **RMSE:** root mean squared prediction error, in MW;
- **MAPE:** mean absolute percentage error;
- **NRMSE:** normalized root mean squared error;
- **R²:** proportion of variance explained by the model;
- **Bias:** signed mean prediction error.

Lower values are preferable for MAE, RMSE, MAPE, NRMSE, and absolute bias. R² is a regression goodness-of-fit statistic, not classification accuracy.

---

## 7. Results

The following values are direct results in `model_results_top.csv`.

| Experiment | Test period | Model | MAE (MW) | RMSE (MW) | MAPE (%) | R² | Bias (MW) |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | 2023-07-01–2023-12-31 | ANN | 175.583 | 306.265 | 1.676 | 0.9801 | 5.680 |
| 1 | 2023-07-01–2023-12-31 | Gradient Boosting | 189.379 | 321.323 | 1.800 | 0.9781 | 24.798 |
| 1 | 2023-07-01–2023-12-31 | XGBoost | 198.640 | 333.844 | 1.881 | 0.9764 | 39.199 |
| 1 | 2023-07-01–2023-12-31 | SARIMA | 322.658 | 502.374 | 3.126 | 0.9465 | 101.912 |
| 2 | 2024-07-01–2024-12-31 | ANN | 173.363 | 249.468 | 1.562 | 0.9870 | 15.724 |
| 2 | 2024-07-01–2024-12-31 | Gradient Boosting | 182.289 | 265.745 | 1.645 | 0.9853 | 22.860 |
| 2 | 2024-07-01–2024-12-31 | XGBoost | 189.007 | 269.251 | 1.705 | 0.9849 | 28.081 |
| 2 | 2024-07-01–2024-12-31 | SARIMA | 404.006 | 552.116 | 3.858 | 0.9364 | -9.799 |
| 3 | 2025-07-01–2025-12-31 | ANN | 168.763 | 239.343 | 1.426 | 0.9884 | 13.667 |
| 3 | 2025-07-01–2025-12-31 | Gradient Boosting | 181.464 | 266.434 | 1.534 | 0.9856 | 28.389 |
| 3 | 2025-07-01–2025-12-31 | XGBoost | 192.080 | 276.982 | 1.622 | 0.9844 | 44.795 |
| 3 | 2025-07-01–2025-12-31 | SARIMA | 389.011 | 562.181 | 3.548 | 0.9358 | -161.335 |

### 7.1 Key findings

1. **The residual ANN is consistently the best model by MAE**, with 175.583 MW, 173.363 MW, and 168.763 MW in the 2023, 2024, and 2025 test windows.
2. **Performance improves over time**, with ANN RMSE decreasing from 306.265 MW to 239.343 MW and R² increasing from 0.9801 to 0.9884.
3. **Gradient Boosting is the strongest tree-based alternative**, ranking second in every experiment.
4. **Both simple baselines are substantially weaker** than the four learned models. Persistence MAE ranges from 358.902 to 367.557 MW, while seasonal-naive MAE ranges from 584.392 to 668.592 MW.
5. **Extreme conditions remain difficult**: in the 2025 test, the rapid-demand-rise subset produced 492.482 MW MAE for the ANN and 580.369 MW for Gradient Boosting.

### 7.2 Baseline comparison

| Experiment | Persistence MAE (MW) | Persistence RMSE (MW) | Seasonal-naive MAE (MW) | Seasonal-naive RMSE (MW) |
|---:|---:|---:|---:|---:|
| 1 | 361.380 | 527.910 | 598.303 | 868.797 |
| 2 | 358.902 | 483.602 | 668.592 | 939.536 |
| 3 | 367.557 | 494.236 | 584.392 | 803.570 |

### 7.3 Stress-period evidence

For the 2025 holdout, the ANN has the lowest MAE overall (168.763 MW) and on the peak-demand subset (183.785 MW). It also records the smallest peak-demand mean shortfall at 136.742 MW, compared with 147.780 MW for Gradient Boosting and 164.740 MW for XGBoost.

| 2025 subset | ANN MAE (MW) | Gradient Boosting MAE (MW) | XGBoost MAE (MW) | SARIMA MAE (MW) |
|---|---:|---:|---:|---:|
| All test observations | 168.763 | 181.464 | 192.080 | 389.011 |
| Peak demand (N=861) | 183.785 | 201.667 | 221.739 | 298.211 |
| Rapid demand rise (N=97) | 492.482 | 580.369 | 627.856 | 1,036.225 |
| Rapid demand fall (N=49) | 566.596 | 623.396 | 615.790 | 820.476 |
| Hot-weather proxy (N=102) | 188.676 | 189.504 | 189.600 | 204.893 |
| Load-shedding observations (N=1,302) | 177.743 | 194.987 | 210.735 | 313.662 |

These stress metrics are diagnostic and should not be interpreted as independent validation experiments.

### 7.4 Comparative figures

![MAE comparison](paper_figures/Fig7A_MAE_comparison.png)

*Figure 9. MAE comparison across models and experiments. Test periods differ and must be read together with the experiment label.*

![RMSE comparison](paper_figures/Fig7B_RMSE_comparison.png)

*Figure 10. RMSE comparison across models and experiments.*

![R-squared comparison](paper_figures/Fig7C_R2_comparison.png)

*Figure 11. R² comparison across models and experiments.*

![Temporal stability diagnostics](paper_figures/Fig7_temporal_stability_diagnostics.png)

*Figure 12. Temporal stability diagnostics across the three holdout experiments.*

![Example 23-hour forecast](paper_figures/Fig8_actual_vs_predicted_23h.png)

*Figure 13. Example 23-hour actual-versus-predicted demand profile from Experiment 3.*

**Do not use the current `paper_figures/Fig9_SARIMA_prediction_interval.png` as a result figure.** The checked-in image shows forecasts near zero and an interval on the order of \(10^8\) MW, which is inconsistent with the demand scale. Regenerate and validate this figure before publication.

![Residual diagnostics](paper_figures/Fig10_residuals.png)

*Figure 14. Residual diagnostics for the selected model evaluation.*

![Residual distribution](paper_figures/Fig11_residual_distribution.png)

*Figure 15. Distribution of forecast residuals.*

![Global SHAP summary](paper_figures/Fig12_SHAP_global.png)

*Figure 16. Global SHAP summary for the Experiment 3 Gradient Boosting model. SHAP values indicate model contribution, not causality.*

---

## 8. SARIMA-1S and Information-Parity Supplements

The package includes standalone reproducibility scripts for SARIMA-1S and the
Table IX information-parity analysis:

- `sarima_1s_reproducibility.py` provides a script for SARIMA-1S with 23-record seasonal
  differencing and statsmodels `SARIMAX`;
- it uses the fixed `(2,0,0)(1,0,1)[23]` configuration and one-step Kalman
  forecasts;
- observed demand advances the filter between test rows and observed weather
  supplies the exogenous test values;
- it reports MAE, RMSE, MAPE, NRMSE, R² and bias;
- it writes per-experiment forecasts and a combined result summary under
  `reproducibility_outputs/`;
- `information_parity_reproducibility.py` refits Gradient Boosting and XGBoost
  with the like-for-like, extended-lag and 23-record-differenced feature sets
  described in Table IX.

Both scripts now use a half-open date interval: the configured end date is
inclusive, and the actual filter ends at midnight on the following day. This
includes all retained Dec. 31 observations and aligns the supplementary test
windows with the main notebook. Both regenerated result sets record sample
counts (`N`) of 3,427 rows in 2023, 3,519 in 2024, and 4,117 in 2025. The
SARIMA-1S outputs include a forecast CSV for each experiment and a combined
summary under `reproducibility_outputs/`.

Run both scripts from the project directory:

```bash
python sarima_1s_reproducibility.py
python information_parity_reproducibility.py
```

The SARIMA supplement estimates parameters on each training window and
produces one-step-ahead predictions by filtering the ordered observed path
with those fixed parameters. Each observed test demand therefore informs
later test-row predictions; this is not a fixed-origin multi-step forecast.

---

## 9. Hyperparameter Tuning

The tuning notebook defines a final six-calendar-month holdout. AutoARIMA
candidate selection is separate: the three configurations are compared by
five-window rolling cross-validation on the earlier training partition
(`h=23`, `step_size=24`, `refit=True`). The broadest configuration recorded
the lowest cross-validation RMSE, 234.456988, with `season_length = 23`,
`max_p = 4`, `max_q = 4`, `max_P = 2`, `max_Q = 2`, and `max_order = 6`.
That score is not a result on the final six-month holdout.

The notebook also uses 100-trial Optuna searches for XGBoost and Gradient
Boosting.

This cross-validation score is a candidate-selection result, not an
independent final-period estimate. The final notebook separately specifies
fixed configurations for full experimental evaluation.
The saved tuning output also includes possible-convergence warnings for some
AutoARIMA fits, so the recorded score does not establish that every candidate
fit converged.

The tuning search spaces are preserved in:

- `paper_figures/Table_hyperparameter_search_spaces.csv`
- `paper_figures/Table_hyperparameter_search_spaces.png`

---

## 10. Saved Outputs

| Path | Purpose |
|---|---|
| `cleaned_combined_data.csv` | Cleaned demand-weather dataset |
| `cleaned_min_hours_23.csv` | Modeling dataset meeting the daily completeness criterion |
| `model_results_top.csv` | Saved comparative metrics |
| `stress_period_results.csv` | Stress-period metrics written by `final_model.ipynb` |
| `peak_underforecast_results.csv` | Peak-hour under-forecast metrics written by `final_model.ipynb` |
| `baseline_results.csv` | Persistence and seasonal-naive baseline metrics written by `final_model.ipynb` |
| `model_hyperparameters.csv` | Final explicit settings and tuning notes |
| `paper_figures/` | Publication-oriented figures |
| `saved_models/M_GBoosting.pkl` | Fitted Gradient Boosting model |
| `saved_models/M_XGBoost.pkl` | Fitted XGBoost model |
| `saved_models/M_XGBoost.json` | Portable XGBoost model |
| `saved_models/M_ANN.pth` | Fitted residual ANN weights |
| `saved_models/M_SF.pkl` | Fitted StatsForecast model |
| `saved_models/M_X_scaler.pkl` | StandardScaler |
| `saved_models/feature_name.json` | Ordered feature names |
| `saved_models/hourly_mean_demand.json` | Hourly demand fallback averages |
| `saved_models/model_metadata.json` | Targets, features, sample count, and configurations |

---

## 11. Reproducible Execution

### Environment

Use the packages in `requirements.txt`. A suitable setup is:

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name electricity-demand
```

Required feature families include pandas, NumPy, SciPy, scikit-learn, XGBoost, StatsForecast, Optuna, PyTorch, SHAP, Matplotlib, Seaborn, and Streamlit.

### Notebook sequence

Run the following notebooks from this directory:

1. `EDA.ipynb`
2. `Hyperparameter_tuning_of_models.ipynb`
3. `final_model.ipynb`
4. `Publication-quality.ipynb`

Several cells contain machine-specific absolute paths. Update them to the current raw data locations before rerunning. Use `cleaned_min_hours_23.csv` in this directory for the tuning and final model workflows.

### Scope of reproducibility

The checked-in main benchmark results cover the six-feature Gradient Boosting,
XGBoost, residual ANN, and StatsForecast AutoARIMA models, three chronological
test windows, persistence and seasonal-naive baselines, stress-period tables,
SHAP analysis, and saved artifacts. The test metrics are rolling one-step
scores using observed demand lags and observed weather, as described in
Section 6.

The `information_parity_reproducibility.py` script and its regenerated CSV
provide extended-lag and differenced-form runs for Gradient Boosting and
XGBoost across the full test windows. The `sarima_1s_reproducibility.py`
script and its per-experiment forecasts and combined summary provide the
SARIMA-1S results for those same windows. Both use an inclusive Dec. 31
endpoint implemented as an exclusive next-day bound. The regular-grid
elapsed-time-lag check, weather-noise and no-weather sensitivity tests, and
repeated-seed reruns remain author-reported and are not included as scripts.

The saved ANN and tree-model results in `model_results_top.csv` are the seed-0
/ random_state-42 run of `final_model.ipynb`.

### Optional Streamlit interface

```bash
python -m streamlit run streamlit_app.py
```

The interface loads saved estimators from `saved_models/` and recursively predicts hourly values. For the tree and neural-network artifacts, future lag values are earlier model predictions rather than observed demand.

See `STREAMLIT_GUIDE.md` for interface instructions and limitations.

---

## 12. Limitations

- The reported demand may be supply-constrained during load-shedding periods and is not necessarily latent electricity demand.
- Three holdout windows provide temporal evidence but do not replace an independently observed future test set.
- Model rankings vary between periods; no ranking should be generalized beyond the recorded windows.
- Lag features are row-based and may be unreliable if timestamps contain gaps.
- Daily completeness filtering is not the same as a guaranteed continuous hourly series.
- All main benchmark scores use observed test-period demand lags and observed weather; they are rolling one-step results, not fixed-origin multi-step forecasts or weather-forecast evaluations.
- Future weather and demand-lag inputs must be known or forecast for deployment; the retrospective test inputs are not all available in advance.
- The currently saved AutoARIMA prediction-interval figure is numerically implausible and must be regenerated before it is interpreted or published.
- The ANN and tree artifacts require the exact saved scaler and ordered feature list.
- Publication figures and saved artifacts reflect a particular package environment and dataset state. Re-run and record package versions for exact reproduction.
- Table IX information-parity runs are reproducible for Gradient Boosting and XGBoost through `information_parity_reproducibility.py`; regular-grid, weather-noise and repeated-seed runs remain author-reported; see "Scope of reproducibility" in Section 11.

---

## 13. Project Documentation

- [`WORKFLOW.md`](WORKFLOW.md): end-to-end methodology and execution procedure
- [`project_diagram.md`](project_diagram.md): detailed Mermaid process diagram
- [`STREAMLIT_GUIDE.md`](STREAMLIT_GUIDE.md): deployment and interface use
- [`final_model.ipynb`](final_model.ipynb): primary model implementation
- [`Hyperparameter_tuning_of_models.ipynb`](Hyperparameter_tuning_of_models.ipynb): tuning implementation
- [`Publication-quality.ipynb`](Publication-quality.ipynb): export and publication figure preparation
