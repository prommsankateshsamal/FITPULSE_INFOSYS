DOCUMENTATION - Fitness Project
Overview
--------
This project provides a small end-to-end example pipeline around a synthetic fitness dataset. It includes scripts to generate data, preprocess it, visualize it, train a simple classification model (Logistic Regression), save/load the model, and an interactive Streamlit frontend that exposes both visualizations and a prediction interface.

Goals
-----
- Produce a reproducible synthetic dataset representing simple health signals.
- Offer scripts for preprocessing and visualization that mirror the original Jupyter notebook.
- Train a simple classifier and persist it for later use.
- Provide a robust Streamlit frontend that shows interactive visualizations and allows users to input feature values and get a fitness classification (Fit/Not Fit).

Files and Purpose
-----------------
- `Fitness.ipynb` -- Original notebook extracted into scripts.
- `data_creation.py` -- Generates `fitness_data.csv` using numpy and pandas. Columns include: `heart_rate`, `weight`, `bmi`, `steps_per_day`, `sleep_hours`, `calories_consumed`, `water_intake_liters`, `workout_minutes`, `fit_status`.
- `data_preprocessing.py` -- Loads CSV, normalizes `fit_status` strings into numeric (1/0), performs sanity checks, and re-saves the standardized CSV. It is intentionally robust to minor label variations (e.g., 'fit', 'Fit', 'not fit').
- `data_visualization.py` -- Script-based visualizations using matplotlib, seaborn and Plotly for offline exploration.
- `model_training.py` -- Reads `fitness_data.csv`, trains a `LogisticRegression` model, and saves the trained model and feature order to `fitness_model.h5` using `pickle`.
- `interactive_prediction.py` -- A console-based interactive predictor which loads `fitness_model.h5` and prompts the user for feature values to classify.
- `streamlit_frontend.py` -- An intermediate Streamlit visualization app (kept for reference).
- `streamlit_fitness.py` -- The final Streamlit frontend. Loads `fitness_model.h5` and `fitness_data.csv` and shows:
  - Prediction sidebar: inputs for all features (in same order used by the model) and a Predict button.
  - Main area: interactive Plotly visualizations (count, BMI histogram, sleep hours boxplot, steps vs workout scatter, correlation heatmap, heart rate violin, steps histogram, weight vs BMI scatter, calories vs workout density/smoothed view, water intake histogram and box).
  - The app uses robust numeric coercion and per-plot fallbacks so visualization failures don't crash the app.
- `fitness_data.csv` -- generated dataset (may be large; recommended to add to `.gitignore` if you do not want it stored under version control).
- `fitness_model.h5` -- pickled model + features list created by `model_training.py`.
- `names.txt` -- names of contributors or notebook authors extracted from the original cells.
- `README.md` / `DOCUMENTATION.md` -- user-facing documentation and extended technical details.
- `requirements.txt` -- list of Python packages needed.

Technical Details and Rationale
-------------------------------
Data generation
- The synthetic dataset is intentionally simple and small (500 rows) for teaching/demonstration.
- Continuous features are sampled from plausible ranges (e.g., BMI 18.5-40, heart rate 60-130, steps 1000-25000) and rounded suitably.
- `fit_status` is generated as a balanced label for simplicity (half Fit, half Not Fit) and then rows are shuffled.

Preprocessing
- `data_preprocessing.py` performs minimal cleaning: it inspects for missing values, converts `fit_status` to numeric (1 for Fit, 0 for Not Fit), and saves back to CSV.
- Mapping is robust to common textual variations (cases, spacing, underscores).
- Other cleaning tasks (scaling, outlier removal) are intentionally omitted to keep the pipeline simple; these are suggested improvements.

Modeling
- A `LogisticRegression` from scikit-learn is used due to its simplicity and interpretability.
- Dataset is split 80/20 for train/test and the model is trained on raw numeric features.
- Model persistence: the trained scikit-learn model and the ordered list of feature names are saved together via `pickle` to `fitness_model.h5`. The feature order is critical to ensure interactive inputs map correctly to model columns.
- Note about `.h5` extension: it's used here as a filename convention only; the file contains a pickled Python object, not an HDF5 binary. If preferred, change the file extension to `.pkl` for clarity.

Frontend / Visualizations
- The main frontends are `streamlit_frontend.py` and `streamlit_fitness.py` (final). The latter is recommended to run.
- The frontend reads the canonical `fitness_data.csv` and coerces numeric columns with `pd.to_numeric(..., errors='coerce')` to be resilient to accidental string values or different serialization/line endings.
- Numeric NaNs after coercion are filled with column medians to avoid plot/fitting errors. This is a pragmatic choice; for production you would prefer to log and handle missing data explicitly.
- Each Plotly figure is created inside a small helper that catches exceptions and displays an error + summarized numeric table if a figure fails; the rest of the app continues to operate even if one plot fails.
- Plot types included:
  - Count histogram (Fit vs Not Fit)
  - BMI distribution histogram
  - Sleep hours boxplot by fitness
  - Steps vs Workout scatter (hover shows numeric values)
  - Correlation heatmap using `px.imshow` with `text_auto=True` for readability
  - Heart rate violin with points / box
  - Steps histogram
  - Weight vs BMI scatter (attempts OLS trendline if `statsmodels` is present)
  - Calories vs Workout density heatmap (falls back to scatter)
  - Water intake histogram and box

Why plots may have failed before
- Common causes observed while developing this app:
  - Running Streamlit from a different Python environment than the one where packages were installed — leads to `ModuleNotFoundError` for `plotly` or `statsmodels`.
  - Local file named `plotly.py` shadowing the real Plotly library; resolved by renaming user files.
  - Non-numeric data in numeric columns (e.g., due to CSV line endings, manual edits, or different label variants) causing functions expecting numeric arrays to fail. Solved by coercing to numeric and filling NaNs with median.
  - Using Plotly features that require optional dependencies (e.g., `trendline='ols'` requires `statsmodels`). The app now wraps trendline creation in try/except and falls back gracefully.

Running the app
---------------
1. Create and activate a virtual env (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Generate or ensure dataset exists:

```powershell
python .\data_creation.py
python .\data_preprocessing.py
```

4. Train model if `fitness_model.h5` is missing or you want to re-train:

```powershell
python .\model_training.py
```

5. Run the final Streamlit app:

```powershell
python -m streamlit run .\streamlit_fitness.py
```

6. Open the printed `http://localhost:8501` in your browser.

Detailed explanation of code structure
--------------------------------------
- `streamlit_fitness.py` is structured as:
  - Small helpers: `load_model`, `load_data`, `safe_fig`
  - Data & model loading (top-level) so the app can display warnings if resources are missing.
  - Sidebar section that constructs input widgets dynamically from the model's feature list (ensures ordering matches training).
  - Main layout: two columns, `left` for prediction metadata and `right` for all visualizations.
  - Each visualization call is wrapped in `safe_fig` so exceptions are displayed to the user instead of crashing the page.

Reproducibility
---------------
- The entire project is deterministic except for randomness in `data_creation.py`. If you need exact reproducibility, set a random seed in the data generation script.

Security & Data Privacy
-----------------------
- This is a synthetic dataset and contains no personal data.
- For real data, never commit raw data to a public repository; add `fitness_data.csv` to `.gitignore` and store datasets in secure storage.

Improvements we can consider
------------------------------
- Replace `pickle` with a more robust model serialization (joblib for scikit-learn, or ONNX for cross-framework portability).
- Add feature scaling / standardization in the preprocessing step and store a preprocessing pipeline so frontend inputs are scaled the same way the model expects.
- Replace median fill with a documented imputation strategy (or block predictions when inputs are missing).
- Add unit tests around data loading, model training, and prediction.
- Add CI that runs `streamlit` smoke tests, or add a minimal HTML export for static snapshot previews.
