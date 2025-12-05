import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import pickle

st.set_page_config(page_title="Fitness Predictor & Visuals", layout="wide")

st.title("Fitness Predictor and Visualizations")

model_file = 'fitness_model.h5'
csv_path = 'fitness_data.csv'

try:
    with open(model_file, 'rb') as f:
        model_data = pickle.load(f)
    model = model_data['model']
    feature_cols = model_data['features']
except Exception as e:
    model = None
    feature_cols = None
    st.error(f"Could not load model '{model_file}': {e}")

df = pd.read_csv(csv_path)

# Ensure numeric columns are numeric (robust to any string formatting)
num_cols = ['heart_rate', 'weight', 'bmi', 'steps_per_day', 'sleep_hours', 'calories_consumed', 'water_intake_liters', 'workout_minutes']
for c in num_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

# normalize fit_status display
if 'fit_status' in df.columns:
    # convert numeric labels to string labels and normalize any text variants
    df['fit_status'] = df['fit_status'].astype(str).str.strip()
    df['fit_status'] = df['fit_status'].replace({'1': 'Fit', '0': 'Not Fit', 'fit': 'Fit', 'not fit': 'Not Fit', 'not_fit': 'Not Fit', 'notfit': 'Not Fit'})
    df['fit_status'] = df['fit_status'].str.title()
    # ensure categorical ordering
    df['fit_status'] = pd.Categorical(df['fit_status'], categories=['Fit', 'Not Fit'])

# show quick counts to help debug missing-data plotting issues
if 'fit_status' in df.columns:
    try:
        st.write('Fit status counts:', df['fit_status'].value_counts(dropna=False))
    except Exception:
        pass

# Fill or drop NaNs for plotting where appropriate
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# Helper to safely create and display a plotly figure
def safe_plot(fig_builder, description):
    try:
        fig = fig_builder()
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Could not render {description}: {e}")
        # fallback: show a small dataframe snippet to help debugging
        st.write(df[num_cols].describe())
st.sidebar.header("Prediction Inputs")
st.sidebar.write("Enter feature values then click Predict")

# determine reasonable defaults and ranges from data
def col_stats(col):
    return float(df[col].min()), float(df[col].max()), float(df[col].median())

inputs = {}
if feature_cols is None:
    st.sidebar.warning("Model not loaded — prediction disabled")
else:
    for feat in feature_cols:
        lo, hi, med = col_stats(feat)
        # choose slider step depending on data type
        if df[feat].dtype == 'int64' or df[feat].dtype == 'int32':
            val = st.sidebar.slider(feat, int(lo), int(hi), int(med))
        else:
            step = round((hi - lo) / 100, 3) if hi != lo else 0.1
            val = st.sidebar.number_input(feat, value=float(med), format="%f")
        inputs[feat] = val

predict_btn = st.sidebar.button("Predict")

col_left, col_right = st.columns([1, 2])

with col_left:
    st.header("Prediction")
    if predict_btn and model is not None:
        row = [inputs[c] for c in feature_cols]
        user_df = pd.DataFrame([row], columns=feature_cols)
        try:
            pred = model.predict(user_df)[0]
            status = 'Fit' if pred == 1 else 'Not Fit'
            st.metric("Predicted Status", status)
        except Exception as e:
            st.error(f"Prediction failed: {e}")

    else:
        st.info("Enter values in the sidebar and click Predict.")

    st.markdown("---")
    st.write("Model file:", model_file)
    st.write("Features used:")
    st.write(feature_cols)

with col_right:
    st.header("Plots")

    def build_count():
        return px.histogram(df, x='fit_status', color=df['fit_status'].astype(str), title='Count of Fit vs Not Fit', text_auto=True)
    safe_plot(build_count, 'Fit count plot')

    def build_bmi():
        fig = px.histogram(df, x='bmi', nbins=20, title='BMI Distribution')
        fig.update_layout(height=400)
        return fig
    safe_plot(build_bmi, 'BMI distribution')

    def build_sleep_box():
        return px.box(df, x='fit_status', y='sleep_hours', color=df['fit_status'].astype(str), title='Sleep Hours by Fitness Status')
    safe_plot(build_sleep_box, 'Sleep hours boxplot')

    def build_steps_workout():
        fig = px.scatter(df, x='steps_per_day', y='workout_minutes', color=df['fit_status'].astype(str),
                         title='Workout Minutes vs Steps Per Day', hover_data=num_cols)
        fig.update_layout(height=450)
        return fig
    safe_plot(build_steps_workout, 'Workout vs Steps scatter')

    # Correlation heatmap (use px.imshow for better compatibility with Streamlit)
    numeric_df = df[num_cols]
    corr_matrix = numeric_df.corr().round(2)
    def build_corr():
        fig = px.imshow(corr_matrix.values, x=corr_matrix.columns, y=corr_matrix.index,
                        color_continuous_scale='RdBu', zmin=-1, zmax=1, text_auto=True)
        fig.update_layout(title='Correlation Heatmap', height=600)
        return fig
    safe_plot(build_corr, 'Correlation heatmap')

    # Additional visualizations
    st.subheader("Additional Visualizations")
    a1, a2 = st.columns(2)
    with a1:
        def build_hr_violin():
            return px.violin(df, y='heart_rate', color=df['fit_status'].astype(str), box=True, points='all', title='Heart Rate Distribution')
        safe_plot(build_hr_violin, 'Heart rate violin')

        def build_steps_hist():
            return px.histogram(df, x='steps_per_day', nbins=25, title='Steps Per Day Distribution')
        safe_plot(build_steps_hist, 'Steps per day histogram')

    with a2:
        def build_weight_bmi():
            try:
                return px.scatter(df, x='weight', y='bmi', color=df['fit_status'].astype(str), title='Weight vs BMI', trendline='ols')
            except Exception:
                return px.scatter(df, x='weight', y='bmi', color=df['fit_status'].astype(str), title='Weight vs BMI')
        safe_plot(build_weight_bmi, 'Weight vs BMI scatter')

        def build_cal_vs_workout():
            try:
                return px.density_heatmap(df, x='workout_minutes', y='calories_consumed', nbinsx=30, nbinsy=30,
                                          title='Calories vs Workout Minutes (density)')
            except Exception:
                return px.scatter(df, x='workout_minutes', y='calories_consumed', color=df['fit_status'].astype(str), title='Calories vs Workout Minutes')
        safe_plot(build_cal_vs_workout, 'Calories vs Workout visualization')

    # Water intake distribution (box + histogram)
    st.write("Water Intake (liters) Distribution")
    wcol1, wcol2 = st.columns(2)
    with wcol1:
        def build_water_hist():
            return px.histogram(df, x='water_intake_liters', nbins=20, title='Water Intake Histogram')
        safe_plot(build_water_hist, 'Water intake histogram')
    with wcol2:
        def build_water_box():
            return px.box(df, y='water_intake_liters', title='Water Intake (box)')
        safe_plot(build_water_box, 'Water intake box')

st.markdown("---")
st.subheader("Data preview")
st.dataframe(df.head(200))
