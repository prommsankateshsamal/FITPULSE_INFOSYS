import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="Fitness Data Visualizations", layout="wide")

st.title("Fitness Dataset Visualizations")

csv_path = 'fitness_data.csv'
df = pd.read_csv(csv_path)

# Normalize fit_status for display
if df['fit_status'].dtype != object:
    df['fit_status'] = df['fit_status'].map({1: 'Fit', 0: 'Not Fit'})
else:
    df['fit_status'] = df['fit_status'].astype(str).str.strip().str.title()

st.sidebar.header("Controls")
show_count = st.sidebar.checkbox("Show Fit / Not Fit count", value=True)
show_bmi = st.sidebar.checkbox("Show BMI distribution", value=True)
bmi_bins = st.sidebar.slider("BMI bins", 5, 50, 20)
show_box = st.sidebar.checkbox("Show Sleep Hours boxplot", value=True)
show_scatter = st.sidebar.checkbox("Show Steps vs Workout scatter", value=True)
show_heat = st.sidebar.checkbox("Show Correlation heatmap", value=True)

st.markdown("---")

if show_count:
    st.subheader("Count of Fit vs Not Fit")
    fig = px.histogram(df, x='fit_status', color='fit_status', text_auto=True)
    st.plotly_chart(fig, use_container_width=True)

if show_bmi:
    st.subheader("BMI Distribution")
    col1, col2 = st.columns([2,1])
    with col1:
        fig2 = px.histogram(df, x='bmi', nbins=bmi_bins, title='BMI Distribution')
        st.plotly_chart(fig2, use_container_width=True)
    with col2:
        st.write("Summary statistics")
        st.write(df['bmi'].describe())

if show_box:
    st.subheader("Sleep Hours by Fitness Status")
    fig3 = px.box(df, x='fit_status', y='sleep_hours', color='fit_status', points='all')
    st.plotly_chart(fig3, use_container_width=True)

if show_scatter:
    st.subheader("Workout Minutes vs Steps Per Day")
    fig4 = px.scatter(df, x='steps_per_day', y='workout_minutes', color='fit_status',
                      labels={'steps_per_day':'Steps per Day','workout_minutes':'Workout Minutes'},
                      title='Workout Minutes vs Steps Per Day')
    st.plotly_chart(fig4, use_container_width=True)

if show_heat:
    st.subheader("Correlation Heatmap")
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    corr_matrix = numeric_df.corr().round(2)
    # use plotly annotated heatmap
    z = corr_matrix.values
    x = list(corr_matrix.columns)
    y = list(corr_matrix.index)
    fig5 = ff.create_annotated_heatmap(z, x=x, y=y, colorscale='RdBu', showscale=True, zmin=-1, zmax=1)
    fig5.update_layout(title='Correlation Heatmap of Fitness Dataset', height=600)
    st.plotly_chart(fig5, use_container_width=True)

st.markdown("---")
st.write("Data preview")
st.dataframe(df.head(100))
