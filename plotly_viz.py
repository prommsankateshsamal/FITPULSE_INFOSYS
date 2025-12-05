import pandas as pd
import plotly.express as px 
import plotly.figure_factory as ff
import matplotlib.pyplot as plt

csv_path = 'fitness_data.csv'
df = pd.read_csv(csv_path)


if df['fit_status'].dtype != object:
    df['fit_status'] = df['fit_status'].map({1: 'Fit', 0: 'Not Fit'})

print("Dataset Loaded. Creating Plotly Visualizations...")

'''
plt.figure(figsize=(10,6))
plt.hist(df['bmi'], bins=20, color='skyblue', edgecolor='black')
plt.title("Body mass index")
plt.xlabel("BMI")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()
'''
import plotly.express as px

fig = px.scatter(
    df,
    x="steps_per_day",
    y="heart_rate",
    color="fit_status",           # Automatically colors fit vs non-fit
    title="Heart Rate vs Steps per Day",
    labels={
        "steps_per_day": "Steps per Day",
        "heart_rate": "Heart Rate (bpm)",
        "fit_status": "Fitness Status"
    }
)

fig.update_traces(marker=dict(size=10))  # point size
fig.show()

