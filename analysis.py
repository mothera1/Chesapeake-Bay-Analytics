import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

df = pd.read_csv("Pax_Reg.csv")

nitrogen = df[df["Parameter"] == "TDN"]
chlorophyll = df[df["Parameter"] == "CHLA"]

merge_cols = ["Station", "SampleDate", "Depth"]
merged = pd.merge(
    nitrogen[merge_cols + ["MeasureValue"]].rename(columns={"MeasureValue": "Nitrogen"}),
    chlorophyll[merge_cols + ["MeasureValue"]].rename(columns={"MeasureValue": "Chlorophyll"}),
    on=merge_cols,
    how="inner"
).dropna()
"""
cutoff = merged["Chlorophyll"].quantile(0.99)
merged = merged[merged["Chlorophyll"] < cutoff]
"""

X = merged[["Nitrogen"]].values
y = merged["Chlorophyll"].values

model = LinearRegression()
model.fit(X, y)

plt.scatter(X, y, color="blue", alpha=0.5, label="Data")
plt.plot(X, model.predict(X), color="red", label="Regression line")
plt.xlabel("Dissolved Nitrogen (TDN)")
plt.ylabel("Chlorophyll (CHLA)")
plt.title("Chlorophyll vs Dissolved Nitrogen")
plt.legend()
plt.show()
