import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "cleaned_houses.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "graphs")


def generate_graphs():
    df = pd.read_csv(DATA_PATH)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Histogram of house prices
    plt.figure(figsize=(8, 5))
    plt.hist(df["Price_lakhs"], bins=10, edgecolor="black")
    plt.title("Distribution of House Prices")
    plt.xlabel("Price in Lakhs")
    plt.ylabel("Number of Houses")
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "house_price_histogram.png"),
        bbox_inches="tight",
    )
    plt.close()

    # 2. Scatter plot: Area vs Price
    plt.figure(figsize=(8, 5))
    plt.scatter(df["Area_sqft"], df["Price_lakhs"])
    plt.title("House Area vs House Price")
    plt.xlabel("Area in Square Feet")
    plt.ylabel("Price in Lakhs")
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "area_vs_price.png"),
        bbox_inches="tight",
    )
    plt.close()

    # 3. Correlation heatmap
    numeric_df = df.select_dtypes(include="number")
    plt.figure(figsize=(9, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "correlation_heatmap.png"),
        bbox_inches="tight",
    )
    plt.close()

    print(f"\nAll graphs saved successfully inside {OUTPUT_DIR}")


if __name__ == "__main__":
    generate_graphs()
