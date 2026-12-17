# House Price Prediction Using Machine Learning

## Project Overview
This project uses Supervised Machine Learning to predict house prices based on property characteristics.

The model is built using Python and Linear Regression.

## Machine Learning Type
- Learning Type: Supervised Learning
- Problem Type: Regression
- Algorithm: Linear Regression

## Features
The model uses five input features:
- Area (square feet)
- Number of bedrooms
- Number of bathrooms
- House age (years)
- Distance from city (km)

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Model Performance

| Metric | Result |
|---|---:|
| MAE | 4.3467 lakhs |
| MSE | 34.8284 |
| RMSE | 5.9016 lakhs |
| R² Score | 0.9566 |

## Project Structure
- `main.py` – Data analysis, model training and evaluation.
- `predict.py` – Predicts house prices using the saved model.
- `cleaned_houses.csv` – Cleaned dataset.
- `graphs/` – Data visualizations.
- `results/` – Model evaluation results.
- `model/` – Saved trained model.

## How to Run

1. Clone this repository.
2. Install the required libraries:
   `pip install pandas numpy matplotlib seaborn scikit-learn joblib`
3. Train the model:
   `python main.py`
4. Run the prediction application:
   `python predict.py`

## Author
Developed as a Machine Learning project using Python.