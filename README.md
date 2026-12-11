
# 🚗 Ford Car Price Prediction System

An end-to-end Machine Learning project that predicts the estimated selling price of Ford cars using **Linear Regression**. The project uses Scikit-learn Pipelines and ColumnTransformer for automated preprocessing and Streamlit for interactive deployment.

## 📌 Project Overview

The objective of this project is to develop a regression model that estimates Ford car prices based on various vehicle specifications, including model, age, mileage, transmission, fuel type, tax, MPG and engine size.

## 🎯 Objectives

- Perform Exploratory Data Analysis (EDA).
- Clean and preprocess the dataset.
- Perform feature engineering.
- Handle numerical outliers using the IQR method.
- Encode categorical variables using One-Hot Encoding.
- Standardize numerical features.
- Build a complete preprocessing and modelling pipeline.
- Train and evaluate a Linear Regression model.
- Deploy the trained model using Streamlit.

## 📊 Dataset Features

| Feature      | Description                                |
| ------------ | ------------------------------------------ |
| model        | Ford car model                             |
| year         | Manufacturing year (converted into carAge) |
| price        | Target variable                            |
| transmission | Transmission type                          |
| mileage      | Distance travelled                         |
| fuelType     | Fuel type                                  |
| tax          | Vehicle tax                                |
| mpg          | Miles per gallon                           |
| engineSize   | Engine capacity                            |

## ⚙️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## 🔄 Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis
4. Feature Engineering (Car Age)
5. Train-Test Split (80:20)
6. Outlier Handling using IQR
7. Missing Value Imputation
8. Categorical Encoding using One-Hot Encoding
9. Feature Scaling using StandardScaler
10. ColumnTransformer and Pipeline
11. Linear Regression Model Training
12. Model Evaluation
13. Model Serialization using Joblib
14. Streamlit Deployment

## 🧠 Model Architecture

The project uses Scikit-learn's Pipeline and ColumnTransformer to automate preprocessing and model training.

**Numerical Pipeline:**

- SimpleImputer (Median)
- IQR-based Outlier Capping
- StandardScaler

**Categorical Pipeline:**

- SimpleImputer (Most Frequent)
- OneHotEncoder

**Regression Algorithm:**

- Linear Regression

## 📈 Model Performance

The model was evaluated using an 80:20 train-test split.

| Evaluation Metric |     Result |
| ----------------- | ---------: |
| MAE               |    1329.31 |
| MSE               | 3123281.00 |
| RMSE              |    1767.28 |
| R² Score         |     0.8641 |
| R² Score (%)     |     86.41% |

**Interpretation:** The model explains approximately 86.41% of the variation in car prices on the test dataset.

*Note: MAE and RMSE are expressed in the target price currency.*

## 🖥️ Application Features

- Interactive Streamlit interface.
- Input vehicle specifications.
- Predict estimated Ford car prices.
- Automated preprocessing through the saved ML pipeline.
- Real-time prediction display.

## 📂 Project Structure

```text
Ford-Car-Price-Prediction/
│
├── app.py
├── ford_car_price_model.pkl
├── requirements.txt
├── README.md
│
└── notebooks/
    └── model_development.ipynb
```

## 🚀 Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/your-username/Ford-Car-Price-Prediction.git
```

**2. Navigate to the project directory**

```bash
cd Ford-Car-Price-Prediction
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the environment (Windows)**

```bash
venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the Streamlit application**

```bash
streamlit run app.py
```

## 💾 Model Saving

The complete trained preprocessing and regression pipeline is saved using Joblib.

```python
import joblib

joblib.dump(lr_pipeline, 'ford_car_price_model.pkl')
```

Load the trained pipeline:

```python
model = joblib.load('ford_car_price_model.pkl')
```

## 🔮 Future Improvements

- Experiment with additional regression algorithms.
- Perform cross-validation.
- Apply hyperparameter tuning.
- Improve feature selection.
- Analyze feature coefficients and residuals.
- Deploy the application on Streamlit Community Cloud.

## 👨‍💻 Author

**Sohom Roy**

- GitHub: [Sohom-Roy](https://github.com/Sohom-Roy)
- LinkedIn: [Sohom Roy](https://www.linkedin.com/in/sohom-roy-009588314/)

---

⭐ If you find this project useful, consider giving the repository a star!

**Built with Python and Machine Learning.**
