 Linear-regression-analysis:
Dive into the world of linear regression with this engaging repository! Explore simple and multiple linear regression using Python libraries like scikit-learn and pandas. Learn data preprocessing, model training, and evaluation metrics, all while visualizing results.                                                                                                                                          => Linear Regression Analysis Code:                                                                                      
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, 
                             mean_squared_error, 
                             r2_score,
                             explained_variance_score)
from sklearn.preprocessing import StandardScaler

# Set random seed for reproducibility
np.random.seed(42)

# Generate synthetic dataset
num_samples = 500
X1 = np.linspace(0, 10, num_samples) + np.random.normal(0, 0.5, num_samples)
X2 = np.sin(X1) * 5 + np.random.normal(0, 1, num_samples)
noise = np.random.normal(0, 2, num_samples)
y = 3 * X1 + 2 * X2 + 5 + noise

# Create DataFrame
data = pd.DataFrame({
    'Feature1': X1,
    'Feature2': X2,
    'Target': y
})

# Split into features and target
X = data[['Feature1', 'Feature2']]
y = data['Target']

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Initialize and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# Calculate metrics
metrics = {
    'Train': {
        'MAE': mean_absolute_error(y_train, train_pred),
        'MSE': mean_squared_error(y_train, train_pred),
        'RMSE': np.sqrt(mean_squared_error(y_train, train_pred)),
        'R²': r2_score(y_train, train_pred),
        'Explained Variance': explained_variance_score(y_train, train_pred)
    },
    'Test': {
        'MAE': mean_absolute_error(y_test, test_pred),
        'MSE': mean_squared_error(y_test, test_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, test_pred)),
        'R²': r2_score(y_test, test_pred),
        'Explained Variance': explained_variance_score(y_test, test_pred)
    }
}

# Display metrics
metrics_df = pd.DataFrame(metrics)
print(metrics_df)

# Plot actual vs predicted values
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.scatterplot(x=y_train, y=train_pred)
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'k--')
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Training Set: Actual vs Predicted')

plt.subplot(1, 2, 2)
sns.scatterplot(x=y_test, y=test_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--')
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Test Set: Actual vs Predicted')
plt.tight_layout()
plt.show()

# Residual plot
residuals = y_test - test_pred
plt.figure(figsize=(8, 5))
sns.scatterplot(x=test_pred, y=residuals)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.show()

# Model coefficients
print("Coefficients:")
coefficients = pd.DataFrame({
    'Feature': ['Intercept'] + list(X.columns),
    'Coefficient': [model.intercept_] + list(model.coef_)
})
print(coefficients)

# Model equation
equation = f"y = {model.intercept_:.2f}"
for i, coef in enumerate(model.coef_):
    equation += f" + {coef:.2f}*{X.columns[i]}"
print("Model Equation:", equation)
    
 => Simple Linear Regression Dataset: Study Hours vs Test Scores    
             This dataset contains two features (independent variables) and one target variable (dependent variable). The dataset is easy to understand and can be used for both simple and multiple linear regression tasks. 

 => Feature1,Feature2,Target
1,2,5
2,3,7
3,5,10
4,4,12
5,6,15
6,7,18
7,8,20
8,9,23
9,10,25
10,11,28

 => Description of the Dataset:

Feature1: This could represent a numerical variable, such as hours studied.
Feature2: This could represent another numerical variable, such as hours of tutoring received.
Target: This is the dependent variable, which could represent the score achieved on a test.

 => How to Use the Dataset:

Load the Dataset: You can load this CSV file into a pandas DataFrame for analysis.
Visualize the Data: Create scatter plots to visualize the relationship between the features and the target.
Train a Linear Regression Model: Use the features to predict the target variable.
Evaluate the Model: Assess the model's performance using metrics like MAE, MSE, and R².
        This dataset is straightforward and provides a clear example for anyone looking to understand linear regression concepts.

  => How to Perform Linear Regression Analysis: A Simple Guide

1. Download the Dataset : Save the provided CSV file (`linear_regression_data.csv`) to your computer.

2. Set Up Your Environment : Ensure you have Python installed along with necessary libraries like pandas, scikit-learn, and matplotlib.

3. Load the Dataset : Open a Python script or Jupyter Notebook and load the dataset using pandas to read the CSV file.

4. Explore the Data : Check the first few rows of the dataset to understand its structure and the values it contains.

5. Visualize the Data : Create scatter plots to visualize the relationship between the features (study hours and tutoring hours) and the target variable (test scores).

6. Prepare the Data : Separate the dataset into features (independent variables) and the target (dependent variable).

7. Split the Data : Divide the data into training and testing sets to evaluate the model's performance on unseen data.

8. Train the Model : Use a linear regression model to fit the training data, allowing the model to learn the relationship between the features and the target.

9. Make Predictions : Use the trained model to predict the target values for the testing set.

10. Evaluate the Model : Assess the model's performance using metrics such as Mean Squared Error (MSE) and R² score to understand how well it predicts the target variable.

11. Visualize Predictions : Plot the actual vs. predicted values to visually assess the model's accuracy.

By following these steps, you can successfully perform linear regression analysis and gain insights into the relationships between variables.
