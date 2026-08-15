# for data manipulation
import pandas as pd
import sklearn
# for creating a folder
import os
# for data preprocessing and pipeline creation
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
# for hugging face space authentication to upload files
from huggingface_hub import login, HfApi

# Define constants for the dataset and output paths
api = HfApi(token=os.getenv("SUPERKARTHF_TOKEN"))
DATASET_PATH = "hf://datasets/Money2277/SuperKart-Sales-Forecast-Predictor/SuperKart.csv"
df = pd.read_csv(DATASET_PATH)
print("Dataset loaded successfully.")

# ----------------------------
# Define the target variable
# ----------------------------
target = 'Product_Store_Sales_Total'

# ----------------------------
# List of numerical features
# ----------------------------
numeric_features = [
    'Product_Weight',          # Product weight
    'Product_Allocated_Area',  # Allocated Area ratio of each product in the store
    'Product_MRP',             # Maximum retail price of the each product
    'Store_Establishment_Year',# Year in which store was established
]

# ----------------------------
# List of categorical features
# ----------------------------
categorical_features = [
    'Product_Sugar_Content',       # sugar content of each product like low sugar, regular and no sugar
    'Product_Type',                # broad category for each product like meat, snack foods, etc..
    'Store_Size',                  # size of the store like large, medium, small
    'Store_Id',                  # size of the store like large, medium, small
    'Store_Location_City_Type',    # city type where store is located like  Tier 1, Tier 2 or Tier 3
    'Store_Type',                  # Store type like Departmental Store, Supermarket Type 1, Supermarket Type 2 and Food Mart
]


# ----------------------------
# Combine features to form X (feature matrix)
# ----------------------------
X = df[numeric_features + categorical_features]

# ----------------------------
# Define target vector y
# ----------------------------
y = df[target]

# ----------------------------
# Split dataset into training and test sets
# ----------------------------
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

Xtrain.to_csv("Xtrain.csv",index=False)
Xtest.to_csv("Xtest.csv",index=False)
ytrain.to_csv("ytrain.csv",index=False)
ytest.to_csv("ytest.csv",index=False)


files = ["Xtrain.csv","Xtest.csv","ytrain.csv","ytest.csv"]

for file_path in files:
    api.upload_file(
        path_or_fileobj=file_path,
        path_in_repo=file_path.split("/")[-1],  # just the filename
        repo_id="Money2277/SuperKart-Sales-Forecast-Predictor",
        repo_type="dataset",
    )
