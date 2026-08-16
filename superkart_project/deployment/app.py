import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download
import joblib

# Download and load the model
model_path = hf_hub_download(repo_id="Money2277/superkart-sales-forecast-model", filename="best_sales_prediction_model_v1.joblib")
model = joblib.load(model_path)

# Streamlit UI for Sales Prediction
st.title("Product Sales Prediction")

# # Batch Prediction
# st.subheader("Online Prediction")

# Input fields for product data
Product_Id = st.text_input("Type Product ID")
Product_Weight = st.number_input("Weight of the product)", min_value=1, max_value=100, value=22)
Product_Sugar_Content = st.selectbox("sugar content in the product)", ["Low Sugar", "Regular", "No Sugar"])
Product_Allocated_Area = st.number_input("Ratio of the allocated display area for the product to the total display area", min_value=0.001, max_value=1.0, value=0.07)
Product_Type = st.selectbox("Product Type", ["Fruits and Vegetables", "Snack Foods", "Frozen Foods", "Dairy", "Household",
                                             "Baking Goods", "Canned", "Health and Hygiene", "Meat", "Soft Drinks", "Breads",
                                             "Hard Drinks", "Starchy Foods", "Breakfast", "Seafood", "Others"])
Store_ID = st.selectbox("Store ID", ["OUT001", "OUT002", "OUT003", "OUT004"])
Product_MRP = st.number_input("Maximum retail price of the product", min_value=1.0, max_value=10000.0, value=200.0)
Store_Establishment_Year = st.number_input("Year in which the store was established", min_value=1950, max_value=2026, value=1997)
Store_Size = st.selectbox("Size of the store depending on square feet", ["High", "Medium", "Low"])
Store_Location_City_Type = st.selectbox("Type of city in which the store is located", ["Tier 1", "Tier 2", "Tier 3"])
Store_Type = st.selectbox("Store Type", ["Supermarket Type1", "Supermarket Type2", "Departmental Store", "Food Mart"])

product_data = pd.DataFrame([{
    'Product_Weight': Product_Weight,
    'Product_Sugar_Content': Product_Sugar_Content,
    'Product_Allocated_Area': Product_Allocated_Area,
    'Product_Type': Product_Type,
    'Product_MRP': Product_MRP,
    'Store_Id': Store_ID,
    'Store_Establishment_Year': Store_Establishment_Year,
    'Store_Size': Store_Size,
    'Store_Location_City_Type': Store_Location_City_Type,
    'Store_Type': Store_Type
}])

if st.button("Predict Sales"):
    prediction = model.predict(product_data)[0]
    st.subheader("Prediction Result:")
    st.success(f"The model predicts: **{prediction}**")

# if st.button("Predict", type='primary'):
#     response = requests.post("https://Money2277-RetailSalesPredictor.hf.space/v1/product", json=product_data)
#     if response.status_code == 200:
#         result = response.json()
#         sales_prediction = result["Predicted Sales"]  # Extract only the value
#         st.write(f"Based on the information provided, the product with ID {Product_Id} likely to have sales of {sales_prediction}.")
#     else:
#         st.error("Error in API request")

# # Batch Prediction
# st.subheader("Batch Prediction")

# file = st.file_uploader("Upload CSV file", type=["csv"])
# if file is not None:
#     if st.button("Predict for Batch", type='primary'):
#         response = requests.post("https://Money2277-RetailSalesPredictor.hf.space/v1/productbatch", files={"file": file})
#         if response.status_code == 200:
#             result = response.json()
#             st.header("Batch Prediction Results")
#             st.write(result)
#         else:
#             st.error("Error in API request")
