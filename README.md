# ChurnGuard: Telecom Customer Churn Prediction
Supervised binary classification on the IBM Telco Customer Churn sample dataset (7,043 rows).
Models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting.

    pip install -r requirements.txt
    python train.py          # clean, EDA, tune, evaluate, save
    streamlit run app.py

**Streamlit Community Cloud:** push this folder to GitHub, choose New app, set the main file to `app.py`, pick Python 3.12 and deploy.

Data source: github.com/IBM/telco-customer-churn-on-icp4d

**Notebook:** `ChurnGuard_Notebook.ipynb` has the same workflow with outputs (`pip install jupyter` to open it).
