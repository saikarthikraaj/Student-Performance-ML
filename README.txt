STUDENT PERFORMANCE ML - WEB APP
=====================================

PROJECT STRUCTURE:
   ML_PROJECT_8/
   ├── webapp/
   │   └── app.py          <- Streamlit web app
   ├── student_data/
   │   └── student-mat.csv <- Dataset
   ├── models/             <- Saved ML models
   ├── Student_Performance_ML.ipynb <- Jupyter notebook
   └── README.txt          <- This file

HOW TO RUN THE WEB APP:
   1. Install Streamlit:  pip install streamlit
   2. Open Anaconda Prompt
   3. Navigate: cd ML_PROJECT_8/webapp
   4. Run: streamlit run app.py
   5. Open browser: http://localhost:8501

APP FEATURES:
   - Home: Project overview with all 7 algorithms
   - Predict Student: Interactive sliders to predict performance
   - Model Results: Compare all 7 algorithms with charts
   - Dataset Explorer: View raw data and visualizations

ALGORITHMS USED:
   1. Linear Regression (Marks Prediction)
   2. Logistic Regression (Pass/Fail - 93.7%)
   3. KNN (Similar Students)
   4. Decision Tree (Explain Factors)
   5. Random Forest (At-Risk - 91.1%)
   6. K-Means (Student Clustering)
   7. PCA (Feature Reduction 32->12)
