CO2 Emissions Predictor - SDG 13: Climate Action
 Project Overview
This machine learning project addresses UN Sustainable Development Goal 13: Climate Action by predicting CO2 emissions based on socioeconomic and energy-related factors. The goal is to help policymakers and researchers understand the key drivers of carbon emissions and make data-driven decisions for climate mitigation.
 Problem Statement
Climate change is one of the most pressing challenges of our time. Understanding what drives CO2 emissions at the country level is crucial for:

Developing effective climate policies
Identifying high-impact intervention areas
Tracking progress toward emission reduction targets
Allocating resources for climate action

 Solution
A supervised machine learning model that predicts per capita CO2 emissions using:

GDP per capita
Population size
Energy consumption patterns
Renewable energy adoption
Urbanization rates


 Features

✅ Data Preprocessing: Handles missing values, scales features, and prepares data for modeling
✅ Multiple ML Models: Compares Linear Regression and Random Forest algorithms
✅ Comprehensive Visualizations: Correlation heatmaps, feature relationships, and model performance charts
✅ Feature Importance Analysis: Identifies which factors most influence CO2 emissions
✅ Model Persistence: Saves trained models for future predictions
✅ Ethical Considerations: Addresses bias and fairness in climate predictions
Technologies Used

Python 3.8+
Pandas - Data manipulation and analysis
NumPy - Numerical computing
Scikit-learn - Machine learning algorithms
Matplotlib & Seaborn - Data visualization
📊 Dataset
Source from https://www.kaggle.com/datasets/ulrikthygepedersen/co2-emissions-by-country/data
Features Used:

GDP per capita ($)
Population (millions)
Energy use per capita
Renewable energy percentage (%)
Urban population percentage (%)

Target Variable: CO2 emissions (tons per capita)
 Installation & Setup
Prerequisites
bashpython --version  # Ensure Python 3.8 or higher
Step 1: Clone the Repository
bashgit clone https://github.com/yourusername/co2-emissions-predictor.git
cd co2-emissions-predictor
Step 2: Install Dependencies
bashpip install pandas numpy matplotlib seaborn scikit-learn jupyter
Or use the requirements file:
bashpip install -r requirements.txt
Step 3: Download the Dataset

Visit Kaggle CO2 Emissions Dataset
Download the CSV file
Place it in the project root directory
Update the filename in the script (line 45)

Step 4: Run the Project
bashpython co2_emissions_predictor.py
