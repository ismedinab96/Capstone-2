# Life Expectancy Prediction – End-to-End Machine Learning Capstone

This repository contains a complete **end-to-end Machine Learning capstone project** focused on predicting **Life Expectancy (in years)** using socioeconomic, health, and demographic indicators. The project is designed to reflect real-world Machine Learning and MLOps practices, covering the full lifecycle from data acquisition and exploration to model deployment using Docker and Kubernetes.

The main objective of this project is to demonstrate the ability to:
- Work with real-world, noisy datasets
- Perform Exploratory Data Analysis (EDA)
- Apply Supervised Learning and Deep Learning techniques
- Build reproducible preprocessing pipelines
- Serve trained models through a REST API
- Containerize and deploy models in a scalable environment

---

## Dataset Description and Acquisition

The dataset used in this project is provided by the **World Health Organization (WHO)** and is publicly available on Kaggle:

https://www.kaggle.com/datasets/kumarajarshi/life-expectancy-who

The dataset contains approximately **2,900 observations**, each representing a country–year pair between **2000 and 2015**. It includes a mixture of numerical and categorical variables related to public health, economic development, and social conditions.

The **target variable** is:
- `Life expectancy`: a continuous numerical variable measured in years, making this a **regression problem**.

The **input features** include:
- Health-related indicators such as BMI, alcohol consumption, HIV/AIDS prevalence, immunization coverage, and health expenditure.
- Mortality-related indicators such as infant deaths and adult mortality rates.
- Economic indicators such as GDP and income composition of resources.
- Social indicators such as schooling.
- Categorical features such as `Country` and `Status` (Developed / Developing).

This dataset is particularly suitable for a capstone project because it reflects realistic data challenges: missing values, heterogeneous feature types, multicollinearity, and the need for careful preprocessing.

For best practices, the dataset is **not committed to the repository**. Instead, it is downloaded locally using the Kaggle API.

To download the dataset:
1. Create a Kaggle account.
2. Go to **Account → API → Create New API Token**.
3. Download the file `kaggle.json`.
4. Place it in:
   - Windows: `C:\Users\<YOUR_USER>\.kaggle\kaggle.json`
   - Linux/macOS: `~/.kaggle/kaggle.json`
5. Install the Kaggle API:
   ```bash
   pip install kaggle

## Project Structure

The repository is organized to clearly separate data handling, experimentation, model training, and deployment components. This structure follows common industry practices for Machine Learning and MLOps projects.


├─ data/
│ ├─ download_from_kaggle.py
│ └─ Life Expectancy Data.csv
├─ notebooks/
│ └─ 01_capstone_life_expectancy.ipynb
├─ models/
│ ├─ sklearn_pipeline.joblib
│ ├─ dl_model.keras
│ ├─ dl_scaler.joblib
│ └─ dl_columns.json
├─ src/
│ ├─ train.py
│ └─ infer.py
├─ k8s/
│ ├─ deployment.yaml
│ └─ service.yaml
├─ app.py
├─ requirements.txt
├─ Dockerfile
└─ README.md


The `data/` directory contains the Kaggle download script and the dataset generated locally.  
The `notebooks/` directory contains the Jupyter notebook used for EDA, experimentation, and model development.  
The `models/` directory stores trained model artifacts generated during training.  
The `src/` directory contains standalone training and inference scripts.  
The `k8s/` directory includes Kubernetes manifests for deployment.  
The root directory contains the Flask API, Docker configuration, and project documentation.

---

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed in the notebook `notebooks/01_capstone_life_expectancy.ipynb`. The EDA process begins by inspecting the dataset structure, feature types, and summary statistics to gain an overall understanding of the data.

Missing values are analyzed across all features, revealing that several health and economic indicators contain incomplete information. This motivates the use of robust imputation strategies in later preprocessing steps.

The distribution of the target variable (`Life expectancy`) is explored to confirm that it is continuous and suitable for regression. Correlation analysis among numerical features highlights strong relationships between life expectancy and variables such as schooling, income composition of resources, adult mortality, and HIV/AIDS prevalence. These insights guide feature preprocessing and model selection decisions.

---

## Supervised Learning Approach

The problem is formulated as a **regression task**, where the objective is to predict life expectancy in years.

Preprocessing is implemented using **scikit-learn Pipelines** combined with a `ColumnTransformer`. This approach guarantees that the same preprocessing logic is applied consistently during both training and inference.

Numerical features are processed using median imputation followed by standard scaling. Categorical features are processed using mode imputation followed by one-hot encoding.

Several supervised learning models are trained and evaluated:
- Linear Regression (baseline model)
- Random Forest Regressor
- Gradient Boosting Regressor

Model performance is evaluated using standard regression metrics:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

The best-performing model, based on RMSE, is automatically selected and saved as a complete preprocessing-and-model pipeline in:


---

## Deep Learning Model

In addition to classical supervised learning models, a **Deep Learning regression model** is trained using TensorFlow and Keras.

The deep learning model is a Multi-Layer Perceptron (MLP) with multiple fully connected layers and dropout regularization to reduce overfitting. The architecture progressively reduces dimensionality and outputs a single value corresponding to the predicted life expectancy.

For the deep learning workflow, preprocessing is handled explicitly:
- Missing values are imputed
- Categorical features are one-hot encoded
- Numerical features are standardized

To ensure consistent inference, the following artifacts are saved:
- The trained neural network model
- The fitted scaler
- The list of one-hot encoded feature columns

These artifacts are stored in the `models/` directory and used during API inference.

---

## Model Training

Models can be trained using either the Jupyter notebook or a standalone training script.

To train using the script-based approach:

```bash
python src/train.py --data "data/Life Expectancy Data.csv" --target "Life expectancy" --out models

## Flask REST API

A Flask-based REST API is implemented to serve the trained Machine Learning and Deep Learning models. The API is designed to be lightweight, production-oriented, and easy to integrate with external systems.

The API loads all trained artifacts at startup to avoid repeated disk access during inference. It supports two different model backends: a scikit-learn pipeline and a deep learning model built with TensorFlow/Keras.

To run the API locally:

```bash
python app.py
The service will start on:
http://localhost:5000

Health endpoint

The health check endpoint is used to verify that the service is running correctly and is also consumed by Docker and Kubernetes probes.
GET /health

Example

curl http://localhost:5000/health


Deployment Summary

By combining Flask for model serving, Docker for containerization, and Kubernetes for orchestration, this project demonstrates how a Machine Learning model can be moved from experimentation to a scalable production environment. The same trained models used during development are reused without modification, ensuring reproducibility and reliability across environments.