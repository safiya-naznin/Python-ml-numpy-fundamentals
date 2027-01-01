# Python-ml-numpy-fundamentals
## W1D2: Pandas for Data Manipulation
Added W1d2_pandas.py with filter, groupby, merge, pivot_table, and CSV/Parquet export.
## W1D3: Data Loading, Cleaning, and Inspection
Added `data loading day3w1.py` for loading datasets, inspecting structure/missing values, and cleaning data.
## W1D4: Exploratory Data Analysis
Added `...4.py` for exploring data distributions, summary statistics, correlations, and patterns.
## W1D5: Data Visualization
Added `w1d5_visualization.py` for creating charts, plotting distributions, and visualizing trends and relationships.
## W1D5: Data Visualisation — Matplotlib & Seaborn
Added EDA visualisation script covering feature distributions, correlation heatmaps, and trends using NumPy, Pandas, Scikit-Learn, Matplotlib, and Seaborn.## W1D5: Data Visualisation — Matplotlib & Seaborn
## W2D1: Feature Engineering & Encoding
Added `w2d1_feature_engineering.py` for transforming categorical and numerical data into ML-ready inputs using Scikit-Learn (`LabelEncoder`, `OrdinalEncoder`, `OneHotEncoder`), feature scaling (`StandardScaler`, `MinMaxScaler`, `RobustScaler`), distribution plots, and top-5 feature selection with `SelectKBest`.
## W2D2: Feature Scaling & Selection
Added `w2d2_feature_scaling_selection.py` for applying feature scaling techniques (`StandardScaler`, `MinMaxScaler`, `RobustScaler`) and selecting the most informative features using methods such as `SelectKBest` to improve model performance.
## W3D2: Logistic Regression & Classification
Added the `W3D2` script for logistic regression and classification tasks using the approved AI/ML stack (`NumPy`, `Pandas`, and `Scikit-Learn`) to explore the sigmoid function, decision boundaries, and multi-class classification.
## W2D3: Handling Imbalanced Data — SMOTE
Added `w2d3_imbalanced_data_smote.py` for identifying class imbalance in target variables and balancing training datasets using Synthetic Minority Over-sampling Technique (SMOTE) to prevent biased model predictions.

## W2D4: Train/Test Split & Cross-Validation
Added `w2d4_train_test_cv.py` for splitting datasets into training and testing sets (`train_test_split` with stratification) and evaluating model stability using k-fold cross-validation (`cross_val_score`).

## W2D5: Week 2 Project: End-to-End Preprocessing Pipeline
Added `w2d5_preprocessing_pipeline.py` for building a complete scikit-learn `Pipeline` with `ColumnTransformer` (imputation, scaling, and one-hot encoding), handling messy numeric/categorical inputs, generating Matplotlib EDA plots, and saving the fitted pipeline/model with `joblib`.
## W3D1: Linear Regression — Scikit-Learn
Added `W3D1` linear regression script and diagnostic plot (`linear_regression_diagnostics.png`) for training a `LinearRegression` model on the California Housing dataset, printing feature coefficients, evaluating MSE, RMSE, MAE, and R², plotting predicted vs. actual values and residuals, and comparing `LinearRegression`, `Ridge`, and `Lasso` inside `StandardScaler` pipelines.
## W3D3: Decision Trees & Random Forests
Added `w3d3_decision_trees_random_forests.py` (and Colab notebook `w3d3.ipynb`) for training and tuning `DecisionTreeClassifier` (Gini and entropy/information gain, cost-complexity pruning, depth vs. overfitting analysis, and `plot_tree`/`export_text` visualizations) and `RandomForestClassifier` (cross-validation, feature importances, confusion matrix, and classification report).
## W3D4: SVM & KNN — When to Use What
Added `w3d4_svm_knn.py` comparing `SVC` and `KNeighborsClassifier` inside `StandardScaler` pipelines with `GridSearchCV` hyperparameter tuning, train/predict timing, accuracy metrics, and unit tests on Iris and Breast Cancer datasets.
## W3D5: Hyperparameter Tuning — GridSearchCV & RandomSearchCV
Added `w3d5_hyperparameter_tuning.py` comparing `SVC` and `KNeighborsClassifier` inside `StandardScaler` pipelines using `GridSearchCV` and `RandomizedSearchCV`, logging fit/predict timing, macro-F1, confusion matrices, classification reports, and unit tests on Iris and Breast Cancer datasets.
## W4D1: Model Evaluation Metrics — Precision, Recall & AUC
Added `model_evaluation.py` for training a `LogisticRegression` model inside a `StandardScaler` pipeline on the Breast Cancer dataset, evaluating accuracy, precision, recall, F1-score and ROC-AUC, with stratified train/test split, `StratifiedKFold` cross-validation, confusion matrix, classification report, ROC curve (`roc_curve.png`), learning curve (`learning_curve.png`) for overfitting vs underfitting analysis, and a deep `DecisionTreeClassifier` overfitting comparison.
## W4D2: Bias-Variance Tradeoff & Regularisation — Ridge, Lasso & ElasticNet
Added `w4d2_bias_variance_regularisation.py` for studying underfitting vs overfitting using `PolynomialFeatures` (degree 1, 2, 3) on the Diabetes dataset, comparing `LinearRegression`, `Ridge` (L2), `Lasso` (L1) and `ElasticNet` (L1+L2) inside `StandardScaler` pipelines with 5-fold cross-validation, R2-score and RMSE, and tuning `alpha` using `GridSearchCV` and `RandomizedSearchCV`.
## W4D3: Model Serialisation — joblib & pickle
Added `w4d3_model_serialisation.py` for training a `LogisticRegression` model inside a `StandardScaler` pipeline on the Breast Cancer dataset, saving the trained pipeline using `joblib.dump` and `pickle.dump`, loading both files back with `joblib.load` and `pickle.load`, and verifying that predictions after loading match the original model using accuracy score and `classification_report`.
## W4D4: FastAPI Model Serving Endpoint
Added `w4d4_fastapi_model_serving.py` for training a `LogisticRegression` model inside a `StandardScaler` pipeline on the Iris dataset, saving and loading it using `joblib`, and serving predictions through a `FastAPI` app with `GET /`, `GET /health` and `POST /predict` endpoints, using a `Pydantic` `BaseModel` for input validation and returning predicted species, confidence and class probabilities.
