# Machine Learning Data Preprocessing Techniques

This script is a comprehensive guide to essential data preprocessing steps for machine learning, using Python libraries like **Pandas** and **Scikit-learn**.

-----

## What It Does

This code walks through several key stages of preparing a dataset for modeling.

### **1. Handling Missing Data**

  * **Identification**: It starts by creating a `DataFrame` with missing values (`NaN`) and uses `.isnull().sum()` to count them.
  * **Elimination**: Demonstrates how to drop rows or columns containing `NaN` values using `df.dropna()`.
  * **Imputation**: Shows how to fill in missing values using different strategies (**mean**, **median**, **most frequent**) with Scikit-learn's `SimpleImputer`.

### **2. Encoding Categorical Data**

  * **Ordinal Features**: It maps ordinal text features (like clothing sizes 'S', 'M', 'L') to numerical values.
  * **Nominal Features**: For features without an intrinsic order (like colors), it uses both Scikit-learn's `LabelEncoder`/`OneHotEncoder` and Pandas' `get_dummies()` to convert them into a machine-readable format.

### **3. Dataset Partitioning**

  * Loads the **Wine dataset** from the UCI Machine Learning Repository.
  * Splits the data into training and testing sets using `train_test_split`, ensuring the class distribution is maintained with the `stratify` parameter.

### **4. Feature Scaling**

  * **Normalization**: Applies Min-Max scaling to scale features to a range of [0, 1].
  * **Standardization**: Uses `StandardScaler` to transform features to have a mean of 0 and a standard deviation of 1, which is a common requirement for many ML algorithms.

### **5. Feature Selection**

  * **L1 Regularization**: Uses Logistic Regression with an L1 penalty, which shrinks the coefficients of less important features to zero, effectively performing feature selection.
  * **Sequential Backward Selection (SBS)**: Implements a custom SBS algorithm to iteratively remove the least important feature until the desired number of features is reached.
  * **Random Forest Importance**: Trains a `RandomForestClassifier` and uses its `feature_importances_` attribute to rank features by their contribution to the model's predictive power.

-----

## How to Run

1.  **Install Libraries**:
    You'll need `pandas`, `scikit-learn`, and `matplotlib`.

    ```bash
    pip install pandas scikit-learn matplotlib
    ```

2.  **Execute the Script**:
    Save the code as a Python file (e.g., `preprocessing.py`) and run it. The script will print the outputs of each step and generate plots for feature scaling and selection.

    ```bash
    python preprocessing.py
    ```
