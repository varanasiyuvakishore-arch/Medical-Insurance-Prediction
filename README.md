# Medical Insurance Charges Prediction

## Project Overview
This project uses Machine Learning to predict medical insurance charges based on personal and health-related information.

A Linear Regression model is trained using the Medical Cost Personal Dataset to estimate insurance charges for a given set of input details.

## Problem Statement
Medical insurance charges can vary depending on factors such as age, BMI, smoking habits, number of children, and region.

The goal of this project is to build a Machine Learning model that predicts insurance charges using these features.

## Dataset Information
- Dataset: Medical Cost Personal Dataset
- Total records after removing duplicates: 1,337
- Total columns: 7

### Features
| Feature | Description |
|---|---|
| age | Age of the individual |
| sex | Gender |
| bmi | Body Mass Index |
| children | Number of children |
| smoker | Smoking status |
| region | Residential region |
| charges | Medical insurance charges (target) |

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- VS Code

## Project Workflow
1. Load the dataset using Pandas.
2. Explore the dataset.
3. Check for missing values and duplicate records.
4. Remove duplicate records.
5. Convert categorical values into numerical values.
6. Separate input features and target variable.
7. Split the dataset into training and testing sets.
8. Train a Linear Regression model.
9. Evaluate model performance.
10. Predict medical insurance charges.

## Machine Learning Model
**Algorithm:** Linear Regression

**Train-Test Split:** 80:20

**Random State:** 42

## Model Performance

| Evaluation Metric | Result |
|---|---:|
| MAE | 4182.35 |
| MSE | 35493102.61 |
| R² Score | 0.8068 |

The model achieved an R² score of approximately 0.8068, meaning it explains about 80.68% of the variation in the test data.

## Sample Prediction

Example input:
- Age: 30
- Sex: Male
- BMI: 25.5
- Children: 1
- Smoker: No
- Region: Northwest

**Predicted Insurance Charges:** 4583.57

*This is an example model prediction, not an actual insurance quotation.*

## Project Files

| File | Purpose |
|---|---|
| `main.py` | Main Python code |
| `insurance.csv` | Dataset used for training |
| `insurance_model.pkl` | Saved trained model |
| `outputs/` | Project graphs and result screenshots |

## How to Run the Project

1. Clone or download this repository.
2. Open the project folder in VS Code.
3. Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn
```

4. Run the Python file:

```bash
python main.py
```

## Future Improvements
- Try additional Machine Learning algorithms.
- Improve categorical feature encoding.
- Compare model performance.
- Build a simple web interface for predictions.

## Conclusion
This project demonstrates a basic end-to-end Machine Learning workflow, including data preprocessing, model training, evaluation, prediction, and model saving using Python.

---

**Developed as a beginner-level Machine Learning project.**
## Project Results

![Model Results](outputs/medical_insurance_project_results.png)

