# Medical-Insurance-Prediction
Medical Insurance Charges Prediction using Python and Machine Learning
# Medical Insurance Charges Prediction

## Project Overview
This project predicts medical insurance charges using Machine Learning and Python. It uses customer details such as age, sex, BMI, number of children, smoking status, and region to estimate insurance charges.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Pickle

## Dataset
The dataset contains 1338 records and 7 columns:
- Age
- Sex
- BMI
- Children
- Smoker
- Region
- Charges

After removing duplicate records, 1337 records were used.

## Project Workflow
1. Data Collection
2. Data Exploration
3. Data Cleaning
4. Data Preprocessing
5. Categorical Data Encoding
6. Feature Selection
7. Train-Test Split
8. Linear Regression Model Training
9. Model Evaluation
10. New Insurance Charges Prediction
11. Model Saving using Pickle

## Machine Learning Model
**Linear Regression**

## Model Evaluation Results
| Metric | Result |
|---|---:|
| MAE | 4182.35 |
| MSE | 35493102.61 |
| R² Score | 0.8068 |

## Sample Prediction
Predicted Insurance Charges: 4583.57

## Project Files
- `main.py` – Python source code
- `insurance.csv` – Dataset
- `insurance_model.pkl` – Saved trained model

## How to Run
1. Install the required Python libraries.
2. Keep `main.py` and `insurance.csv` in the same folder.
3. Run:

```bash
python main.py
```

## Conclusion
This project demonstrates how Machine Learning can be used to predict medical insurance charges based on customer information.
