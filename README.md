# Titanic Survival Predictor

A small Streamlit web app that predicts the chance that a Titanic passenger survived, using a decision tree built with scikit-learn.

## How it works
- The model (max_depth=4) was trained on 714 passengers from the seaborn Titanic dataset.
- Inputs: ticket class, sex, age and fare.
- Output: the estimated chance of survival, shown as a percentage.
- Test accuracy: about 79.7% (baseline of always guessing "did not survive": 59.4%).

## Files
- app.py: the Streamlit app
- model.joblib: the saved model
- requirements.txt: the packages needed

## Limits
This is an educational example. It describes patterns in a historical dataset and is not advice. The dataset is small, so predictions are only rough estimates.