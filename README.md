# 🏏 T20 Cricket Score Predictor

An end-to-end machine learning application that predicts the final first-innings score of an international T20 cricket match using the current match situation and XGBoost regression.

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Regression-orange)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live-red?logo=streamlit)](https://streamlit.io/)

**[🚀 Live Demo](https://score-predictor-k8gvzrmqejqql44kapp7yj9.streamlit.app/)**

## Project Overview

Predicting a T20 innings total is challenging because the expected score changes with wickets, remaining deliveries, run rate and recent momentum. This project converts historical ball-by-ball match data into match-state features and trains a regression model to estimate the final total.

## Features

- Select batting and bowling teams and match city.
- Enter the current score, overs completed, wickets fallen and runs scored in the previous five overs.
- Automatically calculate current run rate, balls remaining and wickets remaining.
- Predict the final innings score using a trained XGBoost pipeline.
- Interactive interface deployed using Streamlit.

## Dataset and Data Extraction

The data extraction notebook processes historical international T20 match files from a local `data/` directory. Match files are parsed using `yaml.safe_load`, normalized into tabular records, and converted into ball-by-ball observations.

Missing city values are inferred from venue names. Cities with more than 600 observations are retained in the feature-engineering notebook.

## Feature Engineering

| Feature | Description |
| --- | --- |
| Batting team | Team currently batting |
| Bowling team | Opposing team |
| City | Match location |
| Current score | Cumulative runs scored |
| Balls left | Remaining deliveries in a 120-ball innings |
| Wickets left | 10 minus cumulative wickets lost |
| Current run rate | Current score × 6 / balls bowled |
| Last five | Runs scored over the previous 30 ball records |

The target variable is the **final innings total**, calculated by summing runs within each match.

## Model Pipeline

The training notebook uses a Scikit-learn pipeline:

1. **OneHotEncoder** for batting team, bowling team and city.
2. **StandardScaler** for transformed features.
3. **XGBRegressor** for predicting the final score.

Model configuration:

```python
XGBRegressor(
    n_estimators=1000,
    learning_rate=0.2,
    max_depth=12,
    random_state=1
)
```

The dataset is split into 80% training and 20% testing data using `random_state=1`. The fitted pipeline is serialized as `pipe.pkl`.

## Model Performance

The saved output in the feature-engineering notebook reports:

| Metric | Test result |
| --- | ---: |
| R² score | 0.9890 |
| Mean Absolute Error (MAE) | 1.7707 runs |

MAE represents the average absolute difference between actual and predicted innings totals.

These are notebook results from a random ball-level split. They should not be interpreted as performance on entirely unseen matches because observations from the same match can appear in both training and testing sets.

## Tech Stack

- Python
- Pandas and NumPy
- PyYAML
- Scikit-learn
- XGBoost
- Streamlit
- Pickle

## Project Workflow

```text
Historical match files
        ↓
Ball-by-ball data extraction
        ↓
Feature engineering
        ↓
Train/test split
        ↓
One-hot encoding and scaling
        ↓
XGBoost regression
        ↓
Serialized pipeline
        ↓
Streamlit application
```

## Run Locally

```bash
git clone https://github.com/Dhruvgupta0908/score-predictor.git
cd score-predictor
pip install -r requirements.txt
streamlit run app.py
```

Ensure the serialized `pipe.pkl` file is available at the path expected by the application and that compatible package versions are installed.

## Future Improvements

- Use match-wise or chronological splitting to prevent information leakage.
- Evaluate performance on completely unseen matches.
- Calculate recent momentum before shuffling rows to preserve delivery order.
- Add input validation for overs, wickets and recent runs.
- Add weather, venue statistics and batting-strength features.
- Compare XGBoost with baseline regression models.
- Add prediction intervals instead of displaying only a single estimate.

## Links

- [Live application](https://score-predictor-k8gvzrmqejqql44kapp7yj9.streamlit.app/)
- [GitHub repository](https://github.com/Dhruvgupta0908/score-predictor)

---
