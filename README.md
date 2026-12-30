# Auto MPG Model Lab

## Project details

- **Activity:** CIE Activity-6 — Project Deployment
- **Project:** Auto MPG Model Lab
- **Purpose:** Demonstrate regression and classification with four machine-learning models in an interactive Streamlit app.
- **Dataset:** Auto MPG, 398 car records. The app uses seven vehicle measurements to predict MPG or an MPG group.
- **Models:** Linear Regression, Logistic Regression, K-Nearest Neighbors (KNN), and Support Vector Machine (SVM).
- **Live project link:** Add the URL from your Streamlit Community Cloud deployment here.
- **Source code:** This project folder (or its GitHub repository).

## Run on your computer

Use Python 3.10 or newer. From this folder, run:

```bash
python -m venv .venv
```

Activate the environment, then install packages and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Put this folder in a GitHub repository. Include `app.py`, `requirements.txt`, and `data/auto-mpg.csv`.
2. In Streamlit Community Cloud, create an app from that repository and select `app.py` as the main file.
3. Deploy, open the public app URL, and try all four models.
4. Copy the live URL into the project details above. Capture screenshots of the app and results for the report.

## How the models work here

- **Linear Regression** predicts a numeric MPG value. The app shows mean absolute error (lower is better) and R² (closer to 1 is generally better).
- **Logistic Regression** classifies cars as Higher MPG or Lower MPG.
- **KNN** classifies a car from nearby training examples; the sidebar sets K, the neighbor count.
- **SVM** separates the two MPG groups; the sidebar sets C, which controls the penalty for classification errors.

For classification, the label is based on whether a car's MPG is at or above the dataset median (about 23 MPG). The test set is held out from model fitting. Missing horsepower values are filled with the training data median through a preprocessing pipeline, and classification features are scaled for KNN and SVM (and Logistic Regression).
