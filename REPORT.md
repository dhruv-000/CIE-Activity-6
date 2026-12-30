# CIE Activity-6: Auto MPG Model Deployment

## 1. Project details

| Item | Details |
| --- | --- |
| Project title | Auto MPG Model Lab |
| Student name / USN | Add your details |
| Course / class | Add your details |
| Activity | CIE Activity-6 — Project Deployment |
| Live project link | Paste the deployed Streamlit URL here |
| Source code link | Paste the GitHub repository URL here |

## 2. Objective

Build and deploy an interactive Streamlit application that demonstrates Linear Regression, Logistic Regression, K-Nearest Neighbors, and Support Vector Machine models using the Auto MPG dataset.

## 3. Dataset and preparation

The bundled `data/auto-mpg.csv` dataset has 398 vehicle records. The input features are cylinders, displacement, horsepower, weight, acceleration, model year, and origin. MPG is the numeric target for Linear Regression. For classification, records are labeled Higher MPG when MPG is at least the dataset median, and Lower MPG otherwise. Missing horsepower is imputed with the median using a scikit-learn pipeline.

## 4. Models and evaluation

Linear Regression predicts a continuous MPG value. Its test results are shown as mean absolute error and R². Logistic Regression, KNN, and SVM predict one of the two MPG groups; their test accuracy and confusion matrix are shown in the app. A train/test split is used so evaluation is performed on held-out records. The split can change with the sidebar random seed and test percentage.

## 5. Deployment steps

1. Upload the project files to a GitHub repository.
2. Create a Streamlit Community Cloud app from that repository and choose `app.py` as the entry point.
3. Open the deployed URL and confirm that each model loads and displays its result.
4. Add the deployed URL and repository URL to this report.

## 6. Screenshots

Add screenshots from your own deployed app below. Capture at least the main page and results for each model.

### Main page / dataset

![Main page and dataset screenshot](screenshots/main-page.png)

### Linear Regression results

![Linear Regression screenshot](screenshots/linear-regression.png)

### Logistic Regression results

![Logistic Regression screenshot](screenshots/logistic-regression.png)

### KNN results

![KNN screenshot](screenshots/knn.png)

### SVM results

![SVM screenshot](screenshots/svm.png)

## 7. Conclusion

The project provides a simple comparison of one regression model and three classification models through an interactive web app. Deployment makes the app accessible through a browser without requiring users to run the Python source code locally. Add your observed metric values and any deployment issues you encountered before submitting.
