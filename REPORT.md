# CIE Activity-6: Auto MPG Model Lab

## Project details

| Item | Details |
| --- | --- |
| Project title | Auto MPG Model Lab |
| Student name / USN | Add your details |
| Course / class | Add your details |
| Live project link | Add the Streamlit Cloud URL after deployment |
| Source code | [GitHub repository](https://github.com/dhruv-000/CIE-Activity-6) |

## Objective

Build and deploy a simple Streamlit application that demonstrates Linear Regression, Logistic Regression, K-Nearest Neighbors (KNN), and Support Vector Machine (SVM) using the Auto MPG dataset.

## Technologies used

Python, Streamlit, Pandas, scikit-learn, and Matplotlib.

## Dataset and method

The project uses 398 car records from the Auto MPG dataset. Seven vehicle measurements are used as input features: cylinders, displacement, horsepower, weight, acceleration, model year, and origin. Missing horsepower values are filled with the median.

Linear Regression predicts a numeric MPG value. Logistic Regression, KNN, and SVM classify cars as Higher MPG or Lower MPG, using the dataset median as the cutoff. The app splits the data into training and test sets and displays evaluation results for the selected model.

## Results shown in the screenshots

With a 20% test set and random seed 42, the Linear Regression screenshot shows a mean absolute error of 2.26 MPG and an R² score of 0.848. The Logistic Regression screenshot shows 93.8% accuracy. Its confusion matrix shows 36 correctly classified Lower MPG cars, 39 correctly classified Higher MPG cars, and 5 incorrect classifications.

## Screenshots

### Linear Regression results

![Linear Regression metrics](screenshots/linear-regression-metrics.png)

### Logistic Regression results

![Logistic Regression accuracy](screenshots/logistic-regression-metrics.png)

### Logistic Regression confusion matrix

![Logistic Regression confusion matrix](screenshots/logistic-regression-confusion-matrix.png)

### Linear Regression prediction chart

![Linear Regression actual versus predicted MPG](screenshots/linear-regression-chart.png)

## Conclusion

The app demonstrates how regression predicts a numeric value and how classification models assign cars to MPG groups. Its sidebar lets users select a model and adjust the test split and model settings. Add the live Streamlit URL and student details above before submitting.
