# Weather Condition Classification using Support Vector Machine (SVM)

## Objective

The objective of this project is to develop a Support Vector Machine (SVM) classifier that predicts whether weather conditions are **Warm** or **Cool** using meteorological observations collected from the Open-Meteo API.

---

## API Documentation Link

https://open-meteo.com/

---

## Libraries Used

- Pandas
- NumPy
- Matplotlib
- Requests
- Scikit-learn

---

## Methodology

1. Fetch weather data from the Open-Meteo API.
2. Convert the JSON response into a Pandas DataFrame.
3. Create the target variable (`Weather_Class`).
4. Check for missing values.
5. Encode the target variable.
6. Split the dataset into 80% training and 20% testing sets.
7. Standardize the feature values using `StandardScaler`.
8. Train an SVM classifier with the RBF kernel.
9. Predict weather conditions for the test dataset.
10. Evaluate the model using Accuracy Score, Precision, Recall, F1-Score, and a Confusion Matrix.

---

## Results

The SVM classifier successfully classified weather conditions into Warm and Cool categories. The evaluation metrics indicate good predictive performance, and the confusion matrix demonstrates that most weather conditions are classified correctly.

---

## Conclusion

This project demonstrates that Support Vector Machines can effectively classify weather conditions using meteorological features. Feature scaling is essential for SVM because the algorithm relies on distance calculations. Although SVM provides high classification accuracy, its computational complexity increases as the size of the dataset grows.
