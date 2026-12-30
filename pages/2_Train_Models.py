from sklearn.neural_network import MLPClassifier

# داخل دالة التدريب (بعد تقسيم X_train, X_test, y_train, y_test وتجهيز scaler):
ann_model = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    max_iter=int(epochs),
    random_state=42,
)
ann_model.fit(X_train_scaled, y_train)
ann_pred = ann_model.predict(X_test_scaled)
