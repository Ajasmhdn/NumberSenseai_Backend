import joblib
from sklearn.ensemble import RandomForestClassifier

# dummy sample (replace with real training)
X_train = [[0.6, 2200, 120000, 0.1, 1.2, 0.0]]
y_train = [0]  # class indices

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, "model.pkl")
print("✅ saved model.pkl")
