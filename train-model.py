from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
import joblib

iris = load_iris()

x = iris['data']
y = iris['target']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Created model")
print("Accuracy: ", accuracy)
print(cm, "\n")

joblib.dump(model, 'model.joblib')

loaded_model = joblib.load('model.joblib')
prediction = loaded_model.predict(x_test)

accuracy = accuracy_score(y_test, prediction)
cm = confusion_matrix(y_test, prediction)

print("Loaded model")
print("Accuracy: ", accuracy)
print(cm)