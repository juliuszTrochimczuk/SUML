import joblib

def makePrediction(features):
    return model.predict(features)

model = joblib.load("model.joblib")