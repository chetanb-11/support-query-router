import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline

train = pd.read_csv("train_small.csv")
test = pd.read_csv("test_small.csv")

model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000), memory=None)
model.fit(train["text"], train["category"])

test["predicted"] = model.predict(test["text"])
print(classification_report(test["category"], test["predicted"], digits=3))

wrong = test[test["category"] != test["predicted"]]
print(len(wrong), "wrong predictions")
print(wrong.to_string())

joblib.dump(model, "model.joblib")