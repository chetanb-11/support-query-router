import pandas as pd

BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
train = pd.read_csv(BASE + "train.csv")
test = pd.read_csv(BASE + "test.csv")

categories = [
    "card_arrival", "lost_or_stolen_card", "card_not_working",
    "declined_card_payment", "cash_withdrawal_charge", "exchange_rate",
    "pending_transfer", "request_refund", "change_pin", "terminate_account",
]

train = train[train["category"].isin(categories)]
test = test[test["category"].isin(categories)]

print(train.head())
print(train["category"].value_counts())
print(len(train), len(test))

train.to_csv("train_small.csv", index = False)
test.to_csv("test_small.csv", index = False)