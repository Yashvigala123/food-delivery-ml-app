from flask import Flask, render_template, request
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, confusion_matrix

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)

# ---------------- LOAD DATA ----------------

df = pd.read_csv("train.csv")

df.columns = df.columns.str.strip()

df.rename(columns={"Time_taken(min)": "Time_taken"}, inplace=True)

df["Time_taken"] = df["Time_taken"].str.extract('(\d+)')
df["Time_taken"] = pd.to_numeric(df["Time_taken"], errors="coerce")

df["Delivery_person_Age"] = pd.to_numeric(df["Delivery_person_Age"], errors="coerce")
df["Delivery_person_Ratings"] = pd.to_numeric(df["Delivery_person_Ratings"], errors="coerce")
df["multiple_deliveries"] = pd.to_numeric(df["multiple_deliveries"], errors="coerce")
df["Vehicle_condition"] = pd.to_numeric(df["Vehicle_condition"], errors="coerce")

df = df[[
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "Weatherconditions",
    "Road_traffic_density",
    "Vehicle_condition",
    "multiple_deliveries",
    "Time_taken"
]]

df["Weatherconditions"] = df["Weatherconditions"].astype("category").cat.codes
df["Road_traffic_density"] = df["Road_traffic_density"].astype("category").cat.codes

df.dropna(inplace=True)

df["On_Time"] = df["Time_taken"].apply(lambda x: 1 if x <= 30 else 0)

X = df.drop(["Time_taken", "On_Time"], axis=1)
y_reg = df["Time_taken"]
y_clf = df["On_Time"]

X_train, X_test, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.2, random_state=42)

_, _, y_train_clf, y_test_clf = train_test_split(
    X, y_clf, test_size=0.2, random_state=42)

reg_model = LinearRegression()
reg_model.fit(X_train, y_train_reg)

clf_model = LogisticRegression(max_iter=500)
clf_model.fit(X_train, y_train_clf)

# ---------------- ROUTES ----------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():

    time = ""
    status = ""

    if request.method == "POST":
        age = float(request.form["age"])
        rating = float(request.form["rating"])
        weather = int(request.form["weather"])
        traffic = int(request.form["traffic"])
        vehicle = int(request.form["vehicle"])
        deliveries = int(request.form["deliveries"])

        input_data = [[age, rating, weather, traffic, vehicle, deliveries]]

        pred_time = reg_model.predict(input_data)[0]
        pred_status = clf_model.predict(input_data)[0]

        time = round(pred_time, 2)
        status = "On-Time" if pred_status == 1 else "Delayed"

    return render_template("predict.html", time=time, status=status)


@app.route("/dashboard")
def dashboard():

    plt.figure()
    sns.histplot(df["Time_taken"], kde=True)
    plt.title("Delivery Time Distribution")
    plt.savefig("static/time_dist.png")
    plt.close()

    avg_time = round(df["Time_taken"].mean(), 2)
    on_time_rate = round(df["On_Time"].mean() * 100, 2)
    total_orders = len(df)

    return render_template("dashboard.html",
                           avg_time=avg_time,
                           on_time_rate=on_time_rate,
                           total_orders=total_orders)


@app.route("/performance")
def performance():

    y_pred_reg = reg_model.predict(X_test)
    y_pred_clf = clf_model.predict(X_test)

    r2 = round(r2_score(y_test_reg, y_pred_reg), 2)
    mse = round(mean_squared_error(y_test_reg, y_pred_reg), 2)
    acc = round(accuracy_score(y_test_clf, y_pred_clf) * 100, 2)

    cm = confusion_matrix(y_test_clf, y_pred_clf)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title("Confusion Matrix")
    plt.savefig("static/confusion.png")
    plt.close()

    return render_template("performance.html",
                           r2=r2,
                           mse=mse,
                           acc=acc)


if __name__ == "__main__":
    app.run(debug=True)