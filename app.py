
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained machine learning model
model = joblib.load("house_price_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get details entered by the user
    GrLivArea = float(request.form["GrLivArea"])
    OverallQual = int(request.form["OverallQual"])
    GarageCars = int(request.form["GarageCars"])
    TotalBsmtSF = float(request.form["TotalBsmtSF"])
    FullBath = int(request.form["FullBath"])
    YearBuilt = int(request.form["YearBuilt"])
    Neighborhood = request.form["Neighborhood"]
    HouseStyle = request.form["HouseStyle"]

    # Convert inputs into a DataFrame
    input_data = pd.DataFrame([{
        "GrLivArea": GrLivArea,
        "OverallQual": OverallQual,
        "GarageCars": GarageCars,
        "TotalBsmtSF": TotalBsmtSF,
        "FullBath": FullBath,
        "YearBuilt": YearBuilt,
        "Neighborhood": Neighborhood,
        "HouseStyle": HouseStyle
    }])

    # Predict house price
    prediction = model.predict(input_data)[0]

    # Display prediction on website
    return render_template(
        "index.html",
        prediction=round(prediction, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)
