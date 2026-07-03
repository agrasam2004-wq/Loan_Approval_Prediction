from flask import Flask, render_template, request
import joblib
import numpy as np

# --------------------------------------------------
# Create Flask Application
# --------------------------------------------------

app = Flask(__name__)

# --------------------------------------------------
# Load Saved Model & Label Encoders
# --------------------------------------------------

model = joblib.load("loan_prediction_model.pkl")
encoders = joblib.load("encoders.pkl")


# --------------------------------------------------
# Home Page
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# Prediction Route
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # ------------------------------------------
        # Encode categorical values
        # ------------------------------------------

        gender = encoders["Gender"].transform(
            [request.form["Gender"]]
        )[0]

        married = encoders["Married"].transform(
            [request.form["Married"]]
        )[0]

        dependents = encoders["Dependents"].transform(
            [request.form["Dependents"]]
        )[0]

        education = encoders["Education"].transform(
            [request.form["Education"]]
        )[0]

        self_employed = encoders["Self_Employed"].transform(
            [request.form["Self_Employed"]]
        )[0]

        property_area = encoders["Property_Area"].transform(
            [request.form["Property_Area"]]
        )[0]

        # ------------------------------------------
        # Read numerical values
        # ------------------------------------------

        applicant_income = float(
            request.form["ApplicantIncome"]
        )

        coapplicant_income = float(
            request.form["CoapplicantIncome"]
        )

        loan_amount = float(
            request.form["LoanAmount"]
        )

        loan_term = float(
            request.form["Loan_Amount_Term"]
        )

        credit_history = int(
            request.form["Credit_History"]
        )

        # ------------------------------------------
        # Arrange features exactly like training
        # ------------------------------------------

        features = np.array([[
            gender,
            married,
            dependents,
            education,
            self_employed,
            applicant_income,
            coapplicant_income,
            loan_amount,
            loan_term,
            credit_history,
            property_area
        ]])

        # ------------------------------------------
        # Predict
        # ------------------------------------------

        prediction = model.predict(features)

        probability = model.predict_proba(features)

        # ------------------------------------------
        # Approval
        # ------------------------------------------

        if prediction[0] == 1:

            result = "Approved"

            confidence = probability[0][1] * 100

            result_color = "success"

        else:

            result = "Rejected"

            confidence = probability[0][0] * 100

            result_color = "danger"

        # ------------------------------------------
        # Confidence Message
        # ------------------------------------------

        if confidence >= 95:

            confidence_message = "Excellent Confidence"

        elif confidence >= 85:

            confidence_message = "Very High Confidence"

        elif confidence >= 70:

            confidence_message = "High Confidence"

        elif confidence >= 60:

            confidence_message = "Moderate Confidence"

        else:

            confidence_message = "Low Confidence"

        # ------------------------------------------
        # Return Page
        # ------------------------------------------

        return render_template(

            "index.html",

            prediction=result,

            confidence=round(confidence, 2),

            confidence_message=confidence_message,

            result_color=result_color,

            applicant_income=applicant_income,

            coapplicant_income=coapplicant_income,

            loan_amount=loan_amount,

            loan_term=loan_term,

            property_area=request.form["Property_Area"],

            gender=request.form["Gender"],

            married=request.form["Married"],

            education=request.form["Education"],

            self_employed=request.form["Self_Employed"],

            dependents=request.form["Dependents"],

            credit_history=request.form["Credit_History"]

        )

    except Exception as e:

        return render_template(

            "index.html",

            prediction="Error",

            error_message=str(e)

        )


# --------------------------------------------------
# Run Application
# --------------------------------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
