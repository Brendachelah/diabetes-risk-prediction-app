
import os
from pathlib import Path
import joblib
import pandas as pd
import gradio as gr

BASE_DIR = Path(__file__).parent

# Load trained models and feature order
logistic_model = joblib.load(BASE_DIR / "logistic_regression.pkl")
random_forest_model = joblib.load(BASE_DIR / "random_forest.pkl")
feature_columns = joblib.load(BASE_DIR / "feature_columns.pkl")


def predict_diabetes(
    model_choice,
    HighBP, HighChol, CholCheck, BMI, Smoker,
    Stroke, HeartDiseaseorAttack, PhysActivity,
    Fruits, Veggies, HvyAlcoholConsump,
    AnyHealthcare, NoDocbcCost, GenHlth,
    MentHlth, PhysHlth, DiffWalk, Sex,
    Age, Education, Income
):
    input_data = {
        "HighBP": HighBP,
        "HighChol": HighChol,
        "CholCheck": CholCheck,
        "BMI": BMI,
        "Smoker": Smoker,
        "Stroke": Stroke,
        "HeartDiseaseorAttack": HeartDiseaseorAttack,
        "PhysActivity": PhysActivity,
        "Fruits": Fruits,
        "Veggies": Veggies,
        "HvyAlcoholConsump": HvyAlcoholConsump,
        "AnyHealthcare": AnyHealthcare,
        "NoDocbcCost": NoDocbcCost,
        "GenHlth": GenHlth,
        "MentHlth": MentHlth,
        "PhysHlth": PhysHlth,
        "DiffWalk": DiffWalk,
        "Sex": Sex,
        "Age": Age,
        "Education": Education,
        "Income": Income
    }

    input_df = pd.DataFrame([input_data])[feature_columns]

    model = (
        logistic_model
        if model_choice == "Logistic Regression"
        else random_forest_model
    )

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        result = "Positive classification: Prediabetes or diabetes category."
    else:
        result = "Negative classification: No-diabetes category."

    return result, f"{probability * 100:.2f}%"


with gr.Blocks(title="Diabetes Risk Prediction") as app:

    gr.Markdown("# Diabetes Risk Prediction")
    gr.Markdown(
        "A machine learning demonstration using Logistic Regression "
        "and Random Forest."
    )

    gr.Markdown(
        "**Disclaimer:** Educational demonstration only. "
        "This application does not provide a medical diagnosis."
    )

    model_choice = gr.Dropdown(
        ["Logistic Regression", "Random Forest"],
        value="Logistic Regression",
        label="Select Prediction Model"
    )

    gr.Markdown("## Health Information")

    with gr.Row():
        with gr.Column():
            HighBP = gr.Radio([0, 1], value=0, label="High Blood Pressure")
            HighChol = gr.Radio([0, 1], value=0, label="High Cholesterol")
            CholCheck = gr.Radio([0, 1], value=0, label="Cholesterol Check")
            BMI = gr.Slider(12, 98, value=25, step=1, label="BMI")
            Smoker = gr.Radio([0, 1], value=0, label="Smoker")
            Stroke = gr.Radio([0, 1], value=0, label="History of Stroke")
            HeartDiseaseorAttack = gr.Radio(
                [0, 1], value=0, label="Heart Disease or Heart Attack"
            )
            PhysActivity = gr.Radio([0, 1], value=0, label="Physical Activity")
            Fruits = gr.Radio([0, 1], value=0, label="Consumes Fruits Daily")
            Veggies = gr.Radio([0, 1], value=0, label="Consumes Vegetables Daily")

        with gr.Column():
            HvyAlcoholConsump = gr.Radio(
                [0, 1], value=0, label="Heavy Alcohol Consumption"
            )
            AnyHealthcare = gr.Radio(
                [0, 1], value=0, label="Healthcare Coverage"
            )
            NoDocbcCost = gr.Radio(
                [0, 1], value=0, label="Unable to See Doctor Due to Cost"
            )
            GenHlth = gr.Slider(
                1, 5, value=3, step=1,
                label="General Health (1=Excellent, 5=Poor)"
            )
            MentHlth = gr.Slider(
                0, 30, value=0, step=1,
                label="Poor Mental Health Days"
            )
            PhysHlth = gr.Slider(
                0, 30, value=0, step=1,
                label="Poor Physical Health Days"
            )
            DiffWalk = gr.Radio(
                [0, 1], value=0, label="Difficulty Walking"
            )
            Sex = gr.Radio([0, 1], value=0, label="Sex (Dataset Code)")
            Age = gr.Dropdown(
                list(range(1, 14)), value=1,
                label="Age Category (Dataset Code)"
            )
            Education = gr.Dropdown(
                list(range(1, 7)), value=1,
                label="Education (Dataset Code)"
            )
            Income = gr.Dropdown(
                list(range(1, 9)), value=1,
                label="Income (Dataset Code)"
            )

    predict_button = gr.Button("Predict", variant="primary")

    gr.Markdown("## Prediction Results")
    prediction_output = gr.Textbox(label="Classification")
    probability_output = gr.Textbox(
        label="Model-estimated probability of positive category"
    )

    predict_button.click(
        fn=predict_diabetes,
        inputs=[
            model_choice,
            HighBP, HighChol, CholCheck, BMI, Smoker,
            Stroke, HeartDiseaseorAttack, PhysActivity,
            Fruits, Veggies, HvyAlcoholConsump,
            AnyHealthcare, NoDocbcCost, GenHlth,
            MentHlth, PhysHlth, DiffWalk, Sex,
            Age, Education, Income
        ],
        outputs=[prediction_output, probability_output]
    )

if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=False
    )
