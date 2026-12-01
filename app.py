import streamlit as st
import pandas as pd
import joblib

# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Obesity Level Prediction",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    /* Page background: clearly coloured, applied to every Streamlit layer */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: linear-gradient(135deg, #06B6D4 0%, #14B8A6 50%, #1E293B 100%) !important;
    }

    /* Make the top header bar transparent so it doesn't show a white strip */
    [data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Form card: soft blue instead of white/grey */
    div[data-testid="stForm"] {
        background: #e0e7ff !important;
        padding: 1.35rem 1.5rem;
        border: 1px solid #a5b4fc;
        border-radius: 16px;
        box-shadow: 0 5px 18px rgba(49, 46, 129, .15);
    }

    /* Labels: dark so they're readable */
    div[data-testid="stForm"] label p,
    div[data-testid="stWidgetLabel"] p {
        color: #1e1b4b !important;
        font-weight: 600;
    }

    .section-title {
        color: #1E293B;
        font-size: 1.18rem;
        font-weight: 700;
        margin: .4rem 0 1rem 0;
    }

    /* ...keep your other rules (.block-container, .hero, buttons, .result-card, .note) as they were... */
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# Load the trained model bundle
# Keep obesity_model.pkl in the same folder as app.py.
# The uploaded model was trained with scikit-learn 1.5.2.
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("obesity_model.pkl")


try:
    saved_objects = load_model()
    model = saved_objects["Model"]
    ohe = saved_objects["OHE"]
    label_encoder = saved_objects["LE"]
    scaler = saved_objects["Scaler"]
    cat_cols = list(saved_objects["Cat_Columns"])
    num_cols = list(saved_objects["Num_Columns"])
except FileNotFoundError:
    st.error(
        "Model file not found. Put obesity_model.pkl in the same folder as app.py."
    )
    st.stop()
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>⚖️ Obesity Level Prediction</h1>
        <p>Enter the information below to get a machine-learning prediction.</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.info(
    "Academic project demonstration only. This prediction is not a medical "
    "diagnosis or a substitute for advice from a qualified healthcare professional."
)

# ---------------------------------------------------------
# User input form
# Field names and category values follow the training dataset.
# ---------------------------------------------------------
with st.form("obesity_prediction_form"):

    st.markdown('<div class="section-title">👤 Personal information</div>',
                unsafe_allow_html=True)
    left, right = st.columns(2)

    with left:
        Gender = st.selectbox("Gender", ["Male", "Female"])
        Age = st.number_input("Age (years)", min_value=14, max_value=80, value=22)
        Height = st.number_input(
            "Height (metres)",
            min_value=1.0,
            max_value=2.5,
            value=None,
            step=0.01,
            format="%.2f",
            placeholder="Example: 1.70"
        )
        Weight = st.number_input(
            "Weight (kg)",
            min_value=20.0,
            max_value=300.0,
            value=None,
            step=0.1,
            format="%.1f",
            placeholder="Example: 70.0"
        )

    with right:
        family_history_with_overweight = st.selectbox(
            "Family history with overweight", ["yes", "no"]
        )
        SMOKE = st.selectbox("Do you smoke?", ["yes", "no"])
        SCC = st.selectbox(
            "Do you monitor your calorie consumption?", ["yes", "no"]
        )

    st.divider()
    st.markdown('<div class="section-title">🍎 Eating habits</div>',
                unsafe_allow_html=True)
    left, right = st.columns(2)

    with left:
        FAVC = st.selectbox(
            "Frequent consumption of high-calorie food?", ["yes", "no"]
        )
        FCVC = st.slider(
            "Frequency of vegetable consumption",
            min_value=1.0, max_value=3.0, value=2.0, step=0.1
        )
        NCP = st.slider(
            "Number of main meals per day",
            min_value=1.0, max_value=4.0, value=3.0, step=0.1
        )
        CAEC = st.selectbox(
            "Eating between meals",
            ["no", "Sometimes", "Frequently", "Always"]
        )

    with right:
        CH2O = st.slider(
            "Daily water consumption (dataset scale)",
            min_value=1.0, max_value=3.0, value=2.0, step=0.1
        )
        CALC = st.selectbox(
            "Alcohol consumption",
            ["no", "Sometimes", "Frequently", "Always"]
        )

    st.divider()
    st.markdown('<div class="section-title">🏃 Physical activity and transport</div>',
                unsafe_allow_html=True)
    left, right = st.columns(2)

    with left:
        FAF = st.slider(
            "Physical activity frequency (dataset scale)",
            min_value=0.0, max_value=3.0, value=1.0, step=0.1
        )

    with right:
        TUE = st.slider(
            "Technology usage time (dataset scale)",
            min_value=0.0, max_value=2.0, value=1.0, step=0.1
        )

    MTRANS = st.selectbox(
        "Main transportation method",
        [
            "Public_Transportation",
            "Automobile",
            "Walking",
            "Motorbike",
            "Bike"
        ]
    )

    st.divider()
    submitted = st.form_submit_button(
        "🔍 Predict obesity level",
        use_container_width=True
    )


# ---------------------------------------------------------
# Prepare input exactly as it was prepared during training:
# OneHotEncoder categorical columns FIRST, then MinMaxScaler
# numerical columns. Reorder by model.feature_names_in_.
# ---------------------------------------------------------
if submitted:
    if Height is None or Weight is None:
        st.error("Please enter both your height and weight.")
    else:
        try:
            input_data = pd.DataFrame([{
                "Gender": Gender,
                "Age": Age,
                "Height": Height,
                "Weight": Weight,
                "family_history_with_overweight": family_history_with_overweight,
                "FAVC": FAVC,
                "FCVC": FCVC,
                "NCP": NCP,
                "CAEC": CAEC,
                "SMOKE": SMOKE,
                "CH2O": CH2O,
                "SCC": SCC,
                "FAF": FAF,
                "TUE": TUE,
                "CALC": CALC,
                "MTRANS": MTRANS
            }])

            # Match the exact column order used to fit the encoders.
            input_cat = ohe.transform(input_data[cat_cols])
            input_num = scaler.transform(input_data[num_cols])

            # The notebook trained the model with categorical features first.
            final_input = pd.concat(
                [input_cat, input_num],
                axis=1
            )

            # Match the model's exact training feature names and order.
            if hasattr(model, "feature_names_in_"):
                expected_features = list(model.feature_names_in_)
                missing_features = [
                    feature for feature in expected_features
                    if feature not in final_input.columns
                ]
                extra_features = [
                    feature for feature in final_input.columns
                    if feature not in expected_features
                ]

                if missing_features or extra_features:
                    raise ValueError(
                        f"Feature mismatch. Missing: {missing_features}; "
                        f"Unexpected: {extra_features}"
                    )

                final_input = final_input.reindex(columns=expected_features)

            prediction_encoded = model.predict(final_input)
            prediction_label = label_encoder.inverse_transform(
                prediction_encoded.astype(int)
            )[0]

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Predicted obesity category</div>
                    <div class="result-value">{prediction_label}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        except Exception as error:
            st.error(f"Prediction could not be completed: {error}")
            st.caption(
                "Check that obesity_model.pkl is the model bundle created "
                "from the supplied training notebook."
            )

st.markdown(
    '<div class="note">Obesity Level Prediction · Machine Learning Academic Project</div>',
    unsafe_allow_html=True
)
