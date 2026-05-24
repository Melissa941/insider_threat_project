import streamlit as st
import pickle
import numpy as np
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import inside_threat_model
import shap

# Load the trained model

def load_model():
    with open('saved_steps.pkl', 'rb') as file:
        data = pickle.load(file)
    return data

data = load_model()
# Extract the trained model object from the loaded data
if isinstance(data, dict) and "model" in data:
    rf = data["model"]
else:
    rf = data

if rf is None:
    raise ValueError("No model found in saved_steps.pkl (expected key 'model').")

def show_prediction_page():
    st.title("Inside Threat Detection")

    st.write("### **Select Employee behavior profile**")
    
    X_columns = ['total_printed_pages', 'num_printed_pages_off_hours', 'total_files_burned', 'burned_from_other', 'has_criminal_record', 'num_entries', 'late_exit_flag', 'entry_during_weekend']

    has_criminal_record = st.selectbox("Has criminal record", ["Yes", "No"])
    total_printed_pages = st.slider("Total printed pages", 0, 500, 0)
    num_printed_pages_off_hours = st.slider("Number of printed pages during off-hours", 0, 500, 0)
    total_files_burned = st.slider("Total files burned", 0, 500, 0)
    burned_from_other = st.slider("Number of files burned from non-standard locations", 0, 500, 0)
    num_entries = st.slider("Number of entries", 0, 500, 0)
    late_exit_flag = st.checkbox("Late Exit Flag")
    entry_during_weekend = st.checkbox("Entry During Weekend")

    if st.button("Predict"):
        # Prepare the input data for prediction
        input_data = np.array([[total_printed_pages,
                                num_printed_pages_off_hours,
                                total_files_burned,
                                burned_from_other,
                                1 if has_criminal_record == "Yes" else 0,
                                num_entries,
                                1 if late_exit_flag else 0,
                                1 if entry_during_weekend else 0]])
        
        # Make the prediction using the loaded model
        prediction = rf.predict(input_data)
        # Making my prediction either 0 or 1 for classifiers
        prediction = np.where(prediction > 0.5, 1, 0)

        # Compute a confidence score when available (classifiers)
        if hasattr(rf, 'predict_proba'):
            confidence_score = rf.predict_proba(input_data)[0][1] * 100
        else:
            # For regressors, interpret the model output as a risk score in [0,1]
            try:
                score = float(prediction[0])
                confidence_score = max(0.0, min(1.0, score)) * 100
            except Exception:
                confidence_score = 0.0

        # Display the results (use threshold 0.5 for regressors)
        try:
            is_threat = (prediction[0] == 1) if (hasattr(prediction, '__getitem__') and (prediction[0] in (0, 1))) else (float(prediction[0]) >= 0.5)
        except Exception:
            is_threat = False

        st.write(f"### Classification Result: {'Threat' if is_threat else 'No Threat'}")
        st.write(f"### Confidence Score: {confidence_score:.2f}%")
        st.write("### Explanation of key risk indicators: ")
        if has_criminal_record == "Yes":
            st.write("- Employees with a criminal record may pose a higher risk.")
        if total_printed_pages > 100:
            st.write("- A high volume of printed pages can be a sign of data exfiltration.")
        if num_printed_pages_off_hours > 50:
            st.write("- High numbers of printed pages during off-hours can indicate suspicious activity.")
        if total_files_burned > 10:
            st.write("- Burning files from non-standard locations can be a red flag for data exfiltration.")
        if has_criminal_record == "No" and total_printed_pages <= 100 and num_printed_pages_off_hours <= 50 and total_files_burned <= 10:
            st.write("- No significant risk indicators detected based on the provided profile.")

        # Feature importance ranking

        st.write("### Feature Importance Ranking:")
        feature_importance = dict(zip(X_columns, rf.feature_importances_))

        # Sort the dictionary items by importance (value) in descending order
        sorted_feature_importance = sorted(feature_importance.items(), key=lambda item: item[1], reverse=True)

        for feature, importance in sorted_feature_importance:
            st.write(f"{feature}: {importance:.4f}")

        st.write("### Risk Score Breakdown:")
        # Lime explaination
        instance = input_data[0] # Access row by integer position and get values as numpy array
        explanation = inside_threat_model.explainer.explain_instance(
            data_row = instance,
            predict_fn = rf.predict_proba,
            num_features = 30
            )

        # Plot explanation
        fig = explanation.as_pyplot_figure()

        plt.tight_layout()

        # Show in Streamlit
        st.pyplot(fig)

        # Optional text explanation
        st.write("## Key Risk Indicators")

        for feature, weight in explanation.as_list():
            st.write(f"{feature}: {weight:.3f}")


        # SHAP explanation
        # shap.initjs()
        # shap.force_plot(inside_threat_model.explainer_shap.expected_value[1], input_data.iloc[0].values, feature_names=X_columns, matplotlib=True)
        # st.pyplot(bbox_inches='tight')

        # Generate SHAP values
        shap_values = inside_threat_model.explainer_shap.shap_values(input_data)

        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))

        # Summary plot
        shap.summary_plot(
            shap_values,
            input_data.iloc[0:1],  # Use the single instance for the summary plot
            feature_names=X_columns,
            show=False
        )

        # Display in Streamlit
        st.pyplot(fig)

        # Create force plot
        # figu = shap.force_plot(
        #     inside_threat_model.explainer_shap.expected_value[1],
        #     shap_values[1][0],
        #     input_data.iloc[0],
        #     matplotlib=True
        # )

        # # Display in Streamlit
        # st.pyplot(plt.gcf(), bbox_inches='tight')

        # explainer_shap = shap.Explainer(iso, X)
        # shap_values = explainer_shap(X[user_idx:user_idx+1])
        # print('\nSHAP Explanation:')
        # for name, value in zip(features.columns[1:], shap_values.values[0]):
        #     print(f'{name}: {value:.3f}') 