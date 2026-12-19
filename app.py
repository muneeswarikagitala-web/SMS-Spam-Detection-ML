import streamlit as st
import joblib

# Load trained ML model
model = joblib.load("spam_model.pkl")
vec = joblib.load("vectorizer.pkl")

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩"
)

st.title("📩 SMS Spam Detection")
st.write("Check whether your message is Spam or Not Spam.")

message = st.text_area(
    "Enter your message:",
    placeholder="Type your SMS message here..."
)

if st.button("Check Message"):

    if message.strip():

        input_data = vec.transform([message])
        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.error("🚨 This message is SPAM!")
        else:
            st.success("✅ This message is NOT SPAM!")

    else:
        st.warning("Please enter a message first.")
