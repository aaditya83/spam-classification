import streamlit as st
from model import predict_text


st.title("Email Spam Classifier")
st.write("Enter an email message to classify it as spam or not spam.")

user_input = st.text_area("Email Message")

if st.button("Classify"):
    if user_input:
        result = predict_text(user_input)
        st.write(f"The email is classified as: {result}")
    else:
        st.write("Please enter an email message to classify.")



