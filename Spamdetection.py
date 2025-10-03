import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st

# Ensure the raw string prefix 'r' is used for the path
data=pd.read_csv(r"C:\Users\Aliasgar Ghadiali\Spam Detector\spam.csv")

data.drop_duplicates(inplace=True)
data['Category']= data['Category'].replace(['ham','spam'],['Not spam','Spam'])

# Data Separation (Feature and Target)
mess = data['Message']
cat = data['Category']

# Split the dataset
mess_train,mess_test,cat_train,cat_test = train_test_split(mess,cat,test_size=0.2)

# Vectorization (Feature Extraction)
# 1. FIT the vectorizer on the TRAINING data (this learns the vocabulary)
cv = CountVectorizer(stop_words='english')
features_train = cv.fit_transform(mess_train)

# Creating a model
model = MultinomialNB()
model.fit(features_train, cat_train)

# Testing the model
# 2. TRANSFORM the test data using the *fitted* vectorizer
features_test = cv.transform(mess_test)

# Calculate and print the model's accuracy score
print(model.score(features_test, cat_test))

# Testing with custom messages
features_test2 = cv.transform(['Congratulations! You have won a lottery of $1000'])
print(model.predict(features_test2))

# Predict Data

def predict(message):
    input_message = cv.transform([message]).toarray()
    result = model.predict(input_message)
    return result

# Streamlit App

st.title("Spam Detection")

input_message = st.text_input("Enter the message")

if st.button("Predict"):
    result = predict(input_message)
    st.write(f"The message is: {result[0]}")

