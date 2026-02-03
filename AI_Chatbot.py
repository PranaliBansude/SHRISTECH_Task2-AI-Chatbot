import random
import re
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def clean_text(text):
    text = text.lower()
    text = re.sub('[^a-z ]', '', text)
    return text

rule_intents = {
    "greeting": ["hi", "hello", "hey"],
    "internship": ["internship", "training", "ai internship"],
    "contact": ["contact", "email", "phone"],
    "bye": ["bye", "exit", "quit"]
}

rule_responses = {
    "greeting": ["Hello!", "Hi there!", "Hey! How can I help you?"],
    "internship": ["This is an AI internship program with practical tasks."],
    "contact": ["You can contact us via official email or phone."],
    "bye": ["Goodbye!", "See you soon!"]
}

data = {
    "text": [
        "what is this internship",
        "tell me about training",
        "how to contact",
        "give contact details",
        "hello bot",
        "bye bye"
    ],
    "intent": [
        "internship",
        "internship",
        "contact",
        "contact",
        "greeting",
        "bye"
    ]
}

df = pd.DataFrame(data)
df["text"] = df["text"].apply(clean_text)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["intent"]

model = LogisticRegression()
model.fit(X, y)

def chatbot_response(user_input):
    user_input_clean = clean_text(user_input)
    words = user_input_clean.split()

    for intent, keywords in rule_intents.items():
        for word in keywords:
            if word in words:
                return random.choice(rule_responses[intent])

    X_test = vectorizer.transform([user_input_clean])
    predicted_intent = model.predict(X_test)[0]

    if predicted_intent in rule_responses:
        return random.choice(rule_responses[predicted_intent])

    return "Sorry, I didn't understand your query."

print("AI Chatbot Started (type 'exit' to quit)\n")

while True:
    user = input("You: ")
    if user.lower() == "exit":
        print("Bot: Goodbye!")
        break
    print("Bot:", chatbot_response(user))
