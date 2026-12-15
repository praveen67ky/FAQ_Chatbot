import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Load FAQ dataset
data = pd.read_csv(Path(__file__).parent / "faqs.csv")

# NLP model
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    sublinear_tf=True
)
faq_vectors = vectorizer.fit_transform(data["question"])

# Chatbot function
def chatbot(user_question):

    user_vector = vectorizer.transform([user_question])

    similarity = cosine_similarity(user_vector, faq_vectors)

    best_match = similarity.argmax()

    score = similarity[0][best_match]

    if score < 0.2:
        return "Sorry, I couldn't find a suitable answer. Please try another question.", score

    answer = data.iloc[best_match]["answer"]

    return answer, score

# Sidebar
st.sidebar.title("🤖 AI FAQ Chatbot")

st.sidebar.write("Your intelligent FAQ assistant.")

st.sidebar.write(f"Total FAQs: {len(data)}")

if st.sidebar.button("🧹 Clear Chat"):
    st.session_state.messages = []
    st.rerun()

# Main interface
st.title("🤖 AI FAQ Chatbot")

st.write("Welcome! Ask me anything about our FAQ dataset.")

st.divider()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if "score" in message:
            st.caption(
                f"Confidence Score: {message['score']:.2%}"
            )

# User input
user_question = st.chat_input("Type your question here...")

if user_question:

    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    # Generate response
    response, score = chatbot(user_question)

    # Add chatbot response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "score": score
    })

    st.rerun()