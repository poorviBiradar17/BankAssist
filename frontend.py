import streamlit as st
import requests
import time

# Page config
st.set_page_config(page_title="BankAssist", page_icon="🏦")
st.title("🏦 BankAssist")
st.caption("Your personal AI banking assistant")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Add a welcome message
    st.session_state.messages.append({"role": "assistant", "content": "Hello! I'm BankAssist. How can I help you with your banking today?"})

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("What is your banking question?"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Get assistant response from our API with a spinner
    with st.spinner("Thinking..."):
        try:
            # Add a small delay to show the spinner
            time.sleep(0.1)
            response = requests.post(
                "http://localhost:8000/chat",
                json={"message": prompt}
            )
            if response.status_code == 200:
                assistant_response = response.json()["response"]
            else:
                assistant_response = "Sorry, I'm having trouble connecting right now."
        except requests.exceptions.RequestException:
            assistant_response = "Sorry, I'm having trouble connecting to the server. Please make sure the backend is running."
    
    # Display assistant response
    with st.chat_message("assistant"):
        st.markdown(assistant_response)
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": assistant_response})