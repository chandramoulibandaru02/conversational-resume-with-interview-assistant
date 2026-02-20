import os
from dotenv import load_dotenv
load_dotenv()
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory
import streamlit as st
api=os.getenv("GROQ_API_PATH")
st.title("Conversational Resume with Interview Coach")

from langchain_groq import ChatGroq

from langchain_community.document_loaders import PyPDFLoader

model=ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=api,
    temperature=0.2
)

store={}

def get_session_history(session_id:str)->BaseChatMessageHistory:
    if session_id not in store:
        store[session_id]=ChatMessageHistory()
    return store[session_id]


uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")

if uploaded_file is not None:
    with open("temp_resume.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    loader = PyPDFLoader("temp_resume.pdf")
    pages = loader.load()

    st.session_state.resume_text = "\n".join(
        [page.page_content for page in pages]
    )

    st.success("Resume loaded successfully!")


jobdescription_input=st.text_area("Paste the Job Description here")

from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
prompt = ChatPromptTemplate.from_messages([
    ("system",
     """You are a senior recruiter with 15+ years of experience hiring for technical roles.
     Evaluate candidates using strict 2026 hiring standards.
     Be analytical, structured, and honest.
     """),
    
    MessagesPlaceholder(variable_name="messages"),

    ("human",
     """
     Resume:
     {resume}

     Job Description:
     {job_description}

     User Request:
     {input}
     """)
])



chain=prompt|model

with_message_history=RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="messages"
)


if "session_id" not in st.session_state:
    st.session_state.session_id = "user_1"

# ==============================
# Chat Interface
# ==============================

user_input = st.chat_input("Ask for evaluation, improvements, or optimization...")

if user_input and st.session_state.get("resume_text", "") and jobdescription_input:

    response = with_message_history.invoke(
        {
            "resume": st.session_state.get("resume_text", "")
,
            "job_description": jobdescription_input,
            "input": user_input
        },
        config={"configurable": {"session_id": st.session_state.session_id}}
    )

    st.chat_message("user").write(user_input)
    st.chat_message("assistant").write(response.content)



