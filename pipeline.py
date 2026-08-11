import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

# first verify the model connection works

# load google API key from the .env file
load_dotenv()

# Langchain wrapper around the Gemini API
model = ChatGoogleGenerativeAI(
    model = 'gemini-3.5-flash',
    google_api_key = os.environ.get('GEMINI_API_KEY'),
    temperature = 0.7
)

# manual version

# response = model.invoke([
#     SystemMessage(content='You are a professional content writer. Draft clear, engaging content on the given topic.'),
#     HumanMessage(content='Topic: The benefits of daily walking')
# ])
# print(response.text)

# Now let's turn this from one manual call into an actual langchain chain: ChatPromptTemplate and LCEL which is pipe operator |

# Building the Writer as a proper template
from langchain_core.prompts import ChatPromptTemplate

# writer agent

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a professional content writer. Draft clear, engaging, 
    well structured content on the given topic in about 150-200 words. 
    Focus on getting the ideas down well; don't worry about it being perfect."""),
    ("human", "Topic: {topic}")
])

# chain the template -> model -> parser using LCEL's pipe operator
writer_chain = writer_prompt | model | StrOutputParser()

# run it
draft = writer_chain.invoke({"topic": "The benefits of daily walking"})
# print(draft)   # gives plain string without for editor agent .content or .text due to StrOutputParser.

# Editor Agent

editor_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a strict but constructive editor. You will be given a draft. 
     Improve its clarity, structure, and engagement. Fix any weak phrasing, 
     Do not change the core meaning or topic. Add a concrete example of one is missing. 
     Return only the improved version of the text, with no extra commentary.
     Also check the text carefully for spelling errors, missing spaces, or 
     typos, and correct them. If you add an example or claim, make sure it 
     is realistic and not exaggerated — avoid overstating current capabilities."""),
     ("human", "Here is the draft to review and improve: \n\n{draft}")

])

editor_chain = editor_prompt | model | StrOutputParser()

final_output = editor_chain.invoke({"draft": draft})

print("--- Raw Draft (Agent 1: Writer) ---")
print(draft)

print("\n--- Final Output (Agent 2: Editor) ---")
print(final_output)


topic2 = "Why quantum computers are different from classical computers."

draft_2 = writer_chain.invoke({'topic': topic2})
final_output_2 = editor_chain.invoke({"draft": draft_2})

print('--- Raw Draft (Agent 1: Writer) - Topic 2 ---')
print(draft_2)

print('\n--- Final Output (Agent 2: Editor) - Topic 2 ---')
print(final_output_2)







