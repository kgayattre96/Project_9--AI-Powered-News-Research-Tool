# AI-Powered News Research Tool

## 1. Project Overview

The AI-Powered News Research Tool is a Python-based application that retrieves relevant news articles for a given research topic and generates structured research insights using a Large Language Model (LLM).

The application combines NewsAPI for news retrieval, LangChain for LLM orchestration, Groq for AI-powered report generation, and Streamlit for the user interface.

## 2. Project Objective

To develop an interactive news research assistant that helps users:
- Search for news articles based on a research topic.
- Retrieve relevant articles with source information.
- Classify articles based on keyword relevance.
- Generate structured AI-powered research insights.
- Access original articles for further verification.

## 3. Technologies Used

- Python
- Google Colab
- Streamlit
- LangChain
- Groq API
- NewsAPI
- Python-dotenv

## 4. Key Features

- Topic-based news retrieval.
- Article metadata extraction, including title, publisher, publication date and URL.
- Rule-based article relevance classification.
- AI-generated research summaries and insights.
- Structured research reports.
- Original article source links.
- Input validation and error handling.

## 5. Project Workflow

1. User enters a research topic through the Streamlit interface.
2. NewsAPI retrieves news articles related to the topic.
3. Article metadata is extracted and prepared.
4. A keyword-based relevance mechanism classifies retrieved articles.
5. Relevant article information is passed to the LangChain pipeline.
6. Groq generates structured research insights.
7. Streamlit displays the articles and AI-generated report.

## 6. Project Structure

```text
news-research-tool/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── Project_9_News_Research_Tool_Final.ipynb
