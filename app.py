import streamlit as st
import os
import re
from newsapi import NewsApiClient
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Page configuration
st.set_page_config(
    page_title="AI News Research Tool",
    page_icon="📰",
    layout="wide"
)

# Application title
st.title("📰 AI-Powered News Research Tool")
st.write(
    "Explore recent news and generate structured research insights "
    "using AI."
)

# API credentials
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

# Initialize API services
if not GROQ_API_KEY or not NEWS_API_KEY:
    st.error("API credentials are missing. Please configure your API keys.")
    st.stop()

newsapi = NewsApiClient(api_key=NEWS_API_KEY)

GROQ_MODEL = "openai/gpt-oss-120b"

groq = ChatGroq(
    api_key=GROQ_API_KEY,
    model=GROQ_MODEL,
    temperature=0.2
)

st.sidebar.success("API services initialized successfully.")

# Supported research topics
topic_keywords = {
    "ancient egyptian civilization": [
        "egypt", "egyptian", "pyramid", "pharaoh",
        "alexander", "tomb", "archaeology",
        "archaeologist", "giza"
    ],
    "artificial intelligence": [
        "artificial intelligence", "AI",
        "machine learning", "generative AI",
        "large language model", "automation",
        "Anthropic", "OpenAI", "AI model",
        "AI technology"
    ],
    "electric vehicle industry": [
        "electric vehicle", "EV", "electric car",
        "BYD", "Tesla", "battery",
        "charging", "automotive", "EV industry",
        "Ford", "Tata Motors", "MG Motor"
    ]
}

# Topic aliases
topic_aliases = {
    "ai": "artificial intelligence",
    "ev": "electric vehicle industry",
    "electric vehicles": "electric vehicle industry",
    "egypt": "ancient egyptian civilization"
}

# Validate research query
def validate_research_query(query):
    if not isinstance(query, str) or not query.strip():
        return "Please enter a valid research query."

    query = query.strip()

    if len(query) < 2:
        return "Research query must contain at least 2 characters."

    if not re.search(r"[a-zA-Z]", query):
        return "Research query must contain meaningful text."

    return "Valid"



# Additional research topics
topic_keywords.update({
    "semiconductor industry": [
        "semiconductor", "semiconductors", "chip manufacturing",
        "chip industry", "microchip", "integrated circuit",
        "TSMC", "Intel", "NVIDIA", "Samsung Electronics",
        "chip shortage", "fabrication"
    ],
    "reliance industries": [
        "Reliance Industries", "Reliance Jio", "Jio",
        "Reliance Retail", "Mukesh Ambani",
        "Jio Financial", "Reliance Energy",
        "Reliance oil", "Reliance petrochemicals"
    ],
    "supply chain": [
        "supply chain", "supply chains", "logistics",
        "procurement", "inventory management", "shipping",
        "warehousing", "distribution network",
        "global trade", "sourcing"
    ]
})

topic_aliases.update({
    "semiconductors": "semiconductor industry",
    "chips": "semiconductor industry",
    "reliance": "reliance industries",
    "supply chain management": "supply chain"
})

# Filter relevant news articles

def classify_article_relevance(query, article):

    topic = query.strip().lower()
    topic = topic_aliases.get(topic, topic)

    keywords = topic_keywords.get(topic, [])

    if not keywords:
        return "Low"

    title = (article.get("title") or "").lower()
    description = (article.get("description") or "").lower()

    title_matches = [
        keyword for keyword in keywords
        if re.search(
            r"(?<!\w)" + re.escape(keyword.lower()) + r"(?!\w)",
            title
        )
    ]

    description_matches = [
        keyword for keyword in keywords
        if re.search(
            r"(?<!\w)" + re.escape(keyword.lower()) + r"(?!\w)",
            description
        )
    ]

    if title_matches:
        return "High"
    elif description_matches:
        return "Moderate"
    else:
        return "Low"


def filter_relevant_articles(query, articles):

    relevant_articles = []

    for article in articles:

        relevance = classify_article_relevance(query, article)

        if relevance in ["High", "Moderate"]:
            article_copy = article.copy()
            article_copy["relevance"] = relevance
            relevant_articles.append(article_copy)

    return relevant_articles
def get_news_articles(query, page_size=10):
    try:
        response = newsapi.get_everything(
            q=query,
            language="en",
            sort_by="publishedAt",
            page_size=page_size
        )
        return response.get("articles", [])

    except Exception as e:
        print("NewsAPI Error:", str(e))
        return []


# Prepare article information
def prepare_articles(articles):
    summaries = []

    for index, article in enumerate(articles, start=1):
        title = article.get("title") or "Unavailable"
        description = article.get("description") or "Description unavailable"
        source = article.get("source", {}).get("name") or "Unknown source"
        published = article.get("publishedAt") or "Unavailable"
        url = article.get("url") or "Unavailable"

        summaries.append(f"""
Article {index}
Title: {title}
Description: {description}
Source: {source}
Published: {published}
URL: {url}
""")

    return "\n".join(summaries)
# Improved research summarization prompt
news_template = """
You are an AI assistant helping an equity research analyst.

Based only on the research query and provided news articles,
generate a concise, accurate and professionally structured research report.

Research Query: {query}

News Articles:
{summaries}

Include exactly these five sections:

1. Executive Summary
2. Key News Developments
3. Potential Business or Market Implications
4. Relevant Risks and Uncertainties
5. Sources and Article Links

Formatting Instructions:
- Use clean Markdown formatting.
- Use headings, bullet points and Markdown tables where appropriate.
- Never generate HTML tags such as <br>, <div> or <p>.
- Do not include raw HTML or XML in the report.
- Keep tables concise and readable.
- Use separate bullet points instead of HTML line breaks.
- Avoid repeating the same news development.
- Include article titles, publishers, publication dates and original URLs.

Accuracy Instructions:
- Use only the provided article information.
- Do not invent facts, statistics or sources.
- Distinguish reported facts from potential implications.
- Clearly mention when information is insufficient.
- Label analytical interpretations as possible implications.
- Do not present assumptions as confirmed facts.
- Do not predict future events.
"""

news_prompt = PromptTemplate(
    template=news_template,
    input_variables=["query", "summaries"]
)

news_chain = news_prompt | groq | StrOutputParser()

st.sidebar.success("Research summarization prompt configured.")

# Complete news research function
def perform_news_research(query, page_size=10):

    validation = validate_research_query(query)

    if validation != "Valid":
        return validation, []

    try:
        articles = get_news_articles(query, page_size)

        if not articles:
            return "No news articles found or NewsAPI request failed.", []

        relevant_articles = filter_relevant_articles(query, articles)

        if not relevant_articles:
            return "No sufficiently relevant articles found.", []

        article_information = prepare_articles(relevant_articles)

        summary = news_chain.invoke({
            "query": query,
            "summaries": article_information
        })

        return summary, relevant_articles

    except Exception as e:
        print("Research Pipeline Error:", str(e))
        return "Unable to generate research summary due to an API or processing error.", []
# Sidebar settings
st.sidebar.header("Research Settings")

page_size = st.sidebar.slider(
    "Number of news articles",
    min_value=5,
    max_value=20,
    value=10,
    step=5
)

# Research input
st.subheader("Research a Topic")

query = st.text_input(
    "Enter your research topic",
    placeholder="Example: Artificial Intelligence"
)

search_button = st.button(
    "Generate Research Insights",
    type="primary"
)
# Generate research insights
if search_button:

    if not query.strip():
        st.warning("Please enter a research topic.")

    else:
        with st.spinner("Researching news articles and generating insights..."):

            summary, relevant_articles = perform_news_research(
                query,
                page_size
            )

        st.subheader("AI Research Insights")
        summary = re.sub(r"<br\s*/?>", "\n", summary, flags=re.IGNORECASE)
        st.markdown(summary)

        if relevant_articles:
            st.subheader("Relevant News Articles")

            for index, article in enumerate(relevant_articles, start=1):
                with st.expander(f"{index}. {article.get('title') or 'Untitled'}"):

                    st.write("**Relevance:**", article.get("relevance", "Unclassified"))
                    st.write("**Source:**", article.get("source", {}).get("name", "Unknown"))
                    st.write("**Published:**", article.get("publishedAt", "Unavailable"))
                    st.write("**Description:**", article.get("description") or "Unavailable")

                    if article.get("url"):
                        st.markdown(f"[Read Original Article]({article['url']})")

# Application footer
st.divider()

st.markdown(
    """
    <div style="text-align: center;">
        <p><b>AI-Powered News Research Tool</b></p>
        <p>Built using Python, Streamlit, LangChain, Groq and NewsAPI</p>
        <p>AI-generated insights are based on available article titles and descriptions.
        Always refer to the original news articles for complete information.</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Additional research topic keywords
topic_keywords.update({

    "semiconductor industry": [
        "semiconductor", "semiconductors", "chip manufacturing",
        "chip industry", "microchip", "integrated circuit",
        "TSMC", "Intel", "NVIDIA", "Samsung Electronics",
        "chip shortage", "fabrication"
    ],

    "reliance industries": [
        "Reliance Industries", "Reliance Jio", "Jio",
        "Reliance Retail", "Mukesh Ambani",
        "Jio Financial", "Reliance Energy",
        "Reliance oil", "Reliance petrochemicals"
    ],

    "supply chain": [
        "supply chain", "supply chains",
        "logistics", "procurement",
        "inventory management", "shipping",
        "warehousing", "distribution network",
        "global trade", "sourcing"
    ]
})

# Additional topic aliases
topic_aliases.update({
    "semiconductors": "semiconductor industry",
    "chips": "semiconductor industry",
    "reliance": "reliance industries",
    "supply chain management": "supply chain"
})

print("Additional research topics configured successfully!")
print("Supported topics:", list(topic_keywords.keys()))

