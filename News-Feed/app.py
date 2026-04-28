from flask import Flask, render_template, request, session, redirect, url_for
import requests
import pandas as pd
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import os
from dotenv import load_dotenv
from datetime import datetime, timedelta

# -----------------------------
# LOAD ENV VARIABLES
# -----------------------------
load_dotenv()

API_KEY = os.getenv("NEWS_API_KEY")
NEWS_URL = "https://newsapi.org/v2/top-headlines"

app = Flask(__name__)
app.secret_key = "supersecretkey"

# -----------------------------
# FETCH NEWS
# -----------------------------
def fetch_news(category="technology"):
    try:
        params = {
            "apiKey": API_KEY,
            "category": category,
            "language": "en"
        }
        response = requests.get(NEWS_URL, params=params)
        return response.json().get("articles", [])
    except:
        return []

# -----------------------------
# NLP + UTIL FUNCTIONS
# -----------------------------
def sentiment(text):
    return TextBlob(text).sentiment.polarity

def summarize(text):
    return ". ".join(text.split(".")[:2]) if text else ""

def fake_score(text):
    suspicious = ['shocking', 'click here', 'urgent', 'breaking!!!']
    return sum(word in text.lower() for word in suspicious)

def estimate_read_time(text):
    return max(1, len(text.split()) // 200)

TRUSTED_SOURCES = ['bbc', 'reuters', 'cnn', 'the verge']

def source_score(url):
    return 1 if any(src in url.lower() for src in TRUSTED_SOURCES) else 0

def personalization_score(content, keyword):
    return content.lower().count(keyword.lower()) if keyword else 0

# -----------------------------
# CLUSTERING
# -----------------------------
def trending_clusters(titles):
    if len(titles) < 3:
        return ["General"] * len(titles)

    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(titles)

    model = KMeans(n_clusters=3, random_state=42)
    model.fit(X)

    terms = vectorizer.get_feature_names_out()
    cluster_names = {}

    for i in range(3):
        center = model.cluster_centers_[i]
        top_words = [terms[j] for j in center.argsort()[-3:]]
        cluster_names[i] = " / ".join(top_words)

    return [cluster_names[label] for label in model.labels_]

# -----------------------------
# RANKING
# -----------------------------
def rank_score(sentiment, fake, credibility, personal):
    return (sentiment * 2) + credibility + (personal * 0.5) - (fake * 1.5)

# -----------------------------
# BOOKMARK ROUTE
# -----------------------------
@app.route('/bookmark', methods=['POST'])
def bookmark():
    article = request.form.to_dict()

    if 'bookmarks' not in session:
        session['bookmarks'] = []

    session['bookmarks'].append(article)
    session.modified = True

    return redirect(url_for('home'))

# -----------------------------
# MAIN ROUTE
# -----------------------------
@app.route('/', methods=['GET', 'POST'])
def home():
    news_data = []
    stats = {}
    summary = ""
    top_article = None

    if request.method == 'POST':
        category = request.form.get('category')
        keyword = request.form.get('keyword')
        sort_by = request.form.get('sort_by')
        cred_filter = request.form.get('credibility_filter')
        time_filter = request.form.get('time_filter')

        session['last_category'] = category
        session['last_keyword'] = keyword

        articles = fetch_news(category)

        for art in articles:
            title = art.get('title', '')
            desc = art.get('description') or ""
            url = art.get('url', '#')
            published = art.get("publishedAt", "")

            content = title + " " + desc

            if keyword and keyword.lower() not in content.lower():
                continue

            news_data.append({
                "title": title,
                "summary": summarize(desc),
                "sentiment": round(sentiment(content), 2),
                "fake": fake_score(content),
                "url": url,
                "read_time": estimate_read_time(content),
                "credibility": source_score(url),
                "personal_score": personalization_score(content, keyword),
                "publishedAt": published
            })

        df = pd.DataFrame(news_data)

        if not df.empty:

            # Time filter
            if time_filter == "recent":
                df['publishedAt'] = pd.to_datetime(df['publishedAt'], errors='coerce')
                df = df[df['publishedAt'] > datetime.utcnow() - timedelta(days=1)]

            # Credibility filter
            if cred_filter == "high":
                df = df[df['credibility'] == 1]

            df['topic'] = trending_clusters(df['title'])

            # Ranking
            df['rank'] = df.apply(
                lambda x: rank_score(
                    x['sentiment'], x['fake'],
                    x['credibility'], x['personal_score']
                ), axis=1
            )

            # Sorting
            if sort_by == "sentiment":
                df = df.sort_values(by='sentiment', ascending=False)
            elif sort_by == "read_time":
                df = df.sort_values(by='read_time')
            else:
                df = df.sort_values(by='rank', ascending=False)

            # Stats
            stats = {
                "total": len(df),
                "avg_sentiment": round(df['sentiment'].mean(), 2),
                "trusted": int(df['credibility'].sum())
            }

            # Trending summary
            top_topics = df['topic'].value_counts().head(3).index.tolist()
            summary = "Trending topics: " + ", ".join(top_topics)

            news_data = df.to_dict(orient='records')
            top_article = news_data[0] if news_data else None

    return render_template(
        'index.html',
        news=news_data,
        stats=stats,
        summary=summary,
        top=top_article,
        bookmarks=session.get('bookmarks', [])
    )

# -----------------------------
# RUN
# -----------------------------
if __name__ == '__main__':
    app.run(debug=True)
