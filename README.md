# Reddit Sentiment Analysis

A simplified tool for extracting Reddit posts and performing basic sentiment analysis.

## Features

- Fetch historical Reddit posts from specific subreddits
- Store posts in a local SQLite database
- Perform sentiment analysis using VADER (Valence Aware Dictionary and sEntiment Reasoner)
- Simple logistic regression model for sentiment classification
- Basic visualization of sentiment trends

## Installation

```bash
# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -e .
```

## Configuration

Create a `.env` file with your Reddit API credentials:

```
REDDIT_CLIENT_ID=your_client_id
REDDIT_CLIENT_SECRET=your_client_secret
REDDIT_USER_AGENT=redditsentiment/1.0
```

## Usage

### Fetch Reddit Posts

```bash
# Fetch posts from a subreddit
python -m src.fetch_posts --subreddit wallstreetbets --days 7

# Fetch from multiple subreddits
python -m src.fetch_posts --subreddit "wallstreetbets,stocks,investing" --days 30
```

### Analyze Sentiment

```bash
# Analyze sentiment of fetched posts
python -m src.analyze_sentiment

# Train a simple model
python -m src.train_model
```

### View Results

```bash
# Generate sentiment report
python -m src.generate_report --subreddit wallstreetbets --days 7
```

## Project Structure

```
redditsentiment/
├── src/
│   ├── __init__.py
│   ├── fetch_posts.py      # Fetch Reddit posts
│   ├── analyze_sentiment.py # Run sentiment analysis
│   ├── train_model.py      # Train simple ML model
│   ├── generate_report.py  # Generate visualizations
│   └── db.py               # Database utilities
├── data/                   # SQLite database (gitignored)
├── pyproject.toml
├── .env.example
├── .gitignore
└── README.md
```

## Differences from Complex Trading Bots

This is a **simplified** sentiment analysis tool focused on learning and demonstration:

- ✅ Simple VADER sentiment analysis (no complex feature engineering)
- ✅ Basic logistic regression (no XGBoost or ensemble models)
- ✅ SQLite storage (no Supabase/PostgreSQL)
- ✅ Direct Reddit API usage (no complex backfill strategies)
- ✅ Educational focus with clear, readable code

## License

MIT
