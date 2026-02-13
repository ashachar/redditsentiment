"""Analyze sentiment of Reddit posts using VADER."""

from __future__ import annotations

import argparse

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.db import RedditPost, create_engine_and_session


def get_sentiment_label(compound_score: float) -> str:
    """Convert VADER compound score to label."""
    if compound_score >= 0.05:
        return "positive"
    elif compound_score <= -0.05:
        return "negative"
    else:
        return "neutral"


def analyze_post_sentiment(text: str, analyzer: SentimentIntensityAnalyzer) -> tuple[int, str]:
    """Analyze sentiment of a post.

    Returns:
        (vader_compound * 100, sentiment_label)
    """
    scores = analyzer.polarity_scores(text)
    compound = scores["compound"]
    return int(compound * 100), get_sentiment_label(compound)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Analyze sentiment of Reddit posts")
    parser.add_argument(
        "--subreddit",
        type=str,
        help="Only analyze posts from this subreddit",
    )
    parser.add_argument(
        "--reanalyze",
        action="store_true",
        help="Re-analyze posts that already have sentiment scores",
    )

    args = parser.parse_args()

    # Create database session
    _, session = create_engine_and_session()

    # Build query
    query = session.query(RedditPost)

    if args.subreddit:
        query = query.filter(RedditPost.subreddit == args.subreddit.lower())

    if not args.reanalyze:
        query = query.filter(RedditPost.vader_compound.is_(None))

    posts = query.all()

    if not posts:
        print("No posts to analyze")
        return

    print(f"Analyzing {len(posts)} posts...")

    # Create VADER analyzer
    analyzer = SentimentIntensityAnalyzer()

    # Analyze posts
    analyzed = 0
    for post in posts:
        # Combine title and selftext
        text = f"{post.title}\n\n{post.selftext or ''}".strip()

        if not text:
            continue

        vader_compound, sentiment_label = analyze_post_sentiment(text, analyzer)
        post.vader_compound = vader_compound
        post.sentiment_label = sentiment_label
        analyzed += 1

        if analyzed % 100 == 0:
            print(f"  Analyzed {analyzed}/{len(posts)}...")
            session.commit()

    session.commit()
    print(f"\nAnalyzed {analyzed} posts")

    # Print summary statistics
    positive = session.query(RedditPost).filter(RedditPost.sentiment_label == "positive").count()
    negative = session.query(RedditPost).filter(RedditPost.sentiment_label == "negative").count()
    neutral = session.query(RedditPost).filter(RedditPost.sentiment_label == "neutral").count()
    total = positive + negative + neutral

    if total > 0:
        print(f"\nSentiment Distribution:")
        print(f"  Positive: {positive} ({positive/total*100:.1f}%)")
        print(f"  Negative: {negative} ({negative/total*100:.1f}%)")
        print(f"  Neutral:  {neutral} ({neutral/total*100:.1f}%)")


if __name__ == "__main__":
    main()
