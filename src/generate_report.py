"""Generate sentiment analysis reports and visualizations."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sqlalchemy import func

from src.db import RedditPost, create_engine_and_session

# Set style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)


def generate_sentiment_over_time(
    session,
    subreddit: str | None,
    days: int,
    output_dir: Path,
):
    """Generate sentiment trend over time."""
    query = session.query(RedditPost).filter(RedditPost.sentiment_label.isnot(None))

    if subreddit:
        query = query.filter(RedditPost.subreddit == subreddit.lower())

    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    query = query.filter(RedditPost.created_utc >= cutoff)

    posts = query.all()

    if not posts:
        print("No posts found for the specified criteria")
        return

    # Convert to DataFrame
    data = []
    for post in posts:
        data.append(
            {
                "date": post.created_utc.date(),
                "sentiment": post.sentiment_label,
                "vader_compound": post.vader_compound / 100.0 if post.vader_compound else 0,
            }
        )

    df = pd.DataFrame(data)

    # Plot 1: Sentiment counts over time
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    sentiment_by_date = df.groupby(["date", "sentiment"]).size().unstack(fill_value=0)

    sentiment_by_date.plot(kind="bar", stacked=True, ax=ax1, color=["red", "gray", "green"])
    ax1.set_title(f"Sentiment Distribution Over Time ({days} days)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Number of Posts")
    ax1.legend(title="Sentiment")
    ax1.tick_params(axis="x", rotation=45)

    # Plot 2: Average VADER score over time
    avg_vader = df.groupby("date")["vader_compound"].mean()
    avg_vader.plot(ax=ax2, marker="o", color="blue", linewidth=2)
    ax2.axhline(y=0, color="red", linestyle="--", alpha=0.5)
    ax2.set_title("Average VADER Sentiment Score Over Time")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("VADER Compound Score")
    ax2.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    output_file = output_dir / f"sentiment_trend_{days}d.png"
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    print(f"Saved: {output_file}")
    plt.close()


def generate_sentiment_distribution(
    session,
    subreddit: str | None,
    output_dir: Path,
):
    """Generate sentiment distribution pie chart."""
    query = session.query(
        RedditPost.sentiment_label, func.count(RedditPost.id).label("count")
    ).filter(RedditPost.sentiment_label.isnot(None))

    if subreddit:
        query = query.filter(RedditPost.subreddit == subreddit.lower())

    results = query.group_by(RedditPost.sentiment_label).all()

    if not results:
        print("No sentiment data found")
        return

    labels = []
    counts = []
    colors = {"positive": "green", "negative": "red", "neutral": "gray"}
    pie_colors = []

    for label, count in results:
        labels.append(label.capitalize())
        counts.append(count)
        pie_colors.append(colors.get(label, "blue"))

    plt.figure(figsize=(8, 8))
    plt.pie(counts, labels=labels, colors=pie_colors, autopct="%1.1f%%", startangle=90)
    plt.title("Overall Sentiment Distribution")
    plt.axis("equal")

    output_file = output_dir / "sentiment_distribution.png"
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    print(f"Saved: {output_file}")
    plt.close()


def print_summary_stats(session, subreddit: str | None):
    """Print summary statistics."""
    query = session.query(RedditPost)

    if subreddit:
        query = query.filter(RedditPost.subreddit == subreddit.lower())

    total_posts = query.count()
    analyzed_posts = query.filter(RedditPost.sentiment_label.isnot(None)).count()

    print("\n" + "=" * 50)
    print("SUMMARY STATISTICS")
    print("=" * 50)
    print(f"Total posts: {total_posts}")
    print(f"Analyzed posts: {analyzed_posts}")

    if analyzed_posts > 0:
        positive = query.filter(RedditPost.sentiment_label == "positive").count()
        negative = query.filter(RedditPost.sentiment_label == "negative").count()
        neutral = query.filter(RedditPost.sentiment_label == "neutral").count()

        print(f"\nSentiment breakdown:")
        print(f"  Positive: {positive} ({positive/analyzed_posts*100:.1f}%)")
        print(f"  Negative: {negative} ({negative/analyzed_posts*100:.1f}%)")
        print(f"  Neutral:  {neutral} ({neutral/analyzed_posts*100:.1f}%)")

        # Average VADER score
        avg_vader = (
            query.filter(RedditPost.vader_compound.isnot(None))
            .with_entities(func.avg(RedditPost.vader_compound))
            .scalar()
        )
        if avg_vader:
            print(f"\nAverage VADER score: {avg_vader/100:.3f}")

    print("=" * 50 + "\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Generate sentiment analysis report")
    parser.add_argument(
        "--subreddit",
        type=str,
        help="Only analyze posts from this subreddit",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        help="Number of days to include in trend analysis (default: 7)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/reports",
        help="Output directory for reports",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create database session
    _, session = create_engine_and_session()

    # Print summary
    print_summary_stats(session, args.subreddit)

    # Generate visualizations
    print("Generating visualizations...")
    generate_sentiment_distribution(session, args.subreddit, output_dir)
    generate_sentiment_over_time(session, args.subreddit, args.days, output_dir)

    print(f"\nReports saved to {output_dir}")


if __name__ == "__main__":
    main()
