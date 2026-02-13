"""Fetch Reddit posts using PRAW."""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import praw
from dotenv import load_dotenv

from src.db import create_engine_and_session, upsert_posts_batch


def create_reddit_client() -> praw.Reddit:
    """Create authenticated Reddit client."""
    load_dotenv()

    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent = os.getenv("REDDIT_USER_AGENT", "redditsentiment/1.0")

    if not client_id or not client_secret:
        raise ValueError(
            "Missing Reddit credentials. Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in .env file."
        )

    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )


def submission_to_dict(submission: praw.models.Submission) -> dict[str, Any]:
    """Convert Reddit submission to dictionary."""
    return {
        "id": submission.id,
        "subreddit": str(submission.subreddit).lower(),
        "created_utc": datetime.fromtimestamp(submission.created_utc, tz=timezone.utc),
        "title": submission.title or "",
        "selftext": submission.selftext or "",
        "author": str(submission.author) if submission.author else "[deleted]",
        "score": submission.score,
        "num_comments": submission.num_comments,
        "url": submission.url,
        "fetched_at": datetime.now(timezone.utc),
    }


def fetch_subreddit_posts(
    reddit: praw.Reddit,
    subreddit_name: str,
    days: int = 7,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    """Fetch recent posts from a subreddit."""
    print(f"Fetching posts from r/{subreddit_name}...")

    subreddit = reddit.subreddit(subreddit_name)
    cutoff_time = datetime.now(timezone.utc) - timedelta(days=days)

    posts = []
    for submission in subreddit.new(limit=limit):
        submission_time = datetime.fromtimestamp(submission.created_utc, tz=timezone.utc)

        if submission_time < cutoff_time:
            break

        posts.append(submission_to_dict(submission))

    print(f"  Found {len(posts)} posts in the last {days} days")
    return posts


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Fetch Reddit posts")
    parser.add_argument(
        "--subreddit",
        type=str,
        required=True,
        help="Subreddit name(s), comma-separated (e.g., 'wallstreetbets,stocks')",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        help="Number of days to fetch (default: 7)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Max posts to check per subreddit (default: 1000)",
    )

    args = parser.parse_args()

    # Parse subreddits
    subreddits = [s.strip() for s in args.subreddit.split(",") if s.strip()]

    if not subreddits:
        print("Error: No subreddits specified")
        return

    # Create Reddit client
    reddit = create_reddit_client()

    # Create database session
    _, session = create_engine_and_session()

    # Fetch posts from each subreddit
    total_new = 0
    for subreddit_name in subreddits:
        try:
            posts = fetch_subreddit_posts(reddit, subreddit_name, args.days, args.limit)
            if posts:
                new_count = upsert_posts_batch(session, posts)
                total_new += new_count
                print(f"  Saved {new_count} new posts (total {len(posts)} fetched)")
        except Exception as e:
            print(f"  Error fetching r/{subreddit_name}: {e}")

    print(f"\nTotal new posts saved: {total_new}")


if __name__ == "__main__":
    main()
