"""Database utilities for storing Reddit posts."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()


class RedditPost(Base):
    """Reddit post model."""

    __tablename__ = "reddit_posts"

    id = Column(String, primary_key=True)
    subreddit = Column(String, nullable=False, index=True)
    created_utc = Column(DateTime, nullable=False, index=True)
    title = Column(Text, nullable=False)
    selftext = Column(Text)
    author = Column(String)
    score = Column(Integer)
    num_comments = Column(Integer)
    url = Column(String)
    fetched_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    # Sentiment fields (populated by analysis)
    vader_compound = Column(Integer)  # VADER compound score * 100 (stored as int)
    sentiment_label = Column(String)  # positive/negative/neutral


def get_db_path() -> Path:
    """Get database path from environment or default."""
    db_path_str = os.getenv("DB_PATH", "data/reddit_posts.db")
    db_path = Path(db_path_str)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return db_path


def create_engine_and_session():
    """Create database engine and session."""
    db_path = get_db_path()
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    return engine, Session()


def upsert_post(session, post_data: dict[str, Any]) -> None:
    """Insert or update a Reddit post."""
    existing = session.query(RedditPost).filter_by(id=post_data["id"]).first()

    if existing:
        # Update existing post
        for key, value in post_data.items():
            if hasattr(existing, key):
                setattr(existing, key, value)
    else:
        # Insert new post
        post = RedditPost(**post_data)
        session.add(post)

    session.commit()


def upsert_posts_batch(session, posts_data: list[dict[str, Any]]) -> int:
    """Batch insert or update Reddit posts. Returns count of new posts."""
    new_count = 0
    for post_data in posts_data:
        existing = session.query(RedditPost).filter_by(id=post_data["id"]).first()
        if existing:
            for key, value in post_data.items():
                if hasattr(existing, key):
                    setattr(existing, key, value)
        else:
            post = RedditPost(**post_data)
            session.add(post)
            new_count += 1

    session.commit()
    return new_count


__all__ = [
    "RedditPost",
    "get_db_path",
    "create_engine_and_session",
    "upsert_post",
    "upsert_posts_batch",
]
