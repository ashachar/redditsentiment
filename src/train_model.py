"""Train a simple logistic regression model for sentiment classification."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from src.db import RedditPost, create_engine_and_session


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Train sentiment classification model")
    parser.add_argument(
        "--output",
        type=str,
        default="data/sentiment_model.pkl",
        help="Output path for model file",
    )
    parser.add_argument(
        "--subreddit",
        type=str,
        help="Only train on posts from this subreddit",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set size (default: 0.2)",
    )

    args = parser.parse_args()

    # Create database session
    _, session = create_engine_and_session()

    # Load posts with sentiment labels
    query = session.query(RedditPost).filter(RedditPost.sentiment_label.isnot(None))

    if args.subreddit:
        query = query.filter(RedditPost.subreddit == args.subreddit.lower())

    posts = query.all()

    if not posts:
        print("No labeled posts found. Run analyze_sentiment.py first.")
        return

    print(f"Loading {len(posts)} labeled posts...")

    # Prepare data
    texts = []
    labels = []

    for post in posts:
        text = f"{post.title}\n\n{post.selftext or ''}".strip()
        if text and post.sentiment_label:
            texts.append(text)
            labels.append(post.sentiment_label)

    if len(texts) < 100:
        print(f"Not enough data to train (only {len(texts)} posts). Need at least 100.")
        return

    print(f"Training on {len(texts)} posts...")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=args.test_size, random_state=42, stratify=labels
    )

    print(f"  Train set: {len(X_train)}")
    print(f"  Test set:  {len(X_test)}")

    # Create TF-IDF vectorizer
    print("\nVectorizing text...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train logistic regression
    print("Training logistic regression model...")
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced",
    )

    model.fit(X_train_vec, y_train)

    # Evaluate
    print("\nEvaluating model...")
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nTest Accuracy: {accuracy:.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save model
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_data = {
        "vectorizer": vectorizer,
        "model": model,
        "accuracy": accuracy,
        "classes": model.classes_.tolist(),
    }

    with open(output_path, "wb") as f:
        pickle.dump(model_data, f)

    print(f"\nModel saved to {output_path}")


if __name__ == "__main__":
    main()
