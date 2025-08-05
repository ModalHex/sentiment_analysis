"""
sentiment_analysis.py

A script for performing sentiment analysis on product reviews using spaCy and TextBlob.
It loads a dataset, cleans it, analyzes sentiment, compares review similarity, and visualizes results.
"""
#1) Importing Libraries
import pandas as pd
import numpy as np
import nltk
import spacy
from spacytextblob.spacytextblob import SpacyTextBlob
from textblob import TextBlob
import matplotlib.pyplot as plt

# Download necessary NLTK resources
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')

# Load spaCy model and add TextBlob pipe
nlp = spacy.load("en_core_web_md")
nlp.add_pipe("spacytextblob")
print("spaCy model en_core_web_md loaded successfully")

#2) Load Dataset
def load_dataset(path):
    """
    Load the dataset from the given CSV path.

    Args:
        path (str): Path to the CSV file.

    Returns:
        pd.DataFrame: Loaded DataFrame.
    """
    try:
        df = pd.read_csv(path, low_memory=False)
        print("Dataset loaded successfully.")
        return df
    except FileNotFoundError:
        print("Error: Dataset file not found.")
        exit()

#Cleaning and Inspecting Data
def inspect_and_clean_data(df):
    """
    Inspect missing values and clean the DataFrame.

    Drops irrelevant or missing columns and rows with missing values in key columns.

    Args:
        df (pd.DataFrame): Input DataFrame.

    Returns:
        pd.DataFrame: Cleaned DataFrame.
    """
    missing = df.isnull().sum()
    missing_percent = (missing / len(df)) * 100
    print("\nMissing values per column:")
    for col, count in missing.items():
        print(f"{col} has {count} missing values")
    print("\nPercentage of missing values per column:")
    for col, percent in missing_percent.items():
        print(f"{col} has {percent:.2f}% missing values")

    drop_cols = [
        col for col in [
            "reviews.didPurchase", "reviews.id",
            "reviews.userCity", "reviews.userProvince"
        ] if col in df.columns
    ]
    df.drop(columns=drop_cols, inplace=True)

    required_cols = [
        "asins", "reviews.date", "reviews.doRecommend",
        "reviews.numHelpful", "reviews.rating",
        "reviews.text", "reviews.title", "reviews.username"
    ]
    for col in required_cols:
        if col in df.columns:
            df = df[df[col].notnull()]
    return df

#5) Sentiment Analysis Function
def analyze_sentiment(review):
    """
    Analyze the sentiment of a review using spaCy and TextBlob.

    Args:
        review (str): The review text.

    Returns:
        dict: Sentiment label, polarity, and raw sentiment.
    """
    if not review or not isinstance(review, str):
        return {
            "sentiment": "neutral",
            "polarity": 0.0,
            "error": "Invalid review"
        }
    doc = nlp(review)
    polarity = doc._.blob.polarity
    sentiment = doc._.blob.sentiment
    if polarity > 0.1:
        sentiment_label = "positive"
    elif polarity < -0.1:
        sentiment_label = "negative"
    else:
        sentiment_label = "neutral"
    return {
        "sentiment": sentiment_label,
        "polarity": polarity,
        "raw_sentiment": sentiment
    }


def main():
    """
    Main function to execute sentiment analysis workflow.
    """
    # Load dataset
    dataset_path = "1429_1.csv"  # Adjust path if needed
    dataframe = load_dataset(dataset_path)

    # Inspect and clean data
    dataframe = inspect_and_clean_data(dataframe)

    # Create working dataset
    #this is technically step 4
    reviews_data = dataframe["reviews.text"]
    clean_data = dataframe.copy()

    #6) Test sentiment analysis on sample reviews ie
    
    sample_indices = [0, 10, 20, 30]
    print("\nSentiment Analysis Results for Sample Reviews:")
    for index in sample_indices:
        if index < len(reviews_data):
            review = reviews_data.iloc[index]
            result = analyze_sentiment(review)
            print(f"Review {index}: {review}")
            print(
                f"Sentiment: {result['sentiment']} "
                f"(Polarity: {result['polarity']:.2f})\n"
            )
        else:
            print(f"Index {index} is out of bounds")

    #7) Compare similarity between two reviews
    if len(reviews_data) > 10:
        doc1 = nlp(reviews_data.iloc[0])
        doc2 = nlp(reviews_data.iloc[10])
        similarity_score = doc1.similarity(doc2)
        print(
            f"Similarity between review 0 and review 10: "
            f"{similarity_score:.2f}"
        )
    else:
        print("Not enough reviews to compute similarity")

    #8) Apply sentiment analysis to full dataset
    print("\nApplying sentiment analysis to all reviews...")
    clean_data["sentiment"] = [
        analyze_sentiment(review)["sentiment"] for review in reviews_data
    ]
    clean_data["polarity"] = [
        analyze_sentiment(review)["polarity"] for review in reviews_data
    ]
    print("Sentiment analysis applied.")

    #9) Save results
    output_path = "sentiment_analysis_results.csv"
    clean_data.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")

    #10) Visualize sentiment distribution
    plt.figure(figsize=(8, 5))
    clean_data["sentiment"].value_counts().plot(
        kind="bar", color=["green", "gray", "red"]
    )
    plt.title("Sentiment Distribution of Reviews")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Reviews")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()