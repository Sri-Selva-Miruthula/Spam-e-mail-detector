import pandas as pd
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Download NLTK resources
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

# Initialize Stemmer and pre-cached sets for speed
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))
punctuation_set = set(string.punctuation)

def preprocess_text(text):
    """
    1. Convert to lowercase
    2. Tokenize
    3. Remove special characters, stop words & punctuation (optimized)
    4. Apply Stemming
    """
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    
    # Speed optimized list comprehension
    y = [ps.stem(i) for i in tokens if i.isalnum() and i not in stop_words and i not in punctuation_set]
        
    return " ".join(y)

def run_training():
    # 1. Load Data
    print("Loading data...")
    df = pd.read_csv('dataset/spam.csv')
    
    # Check for missing values
    print("Dataset Info before cleaning:")
    print(df.info())
    
    # Remove missing values
    df.dropna(subset=['message', 'label'], inplace=True)
    
    # Remove duplicate records
    df.drop_duplicates(subset=['message'], keep='first', inplace=True)
    
    print("\nDataset Info after cleaning duplicates/nulls:")
    print(df.info())
    print("\nDataset Statistics:")
    print(df.describe())
    
    # 2. Data Preprocessing
    print("\nPreprocessing text (this may take a while)...")
    # In the original SMSSpamCollection, columns are 'label' and 'message'
    # Encoding label: ham -> 0, spam -> 1
    df['target'] = df['label'].map({'ham': 0, 'spam': 1})
    
    df['transformed_text'] = df['message'].apply(preprocess_text)
    
    # 3. EDA
    print("\nPerforming EDA...")
    if not os.path.exists('visuals'):
        os.makedirs('visuals')
        
    # Class Distribution
    plt.figure(figsize=(8, 6))
    sns.countplot(x='label', data=df, palette='viridis')
    plt.title('Distribution of Spam vs Ham')
    plt.savefig('visuals/distribution.png')
    plt.close()
    
    # WordClouds
    wc = WordCloud(width=500, height=500, min_font_size=10, background_color='white')
    
    spam_wc = wc.generate(df[df['target'] == 1]['transformed_text'].str.cat(sep=" "))
    plt.figure(figsize=(15, 6))
    plt.imshow(spam_wc)
    plt.axis('off')
    plt.title('Spam Emails WordCloud')
    plt.savefig('visuals/spam_wordcloud.png')
    plt.close()
    
    ham_wc = wc.generate(df[df['target'] == 0]['transformed_text'].str.cat(sep=" "))
    plt.figure(figsize=(15, 6))
    plt.imshow(ham_wc)
    plt.axis('off')
    plt.title('Ham Emails WordCloud')
    plt.savefig('visuals/ham_wordcloud.png')
    plt.close()
    
    # 4. Feature Extraction
    print("\nFeature Extraction...")
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X = tfidf.fit_transform(df['transformed_text'])
    y = df['target'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 5. Model Development
    models = {
        "Naive Bayes": MultinomialNB(alpha=0.2),
        "Logistic Regression": LogisticRegression(solver='liblinear', penalty='l2', C=1.0),
        "Linear SVM": LinearSVC(C=1.0, random_state=42)
    }
    
    results = []
    trained_models = {}
    
    print("\nTraining and Evaluating Models...")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1
        })
        trained_models[name] = model
        print(f"{name} -> Acc: {acc:.4f}, Prec: {prec:.4f}")
        
    results_df = pd.DataFrame(results).sort_values(by=['F1 Score', 'Accuracy', 'Precision'], ascending=[False, False, False])
    print("\nModel Comparison Table:")
    print(results_df)
    results_df.to_csv('visuals/model_comparison.csv', index=False)
    
    # 6. Model Selection
    # For Spam detection, Precision is usually more important (don't want to miss-classify Ham as Spam)
    # But we can also pick by F1 or Accuracy. Let's pick by Precision first, then Accuracy.
    best_model_name = results_df.iloc[0]['Model']
    best_model = trained_models[best_model_name]
    print(f"\nSelecting Best Model: {best_model_name}")
    
    # Save the model and vectorizer
    if not os.path.exists('saved_models'):
        os.makedirs('saved_models')
        
    with open('saved_models/model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    with open('saved_models/vectorizer.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
    
    # Extra: Save best model name for app
    with open('saved_models/best_model_info.pkl', 'wb') as f:
        pickle.dump(best_model_name, f)
        
    # 7. Model Evaluation (for the best model)
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.savefig('visuals/confusion_matrix.png')
    plt.close()
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Performance Plot
    results_df.plot(kind='bar', x='Model', figsize=(10, 6))
    plt.title('Model Performance Comparison')
    plt.ylabel('Score')
    plt.xticks(rotation=45)
    plt.savefig('visuals/performance_graph.png')
    plt.close()

    print("\nTraining workflow completed successfully!")

if __name__ == "__main__":
    run_training()
