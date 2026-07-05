import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string

# Download NLTK resources if not present (safety fallback)
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Initialize components
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))
punctuation_set = set(string.punctuation)

def preprocess_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    
    # Speed optimized list comprehension matching train_model.py
    y = [ps.stem(i) for i in tokens if i.isalnum() and i not in stop_words and i not in punctuation_set]
    return " ".join(y)

# Load saved model and vectorizer
try:
    with open('saved_models/model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('saved_models/vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
except FileNotFoundError:
    model = None
    tfidf = None

def get_important_keywords(transformed_text, is_spam=True):
    """Extract keywords that contributed to classification dynamically using model weights"""
    if model is None or tfidf is None:
        return []
    
    words = list(set(transformed_text.split()))
    if not words:
        return []
    
    # Get vocabulary mapping
    vocab = tfidf.vocabulary_
    
    # Get model weights
    weights = None
    if hasattr(model, "coef_"):
        weights = model.coef_[0]
    elif hasattr(model, "feature_log_prob_"):
        weights = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        
    if weights is None:
        return words[:5]
        
    word_weights = []
    for w in words:
        if w in vocab:
            idx = vocab[w]
            weight = weights[idx]
            word_weights.append((w, weight))
            
    if not word_weights:
        return words[:5]
        
    if is_spam:
        # Sort descending (positive weights are spammy)
        word_weights.sort(key=lambda x: x[1], reverse=True)
        keywords = [w for w, weight in word_weights if weight > 0]
        if not keywords:
            keywords = [w for w, weight in word_weights]
    else:
        # Sort ascending (negative weights are hammy)
        word_weights.sort(key=lambda x: x[1], reverse=False)
        keywords = [w for w, weight in word_weights if weight < 0]
        if not keywords:
            keywords = [w for w, weight in word_weights]
            
    return keywords[:5]

def get_keyword_contributions(email_text):
    """Get contribution weight for each token in the email for visualization in UI"""
    if model is None or tfidf is None:
        return []
        
    transformed_text = preprocess_text(email_text)
    words = list(set(transformed_text.split()))
    if not words:
        return []
        
    vocab = tfidf.vocabulary_
    weights = None
    if hasattr(model, "coef_"):
        weights = model.coef_[0]
    elif hasattr(model, "feature_log_prob_"):
        weights = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        
    contributions = []
    for w in words:
        if w in vocab:
            idx = vocab[w]
            weight = float(weights[idx]) if weights is not None else 0.0
            contributions.append({"word": w, "weight": weight})
            
    # Sort contributions by absolute impact
    contributions.sort(key=lambda x: abs(x["weight"]), reverse=True)
    return contributions

def predict_spam(email_text):
    if model is None or tfidf is None:
        return "Model not trained", 0.0, [], []
        
    # 1. Preprocess
    transformed_email = preprocess_text(email_text)
    
    if not transformed_email.strip():
        # Fallback for empty/no-content emails after preprocessing
        return "Ham", 99.0, [], ["No significant content words detected"]
        
    # 2. Vectorize
    vector_input = tfidf.transform([transformed_email])
    
    # 3. Predict
    result = model.predict(vector_input)[0]
    
    # 4. Confidence
    if hasattr(model, "predict_proba"):
        confidence = model.predict_proba(vector_input)[0][result] * 100
    else:
        # For LinearSVC, we approximate confidence from decision_function
        decision = model.decision_function(vector_input)[0]
        # Map decision to a pseudo-probability using sigmoid
        confidence = (1 / (1 + pow(2.71828, -abs(decision)))) * 100
        
    label = "Spam" if result == 1 else "Ham"
    
    # 5. Explanations using dynamic feature attribution
    keywords = get_important_keywords(transformed_email, is_spam=(result == 1))
    
    reasons = []
    if label == "Spam":
        if keywords:
            reasons.append(f"Highly spam-associated words detected: {', '.join(keywords[:3])}")
        else:
            reasons.append("Structure matches typical marketing email layout")
        
        if len(transformed_email.split()) < 10:
            reasons.append("Spam markers concentrated in a short message")
    else:
        ham_keywords = get_important_keywords(transformed_email, is_spam=False)
        if ham_keywords:
            reasons.append(f"Contains friendly/conversational words: {', '.join(ham_keywords[:3])}")
        else:
            reasons.append("Standard conversational structure")
        reasons.append("Zero significant spam indicators detected")
        
    return label, round(confidence, 2), keywords, reasons

if __name__ == "__main__":
    test_mail = "You have won a free 1000 cash prize! Claim now by calling 12345."
    label, conf, kw, reasons = predict_spam(test_mail)
    print(f"Prediction: {label}")
    print(f"Confidence: {conf}%")
    print(f"Keywords: {kw}")
    print(f"Reasons: {reasons}")
    
    print("\nContributions:")
    print(get_keyword_contributions(test_mail))
