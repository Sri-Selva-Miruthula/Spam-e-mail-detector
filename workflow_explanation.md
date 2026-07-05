# Project Workflow Explanation 🔄

This project follows a standard Machine Learning Pipeline:

### 1. Data Collection
- Source: **SMS Spam Collection Dataset** (UCI Repository).
- Format: Tab-separated values (TSV) converted to CSV.

### 2. Data Preprocessing (NLP)
Every message goes through the following stages:
1. **Lowercasing:** Uniformity in case.
2. **Tokenization:** Splitting sentences into individual words.
3. **Cleaning:** Removing special characters, punctuation, and non-alphanumeric tokens.
4. **Stopword Removal:** Filtering out common words (like 'is', 'the', 'and') that don't add semantic value.
5. **Stemming:** Reducing words to their root form (e.g., "running" -> "run") using the **Porter Stemmer**.

### 3. Feature Engineering
- **TF-IDF (Term Frequency-Inverse Document Frequency):** Converts text into numerical vectors. 
- It weights words based on how rare they are across the dataset, making important keywords stand out.

### 4. Model Training & Comparison
- We implement three distinct algorithms:
    - **Multinomial Naive Bayes:** Great for text classification.
    - **Logistic Regression:** A baseline linear model.
    - **Linear Support Vector Machine (SVM):** Often yields the highest accuracy for high-dimensional text data.

### 5. Evaluation
- Evaluation is based on **Precision** (avoiding false alarms) and **Recall** (catching all spam).
- Visualized using Confusion Matrices and Bar Charts.

### 6. Deployment
- The best model is serialized using **Pickle**.
- A **Streamlit** dashboard provides the user interface for interacting with the model.
