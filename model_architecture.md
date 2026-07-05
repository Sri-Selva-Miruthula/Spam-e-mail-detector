# Model Architecture Description 🧠

### 1. The Vectorization Layer: TF-IDF
The system uses the `TfidfVectorizer` from Scikit-Learn with a maximum of **3,000 features**. 
- **Equation:** $TF-IDF(t, d) = TF(t, d) \times IDF(t)$
- This ensures that frequent but insignificant words are suppressed, and unique 'spammy' words are highlighted.

### 2. Candidate Models

#### A. Multinomial Naive Bayes (MNB)
- **Concept:** Based on Bayes' Theorem, assuming independence between features (words).
- **Why?** It's computationally efficient and handles discrete features like word counts exceptionally well.

#### B. Support Vector Machine (Linear SVM)
- **Concept:** Finds the hyper-plane that best separates Spam and Ham classes with the maximum margin.
- **Why?** High effectiveness in high-dimensional spaces (like text vectors) and robustness against over-fitting.

#### C. Logistic Regression
- **Concept:** Uses a logistic function to model a binary dependent variable.
- **Why?** Serves as an excellent baseline and provides probabilistic scores for classification.

### 3. Final Selection Logic
The project automatically selects the best model based on **Precision Score**. 
- In Spam Detection, a **False Positive** (important work email marked as spam) is much more costly than a **False Negative** (spam email reaching the inbox).
- Therefore, we prioritize the model that makes the fewest mistakes in classifying legitimate emails.
