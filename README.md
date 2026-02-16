# Team-Q
Hybrid Course Recommendation System built using Machine Learning. Combines Collaborative Filtering and Content-Based Filtering with Cosine Similarity to generate personalized course recommendations. Includes real-time evaluation using Precision@K and Recall@K with a Streamlit interactive UI.

# 🎓 Personalized Learning Course Recommendation System

A Hybrid Machine Learning Recommendation Engine that suggests personalized courses to learners by combining **Collaborative Filtering** and **Content-Based Filtering**.

Built with Python, Scikit-learn, and Streamlit.

## 🚀 Project Overview

Modern e-learning platforms host thousands of courses across domains. Learners often struggle to identify the most relevant courses based on their interests, past learning behavior, and skill level.

This project solves that problem using a **Hybrid Recommendation System** that:

- Understands user rating behavior
- Analyzes course features
- Combines both approaches intelligently
- Provides Top-N personalized recommendations
- Evaluates performance using Precision@K and Recall@K
  
## 🧠 Recommendation Approach

This system combines two powerful recommendation techniques:

### 1️⃣ Collaborative Filtering
- Based on user-user similarity
- Uses rating patterns
- Cosine similarity for similarity computation

### 2️⃣ Content-Based Filtering
- Based on course attributes
- Uses:
  - Course Name
  - Difficulty Level
- One-hot encoding for feature representation

### 3️⃣ Hybrid Model

Final Score Formula:
Final Score = alpha × Collaborative Score + (1 - alpha) × Content Score
- `alpha` is dynamically adjustable
- Balances personalization and similarity

## ⚙️ System Architecture

User → Streamlit UI → HybridRecommender Model →  
Cosine Similarity Engine → Top 3 Recommendations

Includes:
- Cold-start fallback (popular courses)
- Real-time evaluation module

## 📊 Dataset

File: `course.csv`

Contains:

- user_id
- course_id
- course_name
- difficulty_level
- rating

Rating Scale: 1–5

## 📈 Model Evaluation

The system evaluates performance using:

- Precision@3
- Recall@3

These metrics measure:
- How relevant recommendations are
- How well the system captures user interests

## 🖥️ Application Features

- Interactive User Selection
- Alpha slider for hybrid tuning
- Top 3 personalized recommendations
- Confidence score (%) display
- Model evaluation button
- Clean and simple Streamlit interface

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit

## 📂 Project Structure

│── app.py              # Streamlit UI
│── model.py            # HybridRecommender class
│── course.csv          # Dataset
│── requirements.txt    # Dependencies

## ▶️ How to Run the Project

### 1️⃣ Install Dependencies

pip install -r requirements.txt

### 2️⃣ Run Application

streamlit run app.py

## 🔮 Future Improvements

- NLP-based course description similarity
- Deep learning embeddings
- Cloud deployment (AWS/GCP)
- Real-time feedback learning
- Larger real-world dataset integration

## 🎯 Key Highlights

- Hybrid ML architecture
- Cosine similarity implementation
- Train-test split evaluation
- Precision & Recall measurement
- Modular and scalable code design
- Industry-relevant recommender system

## 👩‍💻 Author

Harika Satti  
Machine Learning Enthusiast | Data Science Learner  

## 🏁 Conclusion

This project demonstrates a complete end-to-end implementation of a Hybrid Recommendation System, combining machine learning concepts, evaluation metrics, and interactive deployment.

It reflects strong understanding of:
- Recommender Systems
- Similarity-based ML models
- Evaluation techniques
- Real-world ML application development

