import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split


class HybridRecommender:

    def __init__(self, data_path):
        self.df = pd.read_csv(data_path)

        self.train_df, self.test_df = train_test_split(
            self.df,
            test_size=0.2,
            random_state=42
        )

        self._prepare_matrices()

    # ---------------------------------------------------
    # PREPARE MATRICES
    # ---------------------------------------------------

    def _prepare_matrices(self):

        self.user_course_matrix = self.train_df.pivot_table(
            index="user_id",
            columns="course_id",
            values="rating"
        ).fillna(0)

        if self.user_course_matrix.empty:
            self.user_similarity_df = pd.DataFrame()
            self.course_similarity_df = pd.DataFrame()
            return

        # User similarity
        user_similarity = cosine_similarity(self.user_course_matrix)

        self.user_similarity_df = pd.DataFrame(
            user_similarity,
            index=self.user_course_matrix.index,
            columns=self.user_course_matrix.index
        )

        # Course features (content-based)
        course_features = pd.get_dummies(
            self.train_df[["course_id", "course_name", "difficulty_level"]],
            columns=["course_name", "difficulty_level"]
        ).groupby("course_id").max()

        if not course_features.empty:
            course_similarity = cosine_similarity(course_features)

            self.course_similarity_df = pd.DataFrame(
                course_similarity,
                index=course_features.index,
                columns=course_features.index
            )
        else:
            self.course_similarity_df = pd.DataFrame()

        # Course ID → Name mapping
        self.course_names = (
            self.df[["course_id", "course_name"]]
            .drop_duplicates()
            .set_index("course_id")["course_name"]
        )

    # ---------------------------------------------------
    # RECOMMEND
    # ---------------------------------------------------

    def recommend(self, user_id, top_n=3, alpha=0.6):

        if user_id not in self.user_course_matrix.index:
            return self._popular_courses(top_n)

        similar_users = self.user_similarity_df.loc[user_id].drop(user_id)

        if similar_users.sum() == 0:
            return self._popular_courses(top_n)

        user_matrix = self.user_course_matrix.values

        sim_vector = similar_users.reindex(
            self.user_course_matrix.index
        ).fillna(0).values

        # Collaborative filtering score
        collab_scores_values = user_matrix.T @ sim_vector

        collab_scores = pd.Series(
            collab_scores_values,
            index=self.user_course_matrix.columns
        )

        # Remove already taken courses
        user_courses = self.user_course_matrix.loc[user_id]
        taken_courses = user_courses[user_courses > 0].index

        # Content-based score
        content_scores = pd.Series(
            0,
            index=self.user_course_matrix.columns,
            dtype=float
        )

        if not self.course_similarity_df.empty:
            for course in taken_courses:
                if course in self.course_similarity_df.columns:
                    content_scores += self.course_similarity_df[course]

        # Hybrid score
        final_scores = alpha * collab_scores + (1 - alpha) * content_scores
        final_scores = final_scores.drop(taken_courses, errors="ignore")

        top_courses = final_scores.sort_values(
            ascending=False
        ).head(top_n)

        return self._format_output(top_courses)

    # ---------------------------------------------------
    # FORMAT OUTPUT
    # ---------------------------------------------------

    def _format_output(self, scores):

        if scores.empty:
            return pd.DataFrame()

        max_score = scores.max()
        if max_score == 0:
            max_score = 1

        results = []

        for course_id, score in scores.items():
            results.append({
                "course_id": course_id,   # Keep ID for evaluation
                "Course Name": self.course_names.get(course_id, course_id),
                "Confidence (%)": round((score / max_score) * 100, 2),
                "Explanation": "Hybrid Recommendation"
            })

        return pd.DataFrame(results)

    # ---------------------------------------------------
    # POPULAR FALLBACK
    # ---------------------------------------------------

    def _popular_courses(self, top_n):

        popular = (
            self.train_df.groupby("course_id")["rating"]
            .mean()
            .sort_values(ascending=False)
            .head(top_n)
        )

        results = []

        for course_id in popular.index:
            results.append({
                "course_id": course_id,
                "Course Name": self.course_names.get(course_id, course_id),
                "Confidence (%)": 100,
                "Explanation": "Popular among learners"
            })

        return pd.DataFrame(results)

    # ---------------------------------------------------
    # EVALUATE (SAFE VERSION)
    # ---------------------------------------------------

    def evaluate(self, k=3):

        total_precision = 0
        total_recall = 0
        num_users = 0

        for user_id in self.user_course_matrix.index:

            actual_test = self.test_df[
                self.test_df["user_id"] == user_id
            ]

            actual_course_ids = set(actual_test["course_id"])

            if not actual_course_ids:
                continue

            recommended_df = self.recommend(user_id, top_n=k)

            if recommended_df.empty:
                continue

            # Directly use course_id column (no reverse mapping needed)
            recommended_ids = set(recommended_df["course_id"].tolist())

            true_positives = len(actual_course_ids & recommended_ids)

            precision = true_positives / k
            recall = true_positives / len(actual_course_ids)

            total_precision += precision
            total_recall += recall
            num_users += 1

        if num_users == 0:
            return 0, 0

        return (
            round(total_precision / num_users, 3),
            round(total_recall / num_users, 3)
        )
