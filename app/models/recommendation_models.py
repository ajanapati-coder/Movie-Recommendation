import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import logging
from config import MODELS_DIR, N_FACTORS, REGULARIZATION, LEARNING_RATE, EPOCHS

logger = logging.getLogger(__name__)

class CollaborativeFilteringModel:
    """Collaborative filtering using matrix factorization."""
    
    def __init__(self, n_factors: int = N_FACTORS, regularization: float = REGULARIZATION):
        self.n_factors = n_factors
        self.regularization = regularization
        self.user_factors = None
        self.movie_factors = None
        self.user_biases = None
        self.movie_biases = None
        self.global_bias = None
        self.user_ids = None
        self.movie_ids = None
        self.scaler = StandardScaler()
        
    def fit(self, rating_matrix: pd.DataFrame) -> None:
        """Train the collaborative filtering model."""
        logger.info(f"Training collaborative filtering model with {self.n_factors} factors...")
        
        # Store user and movie IDs
        self.user_ids = rating_matrix.index.tolist()
        self.movie_ids = rating_matrix.columns.tolist()
        
        # Convert to numpy array and handle missing values
        R = rating_matrix.fillna(0).values
        n_users, n_movies = R.shape
        
        # Initialize factors randomly
        self.user_factors = np.random.normal(0, 0.1, (n_users, self.n_factors))
        self.movie_factors = np.random.normal(0, 0.1, (n_movies, self.n_factors))
        
        # Initialize biases
        self.user_biases = np.zeros(n_users)
        self.movie_biases = np.zeros(n_movies)
        self.global_bias = np.mean(R[R > 0]) if np.any(R > 0) else 0
        
        # Gradient descent optimization
        for epoch in range(EPOCHS):
            for i in range(n_users):
                for j in range(n_movies):
                    if R[i, j] > 0:  # Only for observed ratings
                        # Prediction
                        pred = (self.global_bias + 
                               self.user_biases[i] + 
                               self.movie_biases[j] + 
                               np.dot(self.user_factors[i], self.movie_factors[j]))
                        
                        # Error
                        error = R[i, j] - pred
                        
                        # Update factors
                        self.user_factors[i] += LEARNING_RATE * (error * self.movie_factors[j] - 
                                                               self.regularization * self.user_factors[i])
                        self.movie_factors[j] += LEARNING_RATE * (error * self.user_factors[i] - 
                                                                self.regularization * self.movie_factors[j])
                        
                        # Update biases
                        self.user_biases[i] += LEARNING_RATE * (error - self.regularization * self.user_biases[i])
                        self.movie_biases[j] += LEARNING_RATE * (error - self.regularization * self.movie_biases[j])
            
            if epoch % 5 == 0:
                mse = self._calculate_mse(R)
                logger.info(f"Epoch {epoch}, MSE: {mse:.4f}")
        
        logger.info("Collaborative filtering model training completed")
    
    def _calculate_mse(self, R: np.ndarray) -> float:
        """Calculate mean squared error."""
        mse = 0
        count = 0
        for i in range(R.shape[0]):
            for j in range(R.shape[1]):
                if R[i, j] > 0:
                    pred = self.predict_rating(i, j)
                    mse += (R[i, j] - pred) ** 2
                    count += 1
        return mse / count if count > 0 else 0
    
    def predict_rating(self, user_idx: int, movie_idx: int) -> float:
        """Predict rating for a user-movie pair."""
        if (self.user_factors is None or self.movie_factors is None or
            user_idx >= len(self.user_factors) or movie_idx >= len(self.movie_factors)):
            return self.global_bias
        
        pred = (self.global_bias + 
               self.user_biases[user_idx] + 
               self.movie_biases[movie_idx] + 
               np.dot(self.user_factors[user_idx], self.movie_factors[movie_idx]))
        
        return np.clip(pred, 0.5, 5.0)
    
    def get_user_recommendations(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Get top movie recommendations for a user."""
        if user_id not in self.user_ids:
            return []
        
        user_idx = self.user_ids.index(user_id)
        predictions = []
        
        for movie_id in self.movie_ids:
            movie_idx = self.movie_ids.index(movie_id)
            pred_rating = self.predict_rating(user_idx, movie_idx)
            predictions.append((movie_id, pred_rating))
        
        # Sort by predicted rating and return top N
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]
    
    def save_model(self, filepath: Path) -> None:
        """Save the trained model."""
        model_data = {
            'user_factors': self.user_factors,
            'movie_factors': self.movie_factors,
            'user_biases': self.user_biases,
            'movie_biases': self.movie_biases,
            'global_bias': self.global_bias,
            'user_ids': self.user_ids,
            'movie_ids': self.movie_ids,
            'n_factors': self.n_factors,
            'regularization': self.regularization
        }
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: Path) -> None:
        """Load a trained model."""
        model_data = joblib.load(filepath)
        self.user_factors = model_data['user_factors']
        self.movie_factors = model_data['movie_factors']
        self.user_biases = model_data['user_biases']
        self.movie_biases = model_data['movie_biases']
        self.global_bias = model_data['global_bias']
        self.user_ids = model_data['user_ids']
        self.movie_ids = model_data['movie_ids']
        self.n_factors = model_data['n_factors']
        self.regularization = model_data['regularization']
        logger.info(f"Model loaded from {filepath}")

class ContentBasedModel:
    """Content-based filtering using movie features."""
    
    def __init__(self):
        self.movie_features = None
        self.movie_similarity_matrix = None
        self.movie_ids = None
        
    def fit(self, movie_features: pd.DataFrame) -> None:
        """Train the content-based model."""
        logger.info("Training content-based filtering model...")
        
        self.movie_features = movie_features
        self.movie_ids = movie_features.index.tolist()
        
        # Calculate cosine similarity between movies
        self.movie_similarity_matrix = cosine_similarity(movie_features.values)
        
        logger.info("Content-based filtering model training completed")
    
    def get_similar_movies(self, movie_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Get movies similar to a given movie."""
        if movie_id not in self.movie_ids:
            return []
        
        movie_idx = self.movie_ids.index(movie_id)
        similarities = self.movie_similarity_matrix[movie_idx]
        
        # Create list of (movie_id, similarity) pairs
        movie_similarities = [(self.movie_ids[i], similarities[i]) for i in range(len(self.movie_ids))]
        
        # Sort by similarity and return top N (excluding the movie itself)
        movie_similarities.sort(key=lambda x: x[1], reverse=True)
        return [item for item in movie_similarities if item[0] != movie_id][:n_recommendations]
    
    def get_user_recommendations(self, user_ratings: Dict[int, float], n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Get content-based recommendations based on user's rated movies."""
        if not user_ratings:
            return []
        
        # Calculate user profile based on rated movies
        user_profile = np.zeros(self.movie_features.shape[1])
        total_weight = 0
        
        for movie_id, rating in user_ratings.items():
            if movie_id in self.movie_ids:
                movie_idx = self.movie_ids.index(movie_id)
                user_profile += rating * self.movie_features.iloc[movie_idx].values
                total_weight += rating
        
        if total_weight == 0:
            return []
        
        user_profile /= total_weight
        
        # Calculate similarity between user profile and all movies
        similarities = cosine_similarity([user_profile], self.movie_features.values)[0]
        
        # Create list of (movie_id, similarity) pairs
        movie_similarities = [(self.movie_ids[i], similarities[i]) for i in range(len(self.movie_ids))]
        
        # Sort by similarity and return top N
        movie_similarities.sort(key=lambda x: x[1], reverse=True)
        return movie_similarities[:n_recommendations]
    
    def save_model(self, filepath: Path) -> None:
        """Save the trained model."""
        model_data = {
            'movie_features': self.movie_features,
            'movie_similarity_matrix': self.movie_similarity_matrix,
            'movie_ids': self.movie_ids
        }
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: Path) -> None:
        """Load a trained model."""
        model_data = joblib.load(filepath)
        self.movie_features = model_data['movie_features']
        self.movie_similarity_matrix = model_data['movie_similarity_matrix']
        self.movie_ids = model_data['movie_ids']
        logger.info(f"Model loaded from {filepath}")

class HybridModel:
    """Hybrid recommendation model combining collaborative and content-based filtering."""
    
    def __init__(self, collaborative_weight: float = 0.7):
        self.collaborative_model = CollaborativeFilteringModel()
        self.content_model = ContentBasedModel()
        self.collaborative_weight = collaborative_weight
        self.content_weight = 1 - collaborative_weight
        
    def fit(self, rating_matrix: pd.DataFrame, movie_features: pd.DataFrame) -> None:
        """Train both models."""
        logger.info("Training hybrid recommendation model...")
        
        # Train collaborative filtering model
        self.collaborative_model.fit(rating_matrix)
        
        # Train content-based model
        self.content_model.fit(movie_features)
        
        logger.info("Hybrid model training completed")
    
    def get_user_recommendations(self, user_id: int, user_ratings: Dict[int, float], 
                                n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Get hybrid recommendations for a user."""
        # Get collaborative filtering recommendations
        cf_recommendations = dict(self.collaborative_model.get_user_recommendations(user_id, n_recommendations * 2))
        
        # Get content-based recommendations
        cb_recommendations = dict(self.content_model.get_user_recommendations(user_ratings, n_recommendations * 2))
        
        # Combine recommendations
        combined_scores = {}
        
        # Add collaborative filtering scores
        for movie_id, score in cf_recommendations.items():
            combined_scores[movie_id] = self.collaborative_weight * score
        
        # Add content-based scores
        for movie_id, score in cb_recommendations.items():
            if movie_id in combined_scores:
                combined_scores[movie_id] += self.content_weight * score
            else:
                combined_scores[movie_id] = self.content_weight * score
        
        # Sort by combined score and return top N
        sorted_recommendations = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_recommendations[:n_recommendations]
    
    def save_models(self, base_filepath: Path) -> None:
        """Save both models."""
        cf_path = base_filepath.parent / f"{base_filepath.stem}_collaborative.pkl"
        cb_path = base_filepath.parent / f"{base_filepath.stem}_content.pkl"
        
        self.collaborative_model.save_model(cf_path)
        self.content_model.save_model(cb_path)
        
        logger.info(f"Hybrid models saved to {base_filepath.parent}")
    
    def load_models(self, base_filepath: Path) -> None:
        """Load both models."""
        cf_path = base_filepath.parent / f"{base_filepath.stem}_collaborative.pkl"
        cb_path = base_filepath.parent / f"{base_filepath.stem}_content.pkl"
        
        self.collaborative_model.load_model(cf_path)
        self.content_model.load_model(cb_path)
        
        logger.info(f"Hybrid models loaded from {base_filepath.parent}")
