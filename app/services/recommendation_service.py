import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging
from pathlib import Path
import joblib

from app.models.recommendation_models import CollaborativeFilteringModel, ContentBasedModel, HybridModel
from app.utils.data_loader import MovieDataLoader
from app.models.schemas import RecommendationResponse, UserRecommendationResponse, MovieSimilarityResponse
from config import MODELS_DIR, MAX_RECOMMENDATIONS, MIN_RATINGS_THRESHOLD

logger = logging.getLogger(__name__)

class RecommendationService:
    """Service class for movie recommendations."""
    
    def __init__(self):
        self.data_loader = MovieDataLoader()
        self.collaborative_model = None
        self.content_model = None
        self.hybrid_model = None
        self.movies_df = None
        self.ratings_df = None
        self.models_loaded = False
        
    def initialize_service(self, force_retrain: bool = False) -> bool:
        """Initialize the recommendation service with data and models."""
        try:
            logger.info("Initializing recommendation service...")
            
            # Try to load processed data first
            if not force_retrain and self.data_loader.load_processed_data():
                logger.info("Loaded processed data from parquet files")
                self.movies_df = self.data_loader.movies_df
                self.ratings_df = self.data_loader.ratings_df
            else:
                # Download and process data
                if not self.data_loader.download_data():
                    logger.error("Failed to download data")
                    return False
                
                if not self.data_loader.load_data():
                    logger.error("Failed to load data")
                    return False
                
                # Preprocess data
                self.movies_df = self.data_loader.preprocess_movies()
                self.ratings_df = self.data_loader.preprocess_ratings()
                
                # Save processed data
                self.data_loader.save_processed_data()
            
            # Try to load existing models
            if not force_retrain and self._load_existing_models():
                logger.info("Loaded existing trained models")
                self.models_loaded = True
            else:
                # Train new models
                logger.info("Training new models...")
                if self._train_models():
                    logger.info("Models trained successfully")
                    self.models_loaded = True
                else:
                    logger.error("Failed to train models")
                    return False
            
            logger.info("Recommendation service initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing service: {e}")
            return False
    
    def _load_existing_models(self) -> bool:
        """Load existing trained models."""
        try:
            model_path = MODELS_DIR / "hybrid_model.pkl"
            if model_path.exists():
                self.hybrid_model = HybridModel()
                self.hybrid_model.load_models(model_path)
                return True
            return False
        except Exception as e:
            logger.error(f"Error loading existing models: {e}")
            return False
    
    def _train_models(self) -> bool:
        """Train new recommendation models."""
        try:
            # Get data for training
            rating_matrix, user_features, movie_features = self.data_loader.get_user_movie_matrix()
            movie_features_content = self.data_loader.get_movie_features()
            
            # Train collaborative filtering model
            self.collaborative_model = CollaborativeFilteringModel()
            self.collaborative_model.fit(rating_matrix)
            
            # Train content-based model
            self.content_model = ContentBasedModel()
            self.content_model.fit(movie_features_content)
            
            # Train hybrid model
            self.hybrid_model = HybridModel()
            self.hybrid_model.fit(rating_matrix, movie_features_content)
            
            # Save models
            self._save_models()
            
            return True
            
        except Exception as e:
            logger.error(f"Error training models: {e}")
            return False
    
    def _save_models(self) -> None:
        """Save trained models."""
        try:
            # Save individual models
            self.collaborative_model.save_model(MODELS_DIR / "collaborative_model.pkl")
            self.content_model.save_model(MODELS_DIR / "content_model.pkl")
            
            # Save hybrid model
            self.hybrid_model.save_models(MODELS_DIR / "hybrid_model.pkl")
            
            logger.info("All models saved successfully")
            
        except Exception as e:
            logger.error(f"Error saving models: {e}")
    
    def get_user_recommendations(self, user_id: int, num_recommendations: int = 10, 
                                algorithm: str = "hybrid") -> UserRecommendationResponse:
        """Get movie recommendations for a user."""
        if not self.models_loaded:
            raise ValueError("Models not loaded. Please initialize the service first.")
        
        # Validate user exists
        if user_id not in self.ratings_df['userId'].values:
            raise ValueError(f"User {user_id} not found in the dataset")
        
        # Get user's rating history
        user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id]
        user_ratings_dict = dict(zip(user_ratings['movieId'], user_ratings['rating']))
        
        # Get recommendations based on algorithm
        if algorithm == "collaborative":
            recommendations = self.collaborative_model.get_user_recommendations(user_id, num_recommendations)
            algorithm_used = "collaborative"
        elif algorithm == "content":
            recommendations = self.content_model.get_user_recommendations(user_ratings_dict, num_recommendations)
            algorithm_used = "content"
        else:  # hybrid
            recommendations = self.hybrid_model.get_user_recommendations(user_id, user_ratings_dict, num_recommendations)
            algorithm_used = "hybrid"
        
        # Convert to response format
        recommendation_responses = []
        for movie_id, score in recommendations:
            movie_info = self.movies_df[self.movies_df['movieId'] == movie_id].iloc[0]
            
            # Get predicted rating for collaborative filtering
            predicted_rating = None
            if algorithm in ["collaborative", "hybrid"]:
                predicted_rating = float(score)
            
            recommendation_responses.append(RecommendationResponse(
                movie_id=int(movie_id),
                title=movie_info['title'],
                genres=movie_info['genres'],
                similarity_score=float(score),
                predicted_rating=predicted_rating
            ))
        
        return UserRecommendationResponse(
            user_id=user_id,
            recommendations=recommendation_responses,
            algorithm_used=algorithm_used,
            total_recommendations=len(recommendation_responses)
        )
    
    def get_similar_movies(self, movie_id: int, num_recommendations: int = 10) -> MovieSimilarityResponse:
        """Get movies similar to a given movie."""
        if not self.models_loaded:
            raise ValueError("Models not loaded. Please initialize the service first.")
        
        # Validate movie exists
        if movie_id not in self.movies_df['movieId'].values:
            raise ValueError(f"Movie {movie_id} not found in the dataset")
        
        # Get similar movies using content-based model
        similar_movies = self.content_model.get_similar_movies(movie_id, num_recommendations)
        
        # Convert to response format
        similar_movie_responses = []
        for similar_movie_id, similarity_score in similar_movies:
            movie_info = self.movies_df[self.movies_df['movieId'] == similar_movie_id].iloc[0]
            
            similar_movie_responses.append(RecommendationResponse(
                movie_id=int(similar_movie_id),
                title=movie_info['title'],
                genres=movie_info['genres'],
                similarity_score=float(similarity_score),
                predicted_rating=None
            ))
        
        # Get source movie info
        source_movie = self.movies_df[self.movies_df['movieId'] == movie_id].iloc[0]
        
        return MovieSimilarityResponse(
            movie_id=int(movie_id),
            movie_title=source_movie['title'],
            similar_movies=similar_movie_responses
        )
    
    def search_movies(self, query: str, limit: int = 10) -> List[Dict]:
        """Search movies by title."""
        if self.movies_df is None:
            raise ValueError("Movies data not loaded")
        
        # Simple text search (case-insensitive)
        query_lower = query.lower()
        matching_movies = self.movies_df[
            self.movies_df['title'].str.lower().str.contains(query_lower, na=False)
        ]
        
        # Sort by relevance (movies with query at the beginning get higher priority)
        def relevance_score(title):
            title_lower = title.lower()
            if title_lower.startswith(query_lower):
                return 3
            elif query_lower in title_lower:
                return 2
            else:
                return 1
        
        matching_movies['relevance_score'] = matching_movies['title'].apply(relevance_score)
        matching_movies = matching_movies.sort_values('relevance_score', ascending=False)
        
        # Convert to list of dictionaries
        results = []
        for _, movie in matching_movies.head(limit).iterrows():
            results.append({
                'movieId': int(movie['movieId']),
                'title': movie['title'],
                'genres': movie['genres'],
                'year': movie.get('year', None)
            })
        
        return results
    
    def get_user_profile(self, user_id: int) -> Dict:
        """Get user profile and statistics."""
        if self.ratings_df is None:
            raise ValueError("Ratings data not loaded")
        
        # Get user ratings
        user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id]
        
        if user_ratings.empty:
            raise ValueError(f"User {user_id} not found in the dataset")
        
        # Calculate statistics
        total_ratings = len(user_ratings)
        average_rating = user_ratings['rating'].mean()
        
        # Get favorite genres
        user_movies = self.movies_df[self.movies_df['movieId'].isin(user_ratings['movieId'])]
        genre_counts = {}
        
        for genres in user_movies['genres_list']:
            for genre in genres:
                genre_counts[genre] = genre_counts.get(genre, 0) + 1
        
        favorite_genres = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        favorite_genres = [genre for genre, count in favorite_genres]
        
        # Get rating history
        rating_history = []
        for _, rating in user_ratings.iterrows():
            movie_info = self.movies_df[self.movies_df['movieId'] == rating['movieId']].iloc[0]
            rating_history.append({
                'movieId': int(rating['movieId']),
                'title': movie_info['title'],
                'rating': float(rating['rating']),
                'timestamp': rating['timestamp'].isoformat() if pd.notna(rating['timestamp']) else None
            })
        
        return {
            'user_id': user_id,
            'total_ratings': total_ratings,
            'average_rating': round(average_rating, 3),
            'favorite_genres': favorite_genres,
            'rating_history': rating_history
        }
    
    def get_model_info(self) -> Dict:
        """Get information about the trained models."""
        if not self.models_loaded:
            return {
                'model_type': 'none',
                'algorithm': 'none',
                'accuracy': None,
                'training_date': None,
                'parameters': {}
            }
        
        # Get model parameters
        cf_params = {
            'n_factors': self.collaborative_model.n_factors,
            'regularization': self.collaborative_model.regularization,
            'learning_rate': LEARNING_RATE,
            'epochs': EPOCHS
        }
        
        cb_params = {
            'similarity_metric': 'cosine_similarity',
            'feature_type': 'genre_dummy_variables'
        }
        
        hybrid_params = {
            'collaborative_weight': self.hybrid_model.collaborative_weight,
            'content_weight': self.hybrid_model.content_weight
        }
        
        return {
            'model_type': 'hybrid',
            'algorithm': 'collaborative + content-based',
            'accuracy': None,  # Would need test set to calculate
            'training_date': None,  # Could add timestamp during training
            'parameters': {
                'collaborative_filtering': cf_params,
                'content_based': cb_params,
                'hybrid': hybrid_params
            }
        }
    
    def get_data_summary(self) -> Dict:
        """Get summary statistics of the dataset."""
        return self.data_loader.get_data_summary()
    
    def is_healthy(self) -> bool:
        """Check if the service is healthy."""
        return (
            self.models_loaded and 
            self.movies_df is not None and 
            self.ratings_df is not None
        )
