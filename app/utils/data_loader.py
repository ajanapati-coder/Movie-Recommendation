import pandas as pd
import numpy as np
import requests
import os
from pathlib import Path
from typing import Tuple, Optional
import logging
from config import DATA_DIR, MOVIES_CSV_URL, RATINGS_CSV_URL

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MovieDataLoader:
    """Handles loading and preprocessing of movie and rating data."""
    
    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = data_dir
        self.movies_df = None
        self.ratings_df = None
        self.movies_processed = False
        self.ratings_processed = False
    
    def download_data(self, force_download: bool = False) -> bool:
        """Download movie and rating data from URLs."""
        try:
            # Download movies data
            movies_path = self.data_dir / "movies.csv"
            if not movies_path.exists() or force_download:
                logger.info("Downloading movies data...")
                response = requests.get(MOVIES_CSV_URL)
                response.raise_for_status()
                with open(movies_path, 'w', encoding='utf-8') as f:
                    f.write(response.text)
                logger.info("Movies data downloaded successfully")
            
            # Download ratings data
            ratings_path = self.data_dir / "ratings.csv"
            if not ratings_path.exists() or force_download:
                logger.info("Downloading ratings data...")
                response = requests.get(RATINGS_CSV_URL)
                response.raise_for_status()
                with open(ratings_path, 'w', encoding='utf-8') as f:
                    f.write(response.text)
                logger.info("Ratings data downloaded successfully")
            
            return True
            
        except Exception as e:
            logger.error(f"Error downloading data: {e}")
            return False
    
    def load_data(self) -> bool:
        """Load data from CSV files."""
        try:
            movies_path = self.data_dir / "movies.csv"
            ratings_path = self.data_dir / "ratings.csv"
            
            if not movies_path.exists() or not ratings_path.exists():
                logger.error("Data files not found. Please download data first.")
                return False
            
            # Load movies data
            self.movies_df = pd.read_csv(movies_path)
            logger.info(f"Loaded {len(self.movies_df)} movies")
            
            # Load ratings data
            self.ratings_df = pd.read_csv(ratings_path)
            logger.info(f"Loaded {len(self.ratings_df)} ratings")
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return False
    
    def preprocess_movies(self) -> pd.DataFrame:
        """Preprocess movies data."""
        if self.movies_df is None:
            raise ValueError("Movies data not loaded. Call load_data() first.")
        
        # Clean movie titles
        self.movies_df['title_clean'] = self.movies_df['title'].str.replace(r'\(\d{4}\)', '', regex=True).str.strip()
        
        # Extract year from title
        self.movies_df['year'] = self.movies_df['title'].str.extract(r'\((\d{4})\)').astype(float)
        
        # Process genres
        self.movies_df['genres_list'] = self.movies_df['genres'].str.split('|')
        
        # Create genre dummy variables
        all_genres = set()
        for genres in self.movies_df['genres_list']:
            all_genres.update(genres)
        
        for genre in all_genres:
            self.movies_df[f'genre_{genre}'] = self.movies_df['genres'].str.contains(genre).astype(int)
        
        self.movies_processed = True
        logger.info("Movies data preprocessed successfully")
        return self.movies_df
    
    def preprocess_ratings(self) -> pd.DataFrame:
        """Preprocess ratings data."""
        if self.ratings_df is None:
            raise ValueError("Ratings data not loaded. Call load_data() first.")
        
        # Convert timestamp to datetime
        self.ratings_df['timestamp'] = pd.to_datetime(self.ratings_df['timestamp'], unit='s')
        
        # Add date features
        self.ratings_df['year'] = self.ratings_df['timestamp'].dt.year
        self.ratings_df['month'] = self.ratings_df['timestamp'].dt.month
        self.ratings_df['day_of_week'] = self.ratings_df['timestamp'].dt.dayofweek
        
        # Calculate user statistics
        user_stats = self.ratings_df.groupby('userId').agg({
            'rating': ['count', 'mean', 'std']
        }).round(3)
        user_stats.columns = ['rating_count', 'rating_mean', 'rating_std']
        user_stats = user_stats.reset_index()
        
        # Merge user stats back to ratings
        self.ratings_df = self.ratings_df.merge(user_stats, on='userId', how='left')
        
        # Calculate movie statistics
        movie_stats = self.ratings_df.groupby('movieId').agg({
            'rating': ['count', 'mean', 'std']
        }).round(3)
        movie_stats.columns = ['rating_count', 'rating_mean', 'rating_std']
        movie_stats = movie_stats.reset_index()
        
        # Merge movie stats back to ratings
        self.ratings_df = self.ratings_df.merge(movie_stats, on='movieId', how='left')
        
        self.ratings_processed = True
        logger.info("Ratings data preprocessed successfully")
        return self.ratings_df
    
    def get_user_movie_matrix(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Create user-movie rating matrix for collaborative filtering."""
        if not self.ratings_processed:
            raise ValueError("Ratings data not preprocessed. Call preprocess_ratings() first.")
        
        # Create pivot table
        rating_matrix = self.ratings_df.pivot_table(
            index='userId', 
            columns='movieId', 
            values='rating',
            fill_value=0
        )
        
        # Get user and movie features
        user_features = self.ratings_df.groupby('userId').agg({
            'rating_count': 'first',
            'rating_mean': 'first',
            'rating_std': 'first'
        })
        
        movie_features = self.ratings_df.groupby('movieId').agg({
            'rating_count': 'first',
            'rating_mean': 'first',
            'rating_std': 'first'
        })
        
        return rating_matrix, user_features, movie_features
    
    def get_movie_features(self) -> pd.DataFrame:
        """Get movie features for content-based filtering."""
        if not self.movies_processed:
            raise ValueError("Movies data not preprocessed. Call preprocess_movies() first.")
        
        # Select genre columns
        genre_cols = [col for col in self.movies_df.columns if col.startswith('genre_')]
        
        # Create feature matrix
        movie_features = self.movies_df[['movieId'] + genre_cols].copy()
        movie_features = movie_features.set_index('movieId')
        
        return movie_features
    
    def get_data_summary(self) -> dict:
        """Get summary statistics of the data."""
        if self.movies_df is None or self.ratings_df is None:
            return {"error": "Data not loaded"}
        
        summary = {
            "total_movies": len(self.movies_df),
            "total_ratings": len(self.ratings_df),
            "total_users": self.ratings_df['userId'].nunique(),
            "rating_range": (self.ratings_df['rating'].min(), self.ratings_df['rating'].max()),
            "average_rating": round(self.ratings_df['rating'].mean(), 3),
            "sparsity": round(1 - len(self.ratings_df) / (len(self.movies_df) * self.ratings_df['userId'].nunique()), 3),
            "genres": list(set([genre for genres in self.movies_df['genres_list'] for genre in genres]))
        }
        
        return summary
    
    def save_processed_data(self) -> bool:
        """Save processed data to parquet files for faster loading."""
        try:
            if self.movies_processed:
                self.movies_df.to_parquet(self.data_dir / "movies_processed.parquet")
                logger.info("Processed movies data saved")
            
            if self.ratings_processed:
                self.ratings_df.to_parquet(self.data_dir / "ratings_processed.parquet")
                logger.info("Processed ratings data saved")
            
            return True
            
        except Exception as e:
            logger.error(f"Error saving processed data: {e}")
            return False
    
    def load_processed_data(self) -> bool:
        """Load previously processed data from parquet files."""
        try:
            movies_parquet = self.data_dir / "movies_processed.parquet"
            ratings_parquet = self.data_dir / "ratings_processed.parquet"
            
            if movies_parquet.exists():
                self.movies_df = pd.read_parquet(movies_parquet)
                self.movies_processed = True
                logger.info("Processed movies data loaded from parquet")
            
            if ratings_parquet.exists():
                self.ratings_df = pd.read_parquet(ratings_parquet)
                self.ratings_processed = True
                logger.info("Processed ratings data loaded from parquet")
            
            return self.movies_processed and self.ratings_processed
            
        except Exception as e:
            logger.error(f"Error loading processed data: {e}")
            return False
