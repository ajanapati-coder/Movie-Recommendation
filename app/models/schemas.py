from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class MovieBase(BaseModel):
    title: str = Field(..., description="Movie title")
    genres: str = Field(..., description="Movie genres (pipe-separated)")
    movie_id: int = Field(..., alias="movieId", description="Movie ID")

class Movie(MovieBase):
    class Config:
        populate_by_name = True

class RatingBase(BaseModel):
    user_id: int = Field(..., alias="userId", description="User ID")
    movie_id: int = Field(..., alias="movieId", description="Movie ID")
    rating: float = Field(..., ge=0.5, le=5.0, description="Rating (0.5 to 5.0)")
    timestamp: Optional[int] = Field(None, description="Rating timestamp")

class Rating(RatingBase):
    class Config:
        populate_by_name = True

class UserRecommendationRequest(BaseModel):
    user_id: int = Field(..., description="User ID to get recommendations for")
    num_recommendations: int = Field(10, ge=1, le=50, description="Number of recommendations to return")
    algorithm: str = Field("hybrid", description="Recommendation algorithm: 'collaborative', 'content', or 'hybrid'")

class MovieRecommendationRequest(BaseModel):
    movie_id: int = Field(..., description="Movie ID to get similar movies for")
    num_recommendations: int = Field(10, ge=1, le=50, description="Number of similar movies to return")

class RecommendationResponse(BaseModel):
    movie_id: int = Field(..., description="Movie ID")
    title: str = Field(..., description="Movie title")
    genres: str = Field(..., description="Movie genres")
    similarity_score: float = Field(..., description="Similarity score (0-1)")
    predicted_rating: Optional[float] = Field(None, description="Predicted rating for user")

class UserRecommendationResponse(BaseModel):
    user_id: int = Field(..., description="User ID")
    recommendations: List[RecommendationResponse] = Field(..., description="List of movie recommendations")
    algorithm_used: str = Field(..., description="Algorithm used for recommendations")
    total_recommendations: int = Field(..., description="Total number of recommendations")

class MovieSimilarityResponse(BaseModel):
    movie_id: int = Field(..., description="Source movie ID")
    movie_title: str = Field(..., description="Source movie title")
    similar_movies: List[RecommendationResponse] = Field(..., description="List of similar movies")

class MovieSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query for movie titles")
    limit: int = Field(10, ge=1, le=50, description="Maximum number of results")

class MovieSearchResponse(BaseModel):
    query: str = Field(..., description="Search query used")
    results: List[Movie] = Field(..., description="Search results")
    total_results: int = Field(..., description="Total number of results")

class UserProfileResponse(BaseModel):
    user_id: int = Field(..., description="User ID")
    total_ratings: int = Field(..., description="Total number of ratings given")
    average_rating: float = Field(..., description="Average rating given")
    favorite_genres: List[str] = Field(..., description="User's favorite genres")
    rating_history: List[Rating] = Field(..., description="User's rating history")

class ModelInfoResponse(BaseModel):
    model_type: str = Field(..., description="Type of recommendation model")
    algorithm: str = Field(..., description="Algorithm used")
    accuracy: Optional[float] = Field(None, description="Model accuracy score")
    training_date: Optional[datetime] = Field(None, description="When the model was last trained")
    parameters: Dict[str, Any] = Field(..., description="Model parameters")

class HealthResponse(BaseModel):
    status: str = Field(..., description="API health status")
    timestamp: datetime = Field(..., description="Current timestamp")
    version: str = Field(..., description="API version")
    models_loaded: bool = Field(..., description="Whether ML models are loaded")
