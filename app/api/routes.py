from fastapi import APIRouter, HTTPException, Depends, Query
from typing import List, Optional
import logging

from app.models.schemas import (
    UserRecommendationRequest, UserRecommendationResponse,
    MovieRecommendationRequest, MovieSimilarityResponse,
    MovieSearchRequest, MovieSearchResponse,
    UserProfileResponse, ModelInfoResponse, HealthResponse
)
from app.services.recommendation_service import RecommendationService
from config import API_VERSION

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix=f"/api/v{API_VERSION.split('.')[0]}", tags=["recommendations"])

# Dependency to get recommendation service
def get_recommendation_service():
    """Dependency to get the recommendation service instance."""
    return RecommendationService()

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(),
        version=API_VERSION,
        models_loaded=False  # Will be updated when service is initialized
    )

@router.post("/recommendations/user", response_model=UserRecommendationResponse)
async def get_user_recommendations(
    request: UserRecommendationRequest,
    service: RecommendationService = Depends(get_recommendation_service)
):
    """Get movie recommendations for a specific user."""
    try:
        # Initialize service if needed
        if not service.is_healthy():
            service.initialize_service()
        
        recommendations = service.get_user_recommendations(
            user_id=request.user_id,
            num_recommendations=request.num_recommendations,
            algorithm=request.algorithm
        )
        
        return recommendations
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting user recommendations: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/recommendations/movie", response_model=MovieSimilarityResponse)
async def get_similar_movies(
    request: MovieRecommendationRequest,
    service: RecommendationService = Depends(get_recommendation_service)
):
    """Get movies similar to a specific movie."""
    try:
        # Initialize service if needed
        if not service.is_healthy():
            service.initialize_service()
        
        similar_movies = service.get_similar_movies(
            movie_id=request.movie_id,
            num_recommendations=request.num_recommendations
        )
        
        return similar_movies
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting similar movies: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/search", response_model=MovieSearchResponse)
async def search_movies(
    request: MovieSearchRequest,
    service: RecommendationService = Depends(get_recommendation_service)
):
    """Search movies by title."""
    try:
        # Initialize service if needed
        if not service.is_healthy():
            service.initialize_service()
        
        search_results = service.search_movies(
            query=request.query,
            limit=request.limit
        )
        
        return MovieSearchResponse(
            query=request.query,
            results=search_results,
            total_results=len(search_results)
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error searching movies: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/users/{user_id}/profile", response_model=UserProfileResponse)
async def get_user_profile(
    user_id: int,
    service: RecommendationService = Depends(get_recommendation_service)
):
    """Get user profile and rating statistics."""
    try:
        # Initialize service if needed
        if not service.is_healthy():
            service.initialize_service()
        
        user_profile = service.get_user_profile(user_id)
        
        return UserProfileResponse(
            user_id=user_profile['user_id'],
            total_ratings=user_profile['total_ratings'],
            average_rating=user_profile['average_rating'],
            favorite_genres=user_profile['favorite_genres'],
            rating_history=user_profile['rating_history']
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting user profile: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/models/info", response_model=ModelInfoResponse)
async def get_model_info(
    service: RecommendationService = Depends(get_recommendation_service)
):
    """Get information about the trained recommendation models."""
    try:
        # Initialize service if needed
        if not service.is_healthy():
            service.initialize_service()
        
        model_info = service.get_model_info()
        
        return ModelInfoResponse(
            model_type=model_info['model_type'],
            algorithm=model_info['algorithm'],
            accuracy=model_info['accuracy'],
            training_date=model_info['training_date'],
            parameters=model_info['parameters']
        )
        
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/data/summary")
async def get_data_summary(
    service: RecommendationService = Depends(get_recommendation_service)
):
    """Get summary statistics of the dataset."""
    try:
        # Initialize service if needed
        if not service.is_healthy():
            service.initialize_service()
        
        data_summary = service.get_data_summary()
        return data_summary
        
    except Exception as e:
        logger.error(f"Error getting data summary: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/models/retrain")
async def retrain_models(
    service: RecommendationService = Depends(get_recommendation_service)
):
    """Retrain the recommendation models."""
    try:
        success = service.initialize_service(force_retrain=True)
        
        if success:
            return {"message": "Models retrained successfully"}
        else:
            raise HTTPException(status_code=500, detail="Failed to retrain models")
        
    except Exception as e:
        logger.error(f"Error retraining models: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/movies/popular")
async def get_popular_movies(
    limit: int = Query(10, ge=1, le=50, description="Number of popular movies to return"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    """Get popular movies based on rating counts and average ratings."""
    try:
        # Initialize service if needed
        if not service.is_healthy():
            service.initialize_service()
        
        # Get movies with high rating counts and good average ratings
        popular_movies = service.ratings_df.groupby('movieId').agg({
            'rating': ['count', 'mean']
        }).reset_index()
        
        popular_movies.columns = ['movieId', 'rating_count', 'rating_mean']
        
        # Filter movies with minimum ratings and sort by popularity score
        popular_movies = popular_movies[popular_movies['rating_count'] >= 10]
        popular_movies['popularity_score'] = (
            popular_movies['rating_count'] * popular_movies['rating_mean']
        )
        
        popular_movies = popular_movies.sort_values('popularity_score', ascending=False)
        
        # Get movie details
        results = []
        for _, movie in popular_movies.head(limit).iterrows():
            movie_info = service.movies_df[service.movies_df['movieId'] == movie['movieId']].iloc[0]
            results.append({
                'movieId': int(movie['movieId']),
                'title': movie_info['title'],
                'genres': movie_info['genres'],
                'rating_count': int(movie['rating_count']),
                'average_rating': round(float(movie['rating_mean']), 2),
                'popularity_score': round(float(movie['popularity_score']), 2)
            })
        
        return {
            'popular_movies': results,
            'total_results': len(results)
        }
        
    except Exception as e:
        logger.error(f"Error getting popular movies: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/genres/stats")
async def get_genre_statistics(
    service: RecommendationService = Depends(get_recommendation_service)
):
    """Get statistics about movie genres."""
    try:
        # Initialize service if needed
        if not service.is_healthy():
            service.initialize_service()
        
        # Get genre statistics
        genre_stats = {}
        for genres in service.movies_df['genres_list']:
            for genre in genres:
                if genre not in genre_stats:
                    genre_stats[genre] = {'count': 0, 'total_rating': 0, 'rating_count': 0}
                genre_stats[genre]['count'] += 1
        
        # Add rating statistics for each genre
        for _, rating in service.ratings_df.iterrows():
            movie_genres = service.movies_df[
                service.movies_df['movieId'] == rating['movieId']
            ]['genres_list'].iloc[0]
            
            for genre in movie_genres:
                if genre in genre_stats:
                    genre_stats[genre]['total_rating'] += rating['rating']
                    genre_stats[genre]['rating_count'] += 1
        
        # Calculate averages and format results
        results = []
        for genre, stats in genre_stats.items():
            avg_rating = (stats['total_rating'] / stats['rating_count'] 
                         if stats['rating_count'] > 0 else 0)
            
            results.append({
                'genre': genre,
                'movie_count': stats['count'],
                'rating_count': stats['rating_count'],
                'average_rating': round(avg_rating, 2)
            })
        
        # Sort by movie count
        results.sort(key=lambda x: x['movie_count'], reverse=True)
        
        return {
            'genre_statistics': results,
            'total_genres': len(results)
        }
        
    except Exception as e:
        logger.error(f"Error getting genre statistics: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

# Import datetime for health check
from datetime import datetime
