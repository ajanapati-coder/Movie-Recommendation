#!/usr/bin/env python3
"""
Standalone script to train movie recommendation models.
This script can be run independently to train and save models.
"""

import sys
import logging
from pathlib import Path

# Add the project root to Python path
sys.path.append(str(Path(__file__).parent))

from app.services.recommendation_service import RecommendationService
from config import MODELS_DIR

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def main():
    """Main function to train models."""
    logger.info("🎬 Starting model training process...")
    
    try:
        # Create recommendation service
        service = RecommendationService()
        
        # Initialize service (this will download data and train models)
        logger.info("📥 Downloading and processing data...")
        success = service.initialize_service(force_retrain=True)
        
        if success:
            logger.info("✅ Models trained and saved successfully!")
            
            # Get model info
            model_info = service.get_model_info()
            logger.info(f"📊 Model type: {model_info['model_type']}")
            logger.info(f"🔧 Algorithm: {model_info['algorithm']}")
            
            # Get data summary
            data_summary = service.get_data_summary()
            logger.info(f"📈 Dataset summary:")
            logger.info(f"   - Total movies: {data_summary['total_movies']}")
            logger.info(f"   - Total ratings: {data_summary['total_ratings']}")
            logger.info(f"   - Total users: {data_summary['total_users']}")
            logger.info(f"   - Average rating: {data_summary['average_rating']}")
            logger.info(f"   - Sparsity: {data_summary['sparsity']}")
            
            # Test a simple recommendation
            try:
                test_user_id = data_summary['total_users'] // 2  # Use middle user
                recommendations = service.get_user_recommendations(
                    user_id=test_user_id,
                    num_recommendations=3,
                    algorithm="hybrid"
                )
                logger.info(f"🧪 Test recommendation for user {test_user_id}:")
                for rec in recommendations.recommendations[:3]:
                    logger.info(f"   - {rec.title} (Score: {rec.similarity_score:.3f})")
            except Exception as e:
                logger.warning(f"Test recommendation failed: {e}")
            
            logger.info(f"💾 Models saved to: {MODELS_DIR}")
            logger.info("🚀 Ready to start the API server!")
            
        else:
            logger.error("❌ Failed to train models")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"❌ Error during training: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
