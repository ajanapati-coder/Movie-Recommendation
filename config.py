import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).resolve().parent

# Data directories
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# API settings
API_TITLE = "Movie Recommendation API"
API_DESCRIPTION = "ML-powered movie recommendation system with collaborative and content-based filtering"
API_VERSION = "1.0.0"
API_HOST = "0.0.0.0"
API_PORT = 8000

# Model settings
SIMILARITY_THRESHOLD = 0.3
MAX_RECOMMENDATIONS = 10
MIN_RATINGS_THRESHOLD = 5

# Data settings
MOVIES_CSV_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/movies.csv"
RATINGS_CSV_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/ratings.csv"

# Feature engineering
MAX_FEATURES = 1000
MIN_DF = 2
MAX_DF = 0.95

# Model hyperparameters
N_FACTORS = 100
REGULARIZATION = 0.1
LEARNING_RATE = 0.01
EPOCHS = 20
