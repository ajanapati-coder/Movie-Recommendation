# 🎬 ML-Powered Movie Recommendation API

A sophisticated movie recommendation system built with Python, FastAPI, and machine learning algorithms. This API provides personalized movie recommendations using collaborative filtering, content-based filtering, and hybrid approaches.

## ✨ Features

- **🤖 Multiple ML Algorithms**: Collaborative filtering, content-based filtering, and hybrid approaches
- **📊 Real Movie Data**: Uses the MovieLens dataset with thousands of movies and ratings
- **🚀 FastAPI Backend**: Modern, fast, and auto-documented REST API
- **📈 Advanced Analytics**: User profiles, genre statistics, and popularity rankings
- **🔄 Model Persistence**: Trained models are saved and can be reused
- **📱 Interactive Documentation**: Auto-generated Swagger/OpenAPI docs
- **⚡ Performance Optimized**: Efficient data processing and caching

## 🏗️ Architecture

```
movie-recommendation-api/
├── app/
│   ├── api/           # FastAPI routes and endpoints
│   ├── models/        # ML models and Pydantic schemas
│   ├── services/      # Business logic and ML orchestration
│   └── utils/         # Data loading and preprocessing
├── data/              # Downloaded datasets and processed data
├── models/            # Trained and saved ML models
├── tests/             # Unit tests and integration tests
├── config.py          # Configuration settings
├── main.py            # FastAPI application entry point
├── train_models.py    # Standalone model training script
└── requirements.txt   # Python dependencies
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip or conda
- 4GB+ RAM (for model training)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd movie-recommendation-api
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the models** (this downloads data and trains ML models)
   ```bash
   python train_models.py
   ```

5. **Start the API server**
   ```bash
   python -m app.main
   ```

6. **Access the API**
   - API: http://localhost:8000
   - Interactive docs: http://localhost:8000/docs
   - Alternative docs: http://localhost:8000/redoc

## 📚 API Endpoints

### Core Recommendation Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/recommendations/user` | POST | Get personalized movie recommendations for a user |
| `/api/v1/recommendations/movie` | POST | Find movies similar to a given movie |
| `/api/v1/search` | POST | Search movies by title |

### User & Analytics Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/users/{user_id}/profile` | GET | Get user profile and rating statistics |
| `/api/v1/movies/popular` | GET | Get popular movies based on ratings |
| `/api/v1/genres/stats` | GET | Get genre statistics and analysis |

### System Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/health` | GET | Health check and system status |
| `/api/v1/models/info` | GET | Information about trained ML models |
| `/api/v1/data/summary` | GET | Dataset statistics and overview |
| `/api/v1/models/retrain` | POST | Retrain all ML models |

## 🔧 Usage Examples

### Get User Recommendations

```python
import requests

# Get hybrid recommendations for user 1
response = requests.post("http://localhost:8000/api/v1/recommendations/user", json={
    "user_id": 1,
    "num_recommendations": 10,
    "algorithm": "hybrid"  # Options: "collaborative", "content", "hybrid"
})

recommendations = response.json()
print(f"Recommendations for user {recommendations['user_id']}:")
for rec in recommendations['recommendations']:
    print(f"- {rec['title']} (Score: {rec['similarity_score']:.3f})")
```

### Find Similar Movies

```python
# Find movies similar to "Toy Story (1995)"
response = requests.post("http://localhost:8000/api/v1/recommendations/movie", json={
    "movie_id": 1,  # Toy Story
    "num_recommendations": 5
})

similar_movies = response.json()
print(f"Movies similar to '{similar_movies['movie_title']}':")
for movie in similar_movies['similar_movies']:
    print(f"- {movie['title']} (Similarity: {movie['similarity_score']:.3f})")
```

### Search Movies

```python
# Search for action movies
response = requests.post("http://localhost:8000/api/v1/search", json={
    "query": "action",
    "limit": 10
})

search_results = response.json()
print(f"Found {search_results['total_results']} movies matching 'action':")
for movie in search_results['results']:
    print(f"- {movie['title']} ({movie['genres']})")
```

## 🧠 Machine Learning Models

### 1. Collaborative Filtering
- **Algorithm**: Matrix Factorization with Stochastic Gradient Descent
- **Features**: User-movie rating matrix decomposition
- **Advantages**: Discovers hidden patterns, works with sparse data
- **Use Case**: Finding users with similar taste preferences

### 2. Content-Based Filtering
- **Algorithm**: Cosine Similarity on genre features
- **Features**: Movie genres, TF-IDF vectorization
- **Advantages**: No cold-start problem, interpretable recommendations
- **Use Case**: Finding movies similar to ones you already like

### 3. Hybrid Model
- **Algorithm**: Weighted combination of collaborative and content-based
- **Features**: Combines both approaches for better accuracy
- **Advantages**: Best of both worlds, robust recommendations
- **Use Case**: Primary recommendation engine

## 📊 Dataset

The API uses the **MovieLens 100K** dataset:
- **Movies**: ~9,000 movies with titles, genres, and release years
- **Ratings**: ~100,000 ratings from ~600 users
- **Genres**: 19 different movie genres (Action, Comedy, Drama, etc.)
- **Rating Scale**: 0.5 to 5.0 stars

## ⚙️ Configuration

Key configuration options in `config.py`:

```python
# Model parameters
N_FACTORS = 100              # Number of latent factors
REGULARIZATION = 0.1         # L2 regularization strength
LEARNING_RATE = 0.01         # Gradient descent learning rate
EPOCHS = 20                  # Training epochs

# API settings
API_HOST = "0.0.0.0"        # Server host
API_PORT = 8000              # Server port
MAX_RECOMMENDATIONS = 10     # Default recommendation count
```

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=app tests/

# Run specific test file
pytest tests/test_recommendations.py
```

## 📈 Performance

- **Model Training**: ~2-5 minutes (depending on hardware)
- **API Response Time**: <100ms for most endpoints
- **Memory Usage**: ~2-4GB during training, ~1GB during inference
- **Concurrent Users**: Supports 100+ concurrent requests

## 🚀 Deployment

### Docker Deployment

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Production Considerations

- Use a production WSGI server (Gunicorn + Uvicorn)
- Implement rate limiting and authentication
- Add monitoring and logging (Prometheus, ELK stack)
- Use Redis for caching recommendations
- Implement model versioning and A/B testing

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **MovieLens**: For providing the movie rating dataset
- **FastAPI**: For the excellent web framework
- **scikit-learn**: For machine learning utilities
- **pandas**: For data manipulation and analysis

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/movie-recommendation-api/issues)
- **Documentation**: [API Docs](http://localhost:8000/docs)
- **Email**: your.email@example.com

---

**Made with ❤️ and ☕ by [Your Name]**

*Built for learning, research, and production use*
