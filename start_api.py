#!/usr/bin/env python3
"""
Simple startup script for the Movie Recommendation API.
"""

import uvicorn
from config import API_HOST, API_PORT

if __name__ == "__main__":
    print("🎬 Starting Movie Recommendation API...")
    print(f"🌐 Server will be available at http://{API_HOST}:{API_PORT}")
    print(f"📚 API documentation at http://{API_HOST}:{API_PORT}/docs")
    print("⏹️  Press Ctrl+C to stop the server")
    print("-" * 50)
    
    uvicorn.run(
        "app.main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True,
        log_level="info"
    )
