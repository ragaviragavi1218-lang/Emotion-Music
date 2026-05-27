from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
from io import BytesIO
from PIL import Image
import os
import requests
from requests.auth import HTTPBasicAuth
import time

# Try to import deepface for emotion detection
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    print("⚠️ DeepFace not installed. Run: pip install deepface tensorflow")

app = Flask(__name__)
CORS(app)

# ========== SPOTIFY API CREDENTIALS ==========
# Get these from: https://developer.spotify.com/dashboard
SPOTIFY_CLIENT_ID = "39f2f52b4a6d41f0aa2383d5cbbf660d"
SPOTIFY_CLIENT_SECRET = "e6f35daa46ce41568643505716aa0bc4"
SPOTIFY_ACCESS_TOKEN = None
SPOTIFY_TOKEN_EXPIRY = 0

# Mood to search terms
MOOD_SEARCHES = {
    'happy': 'upbeat energetic happy',
    'sad': 'sad melancholic emotional',
    'angry': 'aggressive intense metal rock',
    'neutral': 'indie pop chill',
    'surprised': 'dance electronic uplifting',
    'calm': 'ambient relaxing chill lo-fi',
    'fearful': 'dark gothic intense'
}

# Fallback music database
FALLBACK_MUSIC = {
    'happy': [
        {'title': 'Walking on Sunshine', 'artist': 'Katrina & The Waves', 'genre': 'Pop'},
        {'title': 'Good as Hell', 'artist': 'Lizzo', 'genre': 'Pop'},
        {'title': "Don't Stop Me Now", 'artist': 'Queen', 'genre': 'Rock'},
    ],
    'sad': [
        {'title': 'Someone Like You', 'artist': 'Adele', 'genre': 'Ballad'},
        {'title': 'Hurt', 'artist': 'Johnny Cash', 'genre': 'Country'},
    ],
    'angry': [
        {'title': 'Break Stuff', 'artist': 'Limp Bizkit', 'genre': 'Rock'},
        {'title': 'Seven Nation Army', 'artist': 'The White Stripes', 'genre': 'Rock'},
    ],
    'neutral': [
        {'title': 'Imagine', 'artist': 'John Lennon', 'genre': 'Pop'},
        {'title': 'Perfect', 'artist': 'Ed Sheeran', 'genre': 'Pop'},
    ],
    'surprised': [
        {'title': 'Levitating', 'artist': 'Dua Lipa', 'genre': 'Dance'},
        {'title': 'Blinding Lights', 'artist': 'The Weeknd', 'genre': 'Synthwave'},
    ],
    'calm': [
        {'title': 'Weightless', 'artist': 'Marconi Union', 'genre': 'Ambient'},
        {'title': 'Breathe', 'artist': 'Pink Floyd', 'genre': 'Rock'},
    ],
    'fearful': [
        {'title': 'Thriller', 'artist': 'Michael Jackson', 'genre': 'Pop'},
        {'title': 'Highway to Hell', 'artist': 'AC/DC', 'genre': 'Rock'},
    ]
}


# ========== SPOTIFY FUNCTIONS ==========

def get_spotify_token():
    """Get Spotify access token"""
    global SPOTIFY_ACCESS_TOKEN, SPOTIFY_TOKEN_EXPIRY
    
    # Check if token is still valid
    if SPOTIFY_ACCESS_TOKEN and time.time() < SPOTIFY_TOKEN_EXPIRY:
        return SPOTIFY_ACCESS_TOKEN
    
    # Check if credentials are set
    if SPOTIFY_CLIENT_ID == "your_client_id_here":
        print("⚠️ Spotify credentials not configured")
        return None
    
    try:
        auth_url = "https://accounts.spotify.com/api/token"
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        data = {"grant_type": "client_credentials"}
        
        response = requests.post(
            auth_url,
            auth=HTTPBasicAuth(SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET),
            headers=headers,
            data=data,
            timeout=10
        )
        
        if response.status_code == 200:
            token_data = response.json()
            SPOTIFY_ACCESS_TOKEN = token_data['access_token']
            SPOTIFY_TOKEN_EXPIRY = time.time() + token_data['expires_in'] - 60
            print("✅ Spotify connected!")
            return SPOTIFY_ACCESS_TOKEN
        else:
            print(f"❌ Spotify auth failed: {response.status_code}")
            return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def search_spotify_songs(mood, limit=4):
    """Search Spotify for songs based on mood"""
    token = get_spotify_token()
    
    if not token:
        print("⚠️ Using fallback database")
        return FALLBACK_MUSIC.get(mood, FALLBACK_MUSIC['neutral'])
    
    try:
        search_query = MOOD_SEARCHES.get(mood, 'pop')
        
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json"
        }
        
        params = {
            "q": search_query,
            "type": "track",
            "limit": limit,
            "market": "US"
        }
        
        response = requests.get(
            "https://api.spotify.com/v1/search",
            headers=headers,
            params=params,
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            tracks = data.get('tracks', {}).get('items', [])
            
            songs = []
            for track in tracks:
                song = {
                    'title': track.get('name', 'Unknown'),
                    'artist': ', '.join([a.get('name', 'Unknown') for a in track.get('artists', [])]),
                    'genre': 'Spotify',
                    'spotify_url': track.get('external_urls', {}).get('spotify', ''),
                    'preview_url': track.get('preview_url', ''),
                    'image_url': track.get('album', {}).get('images', [{}])[0].get('url', '') if track.get('album', {}).get('images') else ''
                }
                songs.append(song)
            
            return songs if songs else FALLBACK_MUSIC.get(mood, FALLBACK_MUSIC['neutral'])
        else:
            print(f"❌ Search failed: {response.status_code}")
            return FALLBACK_MUSIC.get(mood, FALLBACK_MUSIC['neutral'])
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return FALLBACK_MUSIC.get(mood, FALLBACK_MUSIC['neutral'])


# ========== IMAGE & EMOTION FUNCTIONS ==========

def decode_image(image_data):
    """Convert base64 image to array"""
    try:
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes))
        image_array = np.array(image)
        
        if len(image_array.shape) == 3 and image_array.shape[2] == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        
        return image_array
    except Exception as e:
        print(f"❌ Error decoding: {e}")
        return None


def analyze_emotion(image_array):
    """Detect emotion from image"""
    if not DEEPFACE_AVAILABLE:
        moods = list(FALLBACK_MUSIC.keys())
        mood = np.random.choice(moods)
        confidence = str(np.random.randint(70, 100)) + "%"
        return mood, confidence
    
    try:
        temp_path = 'temp_image.jpg'
        cv2.imwrite(temp_path, image_array)
        
        result = DeepFace.analyze(temp_path, actions=['emotion'], enforce_detection=False)
        
        emotion = result[0]['dominant_emotion']
        confidence = max(result[0]['emotion'].values())
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        emotion_map = {
            'happy': 'happy',
            'sad': 'sad',
            'angry': 'angry',
            'surprise': 'surprised',
            'fear': 'fearful',
            'disgust': 'angry',
            'neutral': 'neutral'
        }
        
        mood = emotion_map.get(emotion, 'neutral')
        confidence_str = f"{int(confidence * 100)}%"
        
        print(f"✅ Emotion: {mood}")
        return mood, confidence_str
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return 'neutral', '0%'


# ========== API ROUTES ==========

@app.route('/analyze', methods=['POST'])
def analyze():
    """Main endpoint - analyze image and get songs"""
    try:
        data = request.json
        image_data = data.get('image')
        
        if not image_data:
            return jsonify({'error': 'No image provided'}), 400
        
        print("📸 Analyzing image...")
        
        image_array = decode_image(image_data)
        if image_array is None:
            return jsonify({'error': 'Invalid image'}), 400
        
        mood, confidence = analyze_emotion(image_array)
        recommendations = search_spotify_songs(mood)
        
        return jsonify({
            'mood': mood.capitalize(),
            'confidence': confidence,
            'recommendations': recommendations
        })
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    """Check server status"""
    token = get_spotify_token()
    spotify_status = "Connected ✅" if token else "Not configured"
    
    return jsonify({
        'status': 'Server running ✅',
        'deepface': DEEPFACE_AVAILABLE,
        'spotify': spotify_status,
        'moods': list(FALLBACK_MUSIC.keys())
    })


@app.route('/setup', methods=['GET'])
def setup():
    """Setup instructions"""
    return jsonify({
        'message': 'Setup Instructions',
        'steps': [
            '1. Go to https://developer.spotify.com/dashboard',
            '2. Sign in or create account',
            '3. Create an app',
            '4. Copy Client ID and Client Secret',
            '5. In app.py, replace SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET',
            '6. Restart server'
        ]
    })


@app.route('/', methods=['GET'])
def home():
    """API info"""
    return jsonify({
        'message': 'Music Recommendation API',
        'endpoints': {
            '/health': 'Server status',
            '/setup': 'Setup instructions',
            '/analyze': 'POST - Analyze image'
        }
    })


if __name__ == '__main__':
    print("\n" + "="*50)
    print("🎵 Music Recommendation System")
    print("="*50)
    print(f"DeepFace: {DEEPFACE_AVAILABLE}")
    print(f"Spotify: {'Configured ✅' if SPOTIFY_CLIENT_ID != 'your_client_id_here' else 'Not configured ⚠️'}")
    print("Server: http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)

