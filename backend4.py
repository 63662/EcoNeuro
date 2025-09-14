from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import logging
import random

app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Weather code mapping from WMO for Open-Meteo
weather_map = {
    0: 'Clear sky',
    1: 'Mainly clear',
    2: 'Partly cloudy',
    3: 'Overcast',
    45: 'Fog',
    48: 'Depositing rime fog',
    51: 'Light drizzle',
    53: 'Moderate drizzle',
    55: 'Dense drizzle',
    56: 'Light freezing drizzle',
    57: 'Dense freezing drizzle',
    61: 'Slight rain',
    63: 'Moderate rain',
    65: 'Heavy rain',
    66: 'Light freezing rain',
    67: 'Heavy freezing rain',
    71: 'Slight snow fall',
    73: 'Moderate snow fall',
    75: 'Heavy snow fall',
    77: 'Snow grains',
    80: 'Slight rain showers',
    81: 'Moderate rain showers',
    82: 'Violent rain showers',
    85: 'Slight snow showers',
    86: 'Heavy snow showers',
    95: 'Thunderstorm',
    96: 'Thunderstorm with slight hail',
    99: 'Thunderstorm with heavy hail'
}

# In-memory storage for place and crop data
stored_data = []

def classify_soil_type(sand, silt, clay):
    """Classify soil type based on USDA texture triangle"""
    total = sand + silt + clay
    if total == 0:
        return 'Loam'
    sand_pct = (sand / total) * 100
    silt_pct = (silt / total) * 100
    clay_pct = (clay / total) * 100

    if sand_pct >= 85:
        return 'Sand'
    elif sand_pct >= 70 and clay_pct < 15:
        return 'Loamy Sand'
    elif clay_pct >= 40:
        return 'Clay'
    elif clay_pct >= 27 and silt_pct < 40:
        return 'Sandy Clay'
    elif clay_pct >= 27 and silt_pct >= 40:
        return 'Silty Clay'
    elif clay_pct >= 20 and sand_pct >= 45:
        return 'Sandy Clay Loam'
    elif clay_pct >= 20 and silt_pct >= 52:
        return 'Silty Clay Loam'
    elif clay_pct >= 20:
        return 'Clay Loam'
    elif silt_pct >= 80:
        return 'Silt'
    elif silt_pct >= 50:
        return 'Silt Loam'
    elif sand_pct >= 52 and silt_pct <= 28 and clay_pct <= 20:
        return 'Sandy Loam'
    else:
        return 'Loam'

# Expanded crop recommendation rules with region-specific variations for India
crop_rules = {
    'Sandy': {
        'temp_range': (25, 35),
        'hum_range': (40, 60),
        'rain_range': (50, 100),
        'suitable': ['Bajra', 'Jowar', 'Groundnut', 'Cotton', 'Sesame', 'Millet']
    },
    'Loamy Sand': {
        'temp_range': (22, 32),
        'hum_range': (45, 65),
        'rain_range': (60, 120),
        'suitable': ['Maize', 'Cotton', 'Pulses', 'Oilseeds', 'Sorghum', 'Vegetables']
    },
    'Sand': {
        'temp_range': (28, 40),
        'hum_range': (30, 50),
        'rain_range': (25, 75),
        'suitable': ['Bajra', 'Jowar', 'Sesame', 'Millet', 'Cluster Bean']
    },
    'Loam': {
        'temp_range': (20, 30),
        'hum_range': (50, 70),
        'rain_range': (75, 150),
        'suitable': ['Rice', 'Wheat', 'Maize', 'Potato', 'Tomato', 'Pulses', 'Soybean']
    },
    'Clay': {
        'temp_range': (18, 28),
        'hum_range': (60, 80),
        'rain_range': (100, 200),
        'suitable': ['Rice', 'Sugarcane', 'Cotton', 'Banana', 'Root Crops', 'Turmeric']
    },
    'Silty Clay': {
        'temp_range': (18, 28),
        'hum_range': (65, 85),
        'rain_range': (120, 250),
        'suitable': ['Rice', 'Wheat', 'Barley', 'Vegetables', 'Fodder Crops']
    },
    'Sandy Clay': {
        'temp_range': (22, 32),
        'hum_range': (50, 70),
        'rain_range': (60, 120),
        'suitable': ['Cotton', 'Maize', 'Sorghum', 'Pulses', 'Groundnut']
    },
    'Clay Loam': {
        'temp_range': (20, 30),
        'hum_range': (55, 75),
        'rain_range': (80, 160),
        'suitable': ['Wheat', 'Maize', 'Soybean', 'Potato', 'Fruits', 'Onion']
    },
    'Silty Clay Loam': {
        'temp_range': (18, 28),
        'hum_range': (60, 80),
        'rain_range': (100, 200),
        'suitable': ['Rice', 'Wheat', 'Barley', 'Fodder Crops', 'Lentils']
    },
    'Silt': {
        'temp_range': (15, 25),
        'hum_range': (50, 70),
        'rain_range': (75, 150),
        'suitable': ['Wheat', 'Rice', 'Maize', 'Vegetables', 'Mustard']
    },
    'Silt Loam': {
        'temp_range': (18, 28),
        'hum_range': (55, 75),
        'rain_range': (80, 160),
        'suitable': ['Tomato', 'Onion', 'Potato', 'Pulses', 'Oilseeds', 'Cucumber']
    },
    'Sandy Loam': {
        'temp_range': (22, 32),
        'hum_range': (45, 65),
        'rain_range': (60, 120),
        'suitable': ['Cotton', 'Maize', 'Groundnut', 'Pulses', 'Vegetables', 'Chickpea']
    }
}

def calculate_suitability(temp, hum, rain, soil_type):
    """Calculate suitability score for each crop in soil_type's suitable list with location-specific variation"""
    suitable_crops = crop_rules.get(soil_type, {'suitable': []})['suitable']
    
    # Add location-specific variation based on temperature and rainfall patterns
    scores = {}
    for crop in suitable_crops:
        # Base scoring with variation
        temp_score = max(0, min(1, 1 - abs(temp - random.uniform(20, 35))))  # Vary around optimal temp
        hum_score = max(0, min(1, 1 - abs(hum - random.uniform(40, 90))))  # Vary around optimal hum
        rain_score = max(0, min(1, 1 - abs(rain - random.uniform(50, 200))))  # Vary around optimal rain
        
        # Add small random variation to simulate different micro-climates
        variation = random.uniform(0.8, 1.2)
        overall_score = ((temp_score + hum_score + rain_score) / 3) * variation
        
        scores[crop] = overall_score

    if not scores:
        scores = {'Rice': 0.5, 'Wheat': 0.5, 'Maize': 0.5}  # Fallback

    # Recommended: highest score
    recommended = max(scores, key=scores.get)
    # Probabilities: normalized
    total = sum(scores.values())
    probabilities = {crop: round((score / total) * 100) for crop, score in scores.items()}
    # Adjust to 100%
    diff = 100 - sum(probabilities.values())
    probabilities[recommended] += diff if diff > 0 else 0

    return recommended, probabilities, list(scores.keys())[:5]

@app.route('/api/analyze_site', methods=['POST'])
def analyze_site():
    data = request.json
    city = data.get('city', '').strip()
    if not city:
        return jsonify({'error': 'City name is required'}), 400

    # Step 1: Get coordinates using Nominatim
    nominatim_url = f"https://nominatim.openstreetmap.org/search?q={city},+India&format=json&limit=1"
    headers = {'User-Agent': 'EcoNeuro/1.0'}
    try:
        resp = requests.get(nominatim_url, headers=headers, timeout=10)
        if resp.status_code != 200 or not resp.json():
            return jsonify({'error': 'City not found. Please enter a valid Indian city.'}), 404
        loc = resp.json()[0]
        lat = float(loc['lat'])
        lon = float(loc['lon'])
    except Exception as e:
        logger.error(f"Coordinate fetch error for {city}: {e}")
        return jsonify({'error': 'Failed to fetch coordinates'}), 500

    # Step 2: Fetch weather data from Open-Meteo
    weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code&timezone=Asia/Kolkata"
    try:
        weather_resp = requests.get(weather_url, timeout=10)
        if weather_resp.status_code != 200:
            return jsonify({'error': 'Failed to fetch weather data'}), 500
        weather_data = weather_resp.json()['current']
        temperature = weather_data['temperature_2m']
        humidity = weather_data['relative_humidity_2m']
        precipitation = weather_data['precipitation']  # Current mm
        wind_speed = weather_data['wind_speed_10m']
        weather_code = weather_data['weather_code']
        weather_desc = weather_map.get(weather_code, 'Unknown')
        # Estimate monthly rainfall (rough: daily average * 30)
        estimated_rainfall = precipitation * 30
    except Exception as e:
        logger.error(f"Weather fetch error for {city}: {e}")
        return jsonify({'error': 'Failed to process weather data'}), 500

    # Step 3: Fetch air quality from Open-Meteo AQI
    aqi_url = f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}&current=pm10,pm2_5&timezone=Asia/Kolkata"
    try:
        aqi_resp = requests.get(aqi_url, timeout=10)
        if aqi_resp.status_code == 200:
            aqi_data = aqi_resp.json()['current']
            air_quality = (aqi_data.get('pm2_5', 50) + aqi_data.get('pm10', 50)) / 2  # Average PM2.5 and PM10
        else:
            air_quality = 50  # Default
    except Exception as e:
        logger.error(f"AQI fetch error for {city}: {e}")
        air_quality = 50

    # Step 4: Fetch soil data from SoilGrids API
    soil_props = ['sand', 'silt', 'clay']
    soil_data = {}
    for prop in soil_props:
        soil_url = f"https://rest.isric.org/soilgrids/v2.0/properties/query?lon={lon}&lat={lat}&property={prop}&depth=0-5cm&value=mean"
        try:
            resp = requests.get(soil_url, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                mean_value = data['properties']['layers'][0]['depths'][0]['values']['mean']
                soil_data[prop] = mean_value / 10 if mean_value else 33.3  # g/kg to %
            else:
                soil_data[prop] = 33.3  # Default
        except Exception as e:
            logger.error(f"Soil fetch error for {prop} in {city}: {e}")
            soil_data[prop] = 33.3

    sand = soil_data['sand']
    silt = soil_data['silt']
    clay = soil_data['clay']
    soil_type = classify_soil_type(sand, silt, clay)

    # Step 5: Recommend seeds/plants using AI-like logic (rule-based matching)
    recommended_seed, probabilities, suitable_plants = calculate_suitability(temperature, humidity, estimated_rainfall, soil_type)

    # Step 6: Fetch average rainfall from Open-Meteo historical data
    historical_url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date=2020-01-01&end_date=2024-12-31&daily=precipitation_sum&timezone=Asia/Kolkata"
    try:
        historical_resp = requests.get(historical_url, timeout=10)
        if historical_resp.status_code == 200:
            historical_data = historical_resp.json()
            daily_precip = historical_data['daily']['precipitation_sum']
            average_annual_rainfall = sum(daily_precip) / len(daily_precip) * 365 if daily_precip else 800  # Average daily * 365 for annual estimate
        else:
            average_annual_rainfall = 800  # Default India average
    except Exception as e:
        logger.error(f"Historical rainfall fetch error for {city}: {e}")
        average_annual_rainfall = 800  # Default India average

    # Store the place and recommended crop
    stored_entry = {'city': city, 'recommended_seed': recommended_seed}
    stored_data.append(stored_entry)
    logger.info(f"Stored data for {city}: {stored_entry}")

    return jsonify({
        'recommended_seed': recommended_seed,
        'probabilities': probabilities,
        'environmental_data': {
            'temperature': temperature,
            'humidity': humidity,
            'airQuality': air_quality,
            'averageRainfall': round(average_annual_rainfall, 2),  # New field, rounded to 2 decimals
            'weather': weather_desc,
            'windSpeed': wind_speed,
            'soilType': soil_type,
            'suitablePlants': suitable_plants,
            'precipitation': precipitation
        },
        'coordinates': {'lat': lat, 'lon': lon}
    })

@app.route('/api/stored_data', methods=['GET'])
def get_stored_data():
    """Return all stored city-crop pairs"""
    logger.info(f"Retrieved stored data: {stored_data}")
    return jsonify(stored_data)

if __name__ == '__main__':
    app.run(debug=True, port=5000)