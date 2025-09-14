from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import logging
import numpy as np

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

def calculate_suitability_curve(temp, hum, rain, soil_type):
    """Generate suitability curve data for the recommended plant"""
    rule = crop_rules.get(soil_type, crop_rules['Loam'])
    temp_min, temp_max = rule['temp_range']
    rain_min, rain_max = rule['rain_range']
    
    # Generate a range of temperatures and rainfall values
    temp_range = np.linspace(temp_min - 5, temp_max + 5, 20)
    rain_range = np.linspace(rain_min - 50, rain_max + 50, 20)
    
    suitability_data = []
    for t in temp_range:
        for r in rain_range:
            temp_score = max(0, min(1, 1 - abs(t - temp) / (temp_max - temp_min)))
            rain_score = max(0, min(1, 1 - abs(r - rain) / (rain_max - rain_min)))
            hum_score = max(0, min(1, 1 - abs(hum - np.mean([rule['hum_range'][0], rule['hum_range'][1]])) / (rule['hum_range'][1] - rule['hum_range'][0])))
            overall_score = (temp_score + rain_score + hum_score) / 3
            suitability_data.append({'x': float(t), 'y': float(r), 'suitability': float(overall_score)})
    
    # Determine the recommended seed based on current conditions
    suitable_crops = rule['suitable']
    scores = {crop: max(0, min(1, 1 - abs(temp - np.mean([temp_min, temp_max]))) * 
                       max(0, min(1, 1 - abs(rain - np.mean([rain_min, rain_max]))))) for crop in suitable_crops}
    recommended_seed = max(scores, key=scores.get, default='Tomato')
    probabilities = {crop: round(score * 100) for crop, score in scores.items()}
    total = sum(probabilities.values())
    probabilities = {crop: round((score / total) * 100) if total > 0 else 50 for crop, score in probabilities.items()}
    diff = 100 - sum(probabilities.values())
    if diff > 0 and recommended_seed in probabilities:
        probabilities[recommended_seed] += diff

    return recommended_seed, probabilities, list(scores.keys())[:5], suitability_data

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
            logger.error(f"City not found: {city}")
            return jsonify({'error': 'City not found. Please enter a valid Indian city.'}), 404
        loc = resp.json()[0]
        lat = float(loc['lat'])
        lon = float(loc['lon'])
    except Exception as e:
        logger.error(f"Coordinate fetch error for {city}: {e}")
        return jsonify({'error': 'Failed to fetch coordinates'}), 500

    # Step 2: Fetch weather data from Open-Meteo
    weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code&daily=precipitation_sum&timezone=Asia/Kolkata"
    try:
        weather_resp = requests.get(weather_url, timeout=10)
        if weather_resp.status_code != 200:
            logger.error(f"Weather API error for {city}: {weather_resp.status_code}")
            return jsonify({'error': 'Failed to fetch weather data'}), 500
        weather_data = weather_resp.json()['current']
        temperature = weather_data['temperature_2m']
        humidity = weather_data['relative_humidity_2m']
        precipitation = weather_data.get('precipitation', 0)  # Current mm
        wind_speed = weather_data['wind_speed_10m']
        weather_code = weather_data['weather_code']
        weather_desc = weather_map.get(weather_code, 'Unknown')
        # Estimate monthly rainfall from daily data if available
        daily_precip = weather_resp.json().get('daily', {}).get('precipitation_sum', [0] * 7)
        estimated_rainfall = sum(daily_precip) / len(daily_precip) * 30 if daily_precip else precipitation * 30
    except Exception as e:
        logger.error(f"Weather fetch error for {city}: {e}")
        temperature, humidity, precipitation, wind_speed, weather_desc = 25, 60, 5, 2.5, 'Sunny'
        estimated_rainfall = 800  # Fallback

    # Step 3: Fetch air quality from Open-Meteo AQI
    aqi_url = f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}&current=pm10,pm2_5&timezone=Asia/Kolkata"
    try:
        aqi_resp = requests.get(aqi_url, timeout=10)
        if aqi_resp.status_code == 200:
            aqi_data = aqi_resp.json()['current']
            air_quality = (aqi_data.get('pm2_5', 50) + aqi_data.get('pm10', 50)) / 2
        else:
            air_quality = 50
    except Exception as e:
        logger.error(f"AQI fetch error for {city}: {e}")
        air_quality = 50

    # Step 4: Fetch soil data from SoilGrids API
    soil_props = ['sand', 'silt', 'clay']
    soil_data = {}
    for prop in soil_props:
        soil_url = f"https://rest.isric.org/soilgrids/v2.0/properties/query?lon={lon}&lat={lat}&property={prop}&depth=0-5cm&value=mean"
        try:
            resp = requests.get(soil_url, headers=headers, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                mean_value = data['properties']['layers'][0]['depths'][0]['values']['mean']
                soil_data[prop] = mean_value / 10 if mean_value else 33.3  # g/kg to %
            else:
                soil_data[prop] = 33.3
        except Exception as e:
            logger.error(f"Soil fetch error for {prop} in {city}: {e}")
            soil_data[prop] = 33.3

    sand = soil_data['sand']
    silt = soil_data['silt']
    clay = soil_data['clay']
    soil_type = classify_soil_type(sand, silt, clay)

    # Step 5: Recommend seeds/plants and generate suitability curve
    recommended_seed, probabilities, suitable_plants, suitability_data = calculate_suitability_curve(temperature, humidity, estimated_rainfall, soil_type)

    # Step 6: Fetch average rainfall from Open-Meteo historical data
    historical_url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date=2020-01-01&end_date=2024-12-31&daily=precipitation_sum&timezone=Asia/Kolkata"
    try:
        historical_resp = requests.get(historical_url, timeout=10)
        if historical_resp.status_code == 200:
            historical_data = historical_resp.json()
            daily_precip = historical_data['daily']['precipitation_sum']
            average_annual_rainfall = sum(daily_precip) / len(daily_precip) * 365 if daily_precip else estimated_rainfall
        else:
            average_annual_rainfall = estimated_rainfall
    except Exception as e:
        logger.error(f"Historical rainfall fetch error for {city}: {e}")
        average_annual_rainfall = estimated_rainfall

    # Store the place and recommended crop
    stored_entry = {'city': city, 'recommended_seed': recommended_seed}
    stored_data.append(stored_entry)
    logger.info(f"Stored data for {city}: {stored_entry}")

    return jsonify({
        'recommended_seed': recommended_seed,
        'probabilities': probabilities,
        'environmental_data': {
            'temperature': round(temperature, 2),
            'humidity': round(humidity, 2),
            'airQuality': round(air_quality, 2),
            'averageRainfall': round(average_annual_rainfall, 2),
            'weather': weather_desc,
            'windSpeed': round(wind_speed, 2),
            'soilType': soil_type,
            'suitablePlants': suitable_plants,
            'precipitation': round(precipitation, 2)
        },
        'suitability_curve': suitability_data,
        'coordinates': {'lat': lat, 'lon': lon}
    })

@app.route('/api/stored_data', methods=['GET'])
def get_stored_data():
    """Return all stored city-crop pairs"""
    logger.info(f"Retrieved stored data: {stored_data}")
    return jsonify(stored_data)

if __name__ == '__main__':
    app.run(debug=True, port=5000, host='0.0.0.0')