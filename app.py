
from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import requests
import os
import re
from flask_cors import CORS
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Store the latest sensor data
latest_sensor_data = {}
last_sensor_update = None

# Load ML model if available
try:
    model = joblib.load("model.pkl")
    model_available = True
    print("ML model loaded successfully")
except Exception as e:
    model_available = False
    print(f"ML model not found. Using AI fallback. Error: {str(e)}")

# AI API Config
AI_API_KEY = os.environ.get("AI_API_KEY", "AIzaSyCuRpj7gFtp05T2npjSj54hGcoBVC9PAAM")
AI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={AI_API_KEY}"

# Plant stage moisture requirement
PLANT_STAGE_MOISTURE = {
    "seedling": {"min": 60, "max": 80},
    "vegetative": {"min": 70, "max": 85},
    "flowering": {"min": 75, "max": 90},
    "fruiting": {"min": 80, "max": 95},
    "mature": {"min": 70, "max": 85}
}

# Call AI API
def call_ai(prompt_text):
    headers = {"Content-Type": "application/json"}
    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {"maxOutputTokens": 500, "temperature": 0.2}
    }
    try:
        response = requests.post(AI_URL, json=payload, headers=headers, timeout=30)
        if response.status_code == 200:
            result = response.json()
            return result["candidates"][0]["content"]["parts"][0]["text"]
        return f"Error {response.status_code}: {response.text}"
    except Exception as e:
        return f"Error calling AI API: {str(e)}"

# Extract water amount (mL) with fallback calculation
def extract_water_amount(response_text, water_deficit):
    match = re.search(r"(\d+)\s*(ml|milliliters|mL)", response_text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    calculated_amount = min(max(water_deficit * 100, 0), 1000)
    return calculated_amount if calculated_amount > 0 else 0

# Format AI response as an ordered list without numbering
def format_ai_response(response):
    response = re.sub(r"\*\*|\*|__|_", "", response)
    response = re.sub(r"^\d+\.\s*|\d+\)\s*|\d+\s+|\d+-", "", response, flags=re.MULTILINE)

    suggestions = [line.strip() for line in response.split("\n") if line.strip() and len(line.strip()) > 5]
    ordered_suggestions = []
    for key in ["Water Amount", "Irrigation Timing", "Soil Management", "Precautions", "Additional Considerations"]:
        for sug in suggestions:
            if key.lower() in sug.lower():
                ordered_suggestions.append(sug.replace(f"{key}:", "").strip())
                suggestions.remove(sug)
    ordered_suggestions.extend(suggestions)
    return ordered_suggestions

# Analyze moisture
def analyze_moisture_level(moisture_level, plant_stage, rain_forecast, temperature, humidity):
    if plant_stage.lower() not in PLANT_STAGE_MOISTURE:
        return "Unknown plant stage", 0

    req = PLANT_STAGE_MOISTURE[plant_stage.lower()]
    min_req, max_req = req["min"], req["max"]

    rain_adj = 0.8 if str(rain_forecast).lower() in ["yes", "true", "1"] else 1
    temp_adj = 1.2 if temperature > 30 else 0.8 if temperature < 15 else 1
    hum_adj = 0.8 if humidity > 70 else 1.2 if humidity < 30 else 1

    total_adj = rain_adj * temp_adj * hum_adj
    min_adj, max_adj = min_req * total_adj, max_req * total_adj

    if moisture_level < min_adj:
        return f"Low soil moisture for {plant_stage}. Needs irrigation.", min_adj - moisture_level
    elif moisture_level > max_adj:
        return f"High soil moisture for {plant_stage}. Reduce irrigation.", -(moisture_level - max_adj)
    else:
        return f"Optimal soil moisture for {plant_stage}.", 0

@app.route("/")
def home():
    return render_template("index.html", sensor_data=latest_sensor_data)

@app.route("/predict-water", methods=["POST"])
def predict_water():
    data = request.json
    crop_name = data.get("crop_name", "")
    soil_type = data.get("soil_type", "")
    plant_stage = data.get("plant_stage", "")
    other_conditions = data.get("other_conditions", "Normal")

    try:
        moisture_level = float(data.get("moisture_level", 50))
    except:
        moisture_level = 50

    rain_forecast = data.get("rain_forecast", "No") or "No"
    temperature = float(data.get("temperature", 25) or 25)
    humidity = float(data.get("humidity", 50) or 50)

    if not crop_name or not soil_type or not plant_stage:
        return jsonify({"error": "Missing required fields"}), 400

    moisture_analysis, water_deficit = analyze_moisture_level(
        moisture_level, plant_stage, rain_forecast, temperature, humidity
    )

    prompt = f"""
    Provide exact irrigation recommendations for a single plant in milliliters, strictly ordered as follows without any numbering (e.g., no 1., 2., or bullet points):
    Water Amount: exact number mL (based on water deficit and conditions)
    Irrigation Timing: short suggestion
    Soil Management: short suggestion
    Precautions: short suggestion
    Additional Considerations: short suggestion

    Ensure the response contains only plain text with no numbers or list markers. Do not use any formatting like * or -.

    Crop: {crop_name}
    Soil Type: {soil_type}
    Plant Stage: {plant_stage}
    Soil Moisture: {moisture_level}%
    Temperature: {temperature}°C
    Humidity: {humidity}%
    Rain Expected: {rain_forecast}
    Conditions: {other_conditions}
    Water Deficit: {water_deficit}%
    """
    ai_answer = call_ai(prompt)
    water_amount_ml = extract_water_amount(ai_answer, water_deficit)
    suggestions = format_ai_response(ai_answer)

    return jsonify({
        "source": "AI Analysis",
        "predicted_water_ml": water_amount_ml,
        "suggestions": suggestions,
        "water_deficit": round(water_deficit, 2),
        "moisture_analysis": moisture_analysis,
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

@app.route("/sensor-data", methods=["POST"])
def receive_sensor_data():
    global latest_sensor_data, last_sensor_update
    data = request.json
    if not data:
        return jsonify({"error": "No data provided"}), 400
    latest_sensor_data = {**latest_sensor_data, **data, "timestamp": datetime.now().isoformat()}
    last_sensor_update = datetime.now()
    return jsonify({
        "status": "success",
        "received_data": latest_sensor_data,
        "timestamp": last_sensor_update.strftime("%Y-%m-%d %H:%M:%S")
    })

@app.route("/latest-sensor-data", methods=["GET"])
def get_latest_sensor_data():
    ts = last_sensor_update.strftime("%Y-%m-%d %H:%M:%S") if last_sensor_update else None
    return jsonify({"sensor_data": latest_sensor_data, "last_update": ts})

@app.route("/health")
def health_check():
    return jsonify({"status": "healthy"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
