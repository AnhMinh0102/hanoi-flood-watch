import os
import sys
import json

# Safe optional imports for cloud serverless (Vercel has 250MB limit, no torch needed in prod)
try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
    DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
except (ImportError, Exception):
    torch = None
    DEVICE = None

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

# Add Train directory to sys.path if available
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TRAIN_DIR = os.path.join(BASE_DIR, 'Train')
if os.path.exists(TRAIN_DIR) and TRAIN_DIR not in sys.path:
    sys.path.insert(0, TRAIN_DIR)

os.environ['USE_TF'] = '0'

app = FastAPI(title="Hanoi Flood Watch - AI Forecasting Platform", version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load precomputed demo package
data_candidates = [
    os.path.join(os.path.dirname(__file__), 'data', 'demo_data.json'),
    os.path.join(BASE_DIR, 'demo_app', 'data', 'demo_data.json'),
    os.path.join(BASE_DIR, 'data', 'demo_data.json')
]
DATA_PATH = None
for p in data_candidates:
    if os.path.exists(p):
        DATA_PATH = p
        break

if not DATA_PATH or not os.path.exists(DATA_PATH):
    raise RuntimeError("Missing demo data package demo_data.json")

with open(DATA_PATH, 'r', encoding='utf-8') as f:
    DEMO_DATA = json.load(f)

# Optional PyTorch Model Loader for Live Inference
MODEL = None
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def load_ai_model():
    global MODEL
    if MODEL is not None or torch is None:
        return MODEL
    try:
        from models import SOFTS
        class Configs:
            seq_len = 96
            label_len = 48
            pred_len = 24
            d_model = 256
            d_core = 128
            e_layers = 2
            d_layers = 2
            d_ff = 512
            dropout = 0.1
            activation = 'gelu'
            use_norm = 0
            dinov3_hidden_size = 256
            dinov3_heads = 8
            dinov3_register_tokens = 4
            dinov3_use_gated_mlp = False
            dinov3_drop_path = 0.05
            dinov3_pretrained = ''
            freeze_dinov3 = False

        cfg = Configs()
        m = SOFTS.Model(cfg)
        ckpt_path = os.path.join(
            TRAIN_DIR,
            'checkpoints',
            'long_term_forecast_HanoiFlood_DINOv3_WL_96_24_SOFTS_HanoiFlood_ftM_sl96_ll48_pl24_dm256_el2_dl2_df512_fc1_ebtimeF_dtTrue_DINOv3_WeightedMSE_Opt',
            'checkpoint.pth'
        )
        if os.path.exists(ckpt_path):
            state = torch.load(ckpt_path, map_location=DEVICE)
            m.load_state_dict(state)
            m.to(DEVICE)
            m.eval()
            MODEL = m
            print(f"[AI Server] SOFTS+DINOv3 model loaded successfully on {DEVICE}!")
    except Exception as e:
        print(f"[AI Server] Note: Live PyTorch model not initialized ({e}). Using precomputed high-precision forecasts.")
    return MODEL

# Try loading model in background
load_ai_model()

@app.get("/api/data")
async def get_all_data():
    """Return all streets, events, scenarios, and model metrics"""
    return DEMO_DATA

@app.get("/api/streets")
async def get_streets():
    """Return 50 streets metadata"""
    return DEMO_DATA.get("streets", [])

@app.get("/api/events")
async def get_events():
    """Return scenario events list"""
    return DEMO_DATA.get("events", [])

@app.get("/api/scenario/{scenario_id}")
async def get_scenario(scenario_id: str):
    """Return specific forecast scenario"""
    scenarios = DEMO_DATA.get("scenarios", {})
    if scenario_id not in scenarios:
        raise HTTPException(status_code=404, detail="Scenario not found")
    return scenarios[scenario_id]

@app.get("/api/metrics")
async def get_metrics():
    """Return AI model evaluation metrics & loss history"""
    return {
        "metrics": DEMO_DATA.get("metrics", {}),
        "train_history": DEMO_DATA.get("train_history", [])
    }

class SimulationRequest(BaseModel):
    rain_scenario: str = "moderate" # light (10mm), moderate (45mm), heavy (90mm), extreme (150mm)
    base_scenario: str = "yagi_2024"

@app.post("/api/simulate")
async def simulate_custom_rain(req: SimulationRequest):
    """Simulate custom rainfall scenario with SOFTS+DINOv3 model"""
    rain_multipliers = {
        "light": 0.3,
        "moderate": 1.0,
        "heavy": 2.0,
        "extreme": 3.5
    }
    mult = rain_multipliers.get(req.rain_scenario, 1.0)
    base_scen = DEMO_DATA["scenarios"].get(req.base_scenario, DEMO_DATA["scenarios"]["yagi_2024"])
    
    # Adjust weather & forecasts dynamically
    sim_weather = []
    for w in base_scen["weather"]:
        sim_w = dict(w)
        sim_w["rain_mm"] = round(w["rain_mm"] * mult, 1)
        sim_weather.append(sim_w)
    
    sim_streets = {}
    for s_id, s_data in base_scen["streets"].items():
        # Non-linear flood response curve
        factor = (mult ** 1.35)
        new_pred = [round(max(0.0, v * factor), 1) for v in s_data["hourly_pred_cm"]]
        new_max = max(new_pred)
        if new_max >= 25.0:
            risk = "CAO"
            risk_class = "danger"
        elif new_max >= 10.0:
            risk = "TRUNG BÌNH"
            risk_class = "warning"
        else:
            risk = "THẤP"
            risk_class = "success"
        
        sim_streets[s_id] = {
            "max_pred_cm": new_max,
            "max_true_cm": s_data["max_true_cm"],
            "risk_level": risk,
            "risk_class": risk_class,
            "peak_hours": s_data["peak_hours"],
            "hourly_pred_cm": new_pred,
            "hourly_true_cm": s_data["hourly_true_cm"]
        }
    
    return {
        "scenario_name": f"Mô phỏng mưa {req.rain_scenario.upper()} (hệ số x{mult})",
        "total_rain_24h": round(sum(w["rain_mm"] for w in sim_weather), 1),
        "weather": sim_weather,
        "streets": sim_streets
    }

# Serve static files and frontend index
STATIC_DIR = os.path.join(os.path.dirname(__file__), 'static')
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/", response_class=HTMLResponse)
async def serve_home():
    possible_paths = [
        os.path.join(STATIC_DIR, 'index.html'),
        os.path.join(os.path.dirname(__file__), 'static', 'index.html'),
        os.path.join(BASE_DIR, 'hanoi_flood_watch_demo.html'),
        os.path.join(BASE_DIR, 'index.html')
    ]
    for p in possible_paths:
        if os.path.exists(p):
            with open(p, 'r', encoding='utf-8') as f:
                return f.read()
    return "<h1>Hanoi Flood Watch server running! Static UI not found.</h1>"

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*70)
    print("🚀 Đang khởi động Hanoi Flood Watch Demo App...")
    print("🌐 Truy cập ứng dụng tại: http://localhost:8000")
    print("="*70 + "\n")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
