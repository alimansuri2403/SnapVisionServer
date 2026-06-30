import os
import base64
import uuid
import httpx
from datetime import date
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────────
HF_TOKEN        = os.getenv("HF_TOKEN", "")
GOOGLE_API_KEY  = os.getenv("GOOGLE_API_KEY", "")
FLUX_MODEL      = "black-forest-labs/FLUX.1-schnell"
HF_BASE         = "https://api-inference.huggingface.co/models"
IMAGEN_URL      = f"https://generativelanguage.googleapis.com/v1beta/models/imagen-3.0-generate-002:predict?key={GOOGLE_API_KEY}"
MAX_PER_DAY     = int(os.getenv("MAX_IMAGES_PER_USER_PER_DAY", "20"))

# ── App Setup ──────────────────────────────────────────────────────────────────
app = FastAPI(title="SnapVision AI Server", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Per-User Rate Limiting (in-memory) ────────────────────────────────────────
# { "device_id": {"count": 5, "date": "2024-06-30"} }
user_usage: dict = {}

def check_and_increment(device_id: str) -> dict:
    today = str(date.today())
    usage = user_usage.get(device_id)

    if not usage or usage["date"] != today:
        user_usage[device_id] = {"count": 1, "date": today}
        return {"allowed": True, "remaining": MAX_PER_DAY - 1}

    if usage["count"] >= MAX_PER_DAY:
        return {"allowed": False, "remaining": 0}

    usage["count"] += 1
    return {"allowed": True, "remaining": MAX_PER_DAY - usage["count"]}

# ── Style Prompt Builder ───────────────────────────────────────────────────────
STYLES = {
    "anime":        "{p}, anime style, vibrant, detailed illustration, cel shaded",
    "cinematic":    "{p}, cinematic photography, movie scene, dramatic lighting, anamorphic lens",
    "oil-painting": "{p}, oil painting on canvas, thick brushstrokes, impressionist masterpiece",
    "watercolor":   "{p}, watercolor painting, soft washes, paper texture, artistic",
    "ghibli":       "{p}, Studio Ghibli art style, hand-drawn, warm pastel colors, whimsical",
    "3d-render":    "{p}, 3D render, octane render, photorealistic, studio lighting, CGI",
    "digital-art":  "{p}, digital art, concept art, highly detailed, trending on ArtStation",
    "portrait":     "{p}, professional portrait photography, bokeh, golden hour lighting",
    "fantasy":      "{p}, epic fantasy art, magical, intricate details, dramatic atmosphere",
}

def build_prompt(prompt: str, style: str = "realistic") -> str:
    template = STYLES.get(style, "{p}, photorealistic, 4k ultra HD, high quality, sharp focus")
    return template.replace("{p}", prompt)

# ── FLUX API ───────────────────────────────────────────────────────────────────
async def call_flux(prompt: str) -> str:
    """Returns base64 image string. Raises Exception on failure."""
    url = f"{HF_BASE}/{FLUX_MODEL}"
    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json",
        "Accept": "image/jpeg,image/png,*/*",
    }
    payload = {
        "inputs": prompt,
        "parameters": {"num_inference_steps": 4, "guidance_scale": 3.5}
    }
    async with httpx.AsyncClient(timeout=120) as client:
        res = await client.post(url, headers=headers, json=payload)

    if res.status_code not in (200, 201):
        raise Exception(f"FLUX_FAIL: HTTP {res.status_code} — {res.text[:200]}")

    return base64.b64encode(res.content).decode()

# ── Google Imagen API ──────────────────────────────────────────────────────────
async def call_imagen(prompt: str) -> str:
    """Returns base64 image string. Raises Exception on failure."""
    payload = {
        "instances": [{"prompt": prompt}],
        "parameters": {"sampleCount": 1, "aspectRatio": "1:1"}
    }
    async with httpx.AsyncClient(timeout=120) as client:
        res = await client.post(IMAGEN_URL, json=payload)

    if res.status_code != 200:
        raise Exception(f"IMAGEN_FAIL: HTTP {res.status_code} — {res.text[:200]}")

    data = res.json()
    b64  = data.get("predictions", [{}])[0].get("bytesBase64Encoded")
    if not b64:
        raise Exception("IMAGEN_FAIL: No image in response")

    return b64

# ── Smart Generate: FLUX → Imagen Fallback ────────────────────────────────────
async def generate_image(prompt: str) -> dict:
    """Try FLUX first, fallback to Imagen. Returns {imageBase64, source}"""
    try:
        print(f"[FLUX] Generating: {prompt[:60]}...")
        b64 = await call_flux(prompt)
        print("[FLUX] ✅ Success")
        return {"imageBase64": b64, "source": "FLUX"}
    except Exception as e:
        print(f"[FLUX] ❌ Failed: {e} → Trying Imagen...")

    try:
        b64 = await call_imagen(prompt)
        print("[IMAGEN] ✅ Success")
        return {"imageBase64": b64, "source": "IMAGEN"}
    except Exception as e2:
        raise Exception(f"Both APIs failed: {e2}")

# ── Request Models ─────────────────────────────────────────────────────────────
class GenerateRequest(BaseModel):
    prompt: str
    style: str = "realistic"
    deviceId: str

class EditRequest(BaseModel):
    prompt: str
    deviceId: str

# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
def health():
    return {
        "status": "online",
        "service": "SnapVision AI Server (Python)",
        "version": "1.0.0",
        "hf_token":    "✅ Set" if HF_TOKEN    else "❌ Missing!",
        "google_key":  "✅ Set" if GOOGLE_API_KEY else "❌ Missing!",
        "rate_limit":  f"{MAX_PER_DAY} images/user/day",
        "endpoints": ["/api/generate", "/api/edit", "/api/usage/{deviceId}"]
    }

@app.post("/api/generate")
async def generate(req: GenerateRequest):
    # Rate limit check
    result = check_and_increment(req.deviceId)
    if not result["allowed"]:
        raise HTTPException(
            status_code=429,
            detail={
                "error": "Daily limit reach ho gayi!",
                "message": f"Aap kal {MAX_PER_DAY} aur images bana sakte hain!",
                "remaining": 0
            }
        )

    try:
        styled_prompt = build_prompt(req.prompt, req.style)
        image_data    = await generate_image(styled_prompt)
        return {
            "success":     True,
            "imageBase64": image_data["imageBase64"],
            "source":      image_data["source"],
            "remaining":   result["remaining"]
        }
    except Exception as e:
        print(f"[ERROR] {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/edit")
async def edit(req: EditRequest):
    # Rate limit check
    result = check_and_increment(req.deviceId)
    if not result["allowed"]:
        raise HTTPException(
            status_code=429,
            detail={
                "error": "Daily limit reach ho gayi!",
                "message": f"Aap kal {MAX_PER_DAY} aur edits kar sakte hain!",
                "remaining": 0
            }
        )

    try:
        enhanced = f"{req.prompt}, high quality, photorealistic, 4k, detailed, sharp focus"
        image_data = await generate_image(enhanced)
        return {
            "success":     True,
            "imageBase64": image_data["imageBase64"],
            "source":      image_data["source"],
            "remaining":   result["remaining"]
        }
    except Exception as e:
        print(f"[ERROR] {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/usage/{device_id}")
def usage(device_id: str):
    today = str(date.today())
    u     = user_usage.get(device_id)
    used  = u["count"] if (u and u["date"] == today) else 0
    return {
        "deviceId":  device_id,
        "used":      used,
        "remaining": max(0, MAX_PER_DAY - used),
        "limit":     MAX_PER_DAY,
        "resetsAt":  "midnight (daily)"
    }

# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 7860))  # HuggingFace Spaces uses 7860
    print(f"\n🚀 SnapVision AI Server (Python) starting on port {port}")
    print(f"🔑 HF Token:    {'✅ Set' if HF_TOKEN    else '❌ Missing!'}")
    print(f"🔑 Google Key:  {'✅ Set' if GOOGLE_API_KEY else '❌ Missing!'}")
    print(f"⚡ Rate limit:  {MAX_PER_DAY} images/user/day\n")
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
