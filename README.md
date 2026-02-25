# Imagen Backend – AI Architecture Documentation

This repository contains the completely decoupled, independent Python backend serving the Imagen AI (Stable Diffusion via FastAPI).

## ⚠️ Architectural Blueprint & Constraints

This project inherently enforces a strict **Separation of Concerns (SoC)** between the frontend UI and the AI backend.

### 1. The Frontend (Not in this repo)
*   **Deployment:** The frontend UI is exclusively designed and deployed to **Netlify** (or a similar static host via GitHub).
*   **Constraint:** Netlify is a **STATIC HOSTING** platform. It **CANNOT** run Python execution environments, machine learning libraries, or expose open ports.
*   **Actionable Takeaway:** Under no circumstances should backend code or logic be deployed on Netlify.

### 2. The Backend (This repo)
*   **Deployment:** This is the AI computation unit. It **MUST** be treated as a completely separate microservice, deployed on an infrastructure capable of natively hosting heavy Python services and natively supporting **GPU Hardware Acceleration** (for Stable Diffusion).
*   **Hosting Recommendations:**
    *   [RunPod.io](https://www.runpod.io/) (Serverless GPU endpoints)
    *   [Hugging Face Spaces](https://huggingface.co/spaces) (Docker via FastAPI)
    *   Dedicated GPU VPS Providers (AWS EC2, GCP, Lambda Labs)
*   **Communication:** The static frontend will seamlessly communicate with this backend exclusively over an open HTTPS API endpoint.

---

## 🚀 Production Deployment Guidelines

When launching this backend on a cloud GPU provider, adhere to the following strict architectural rules:

### Port Configuration
In production, your hosting platform governs network traffic mapping. The backend **MUST** operate on a dynamically allocated port assigned by the provider.
*   The application gracefully fetches the port required in code by reading: `PORT = os.environ.get("PORT")`

### Handling Cross-Origin Resource Sharing (CORS)
The FastAPI server is pre-configured to safely broadcast permissive CORS headers allowing all origins (`allow_origins=["*"]`). This guarantees that your statically deployed Netlify frontend can successfully connect and pass payload data securely across domains without being blocked by modern browsers.

### Environment Variable Handshake (Frontend)
Once deployed on a valid AI infrastructure, you will be assigned a public HTTPS domain (e.g., `https://my-gpu-instance.runpod.cloud`).
Navigate strictly to your *Netlify Frontend application's* environment variables and configure it:
```env
VITE_BACKEND_API_URL=[YOUR_BACKEND_API_URL]
```
*(If this variable is missing on the frontend, the UI will safely halt and display a clear system warning: "AI backend not connected. Please configure BACKEND_API_URL.")*

---

## 📡 API Reference

This backend strictly receives input via standard HTTP protocols and safely returns **public HTTPS image URLs**.
*Note: We use `[YOUR_BACKEND_API_URL]` below to stress your dynamic generation URLs without assuming rigid defaults.*

### Generate an Image (POST - Recommended)
Best for complex parameter payloads.

```bash
curl -X POST "[YOUR_BACKEND_API_URL]/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "A futuristic city in the clouds, cyberpunk style", "negative_prompt": "blurry, low quality"}'
```

### Generate an Image (GET)
Ideal for basic query-string integrations or raw browser access via a standard link.

```bash
curl -G "[YOUR_BACKEND_API_URL]/generate" \
  --data-urlencode "prompt=A futuristic city in the clouds, cyberpunk style" \
  --data-urlencode "negative_prompt=blurry, low quality"
```

### Example JSON Format Payload Response
```json
{
  "image": "[YOUR_BACKEND_API_URL]/outputs/8f106f36-1e64-4e2a-b732-c651f472856f.png"
}
```

---

## 🖥️ Local Development Guide

*(This section is strictly for spinning up the repository on your private home workstation for rapid iteration. Do not mistake this guidance for production cloud deployment steps!)*

When working locally, you can serve the AI from your personal graphics card.

**Dependencies:**
1. A valid, modern Python version (e.g., Python 3.10+).
2. For acceptable rendering times during local testing, a discrete NVIDIA GPU is heavily recommended.

**Startup:**
```bash
# We provide a convenience script for Windows which creates standard local environments automatically
start_backend.bat
```

### Local Dev Porting Note
When run locally *without* overarching environment orchestration overriding it, the FastAPI server will securely default to `http://localhost:8000`. You can configure your local `imagen_frontend` instance's variables precisely to target this.
