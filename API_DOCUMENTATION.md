# 📡 REST API Documentation
## Robusta Coffee Leaf Disease Detection & Diagnosis AI Service

This document defines the REST API specification for integrating the **Robusta Coffee Leaf AI** neural diagnostic engine into external mobile apps, automated drone surveillance workflows, web clients, and IoT farm sensors.

---

### 🌐 1. Base URL & Service Information

| Parameter | Local Development | Cloud Deployment |
| :--- | :--- | :--- |
| **Base URL** | `http://localhost:8000` | `https://<your-domain>/api/v1` |
| **Protocol** | HTTP / HTTPS | HTTPS |
| **Data Format** | JSON (`application/json`) | JSON (`application/json`) |
| **Image Ingestion** | `multipart/form-data` | `multipart/form-data` |
| **Interactive Docs** | `http://localhost:8000/docs` (Swagger UI) | `https://<your-domain>/docs` |

---

### 📋 2. Endpoints Overview

| Method | Endpoint | Description | Auth Required |
| :--- | :--- | :--- | :---: |
| `GET` | `/api/v1/health` | Service health check and loaded model telemetry | No |
| `GET` | `/api/v1/classes` | Returns supported disease classes and scientific metadata | No |
| `POST` | `/api/v1/predict` | Uploads a leaf image and returns diagnosis and IPM prescription | Optional |

---

### 🔍 3. Endpoint Specifications

#### `GET /api/v1/health`
Checks whether the diagnostic service is online and reports system telemetry.

**Response (`200 OK`):**
```json
{
  "status": "healthy",
  "service": "Robusta Coffee Leaf AI Diagnostic API",
  "version": "2.4.0",
  "model": {
    "filename": "coffee_disease_model.keras",
    "architecture": "MobileNetV2 (Transfer Learning)",
    "input_shape": [224, 224, 3],
    "loaded": true
  },
  "supported_crops": ["Coffea canephora (Robusta Coffee)"],
  "timestamp": "2026-11-29T12:30:00Z"
}
```

---

#### `GET /api/v1/classes`
Lists all target pathology categories, pathogens, and threat severity tiers.

**Response (`200 OK`):**
```json
{
  "classes": [
    {
      "index": 0,
      "label": "healthy",
      "display_name": "Healthy Robusta Foliage",
      "pathogen": "None",
      "threat_level": "Minimal",
      "symptoms": "Clean, symptom-free leaf blade with uniform emerald chlorophyll."
    },
    {
      "index": 1,
      "label": "mites",
      "display_name": "Red Spider Mite Infestation",
      "pathogen": "Oligonychus coffeae",
      "threat_level": "Elevated",
      "symptoms": "Upper leaf bronzing, chlorotic speckling, and sap depletion."
    },
    {
      "index": 2,
      "label": "rust",
      "display_name": "Coffee Leaf Rust",
      "pathogen": "Hemileia vastatrix",
      "threat_level": "Critical",
      "symptoms": "Yellow-orange powdery pustules on underside causing severe defoliation."
    }
  ]
}
```

---

#### `POST /api/v1/predict`
Uploads a coffee leaf photo and performs real-time neural inference.

**Headers:**
```http
Content-Type: multipart/form-data
```

**Request Parameters:**
| Parameter | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `file` | `binary` (Image) | Yes | Coffee leaf photo (`.jpg`, `.jpeg`, `.png`, `.webp`). Recommended resolution: $\ge 224 \times 224$ px. |

**Success Response (`200 OK`):**
```json
{
  "success": true,
  "specimen": {
    "filename": "leaf_sample_01.jpg",
    "dimensions": [1080, 1920],
    "aspect_ratio": 0.56,
    "sharpness_index": 78.4,
    "quality_verdict": "Optimal"
  },
  "diagnosis": {
    "predicted_class": "rust",
    "display_name": "Coffee Leaf Rust",
    "pathogen": "Hemileia vastatrix",
    "threat_level": "Critical (High Defoliation Threat)",
    "confidence_score": 0.9952,
    "confidence_percentage": "99.52%",
    "inference_latency_ms": 44.8,
    "low_confidence_flag": false
  },
  "probability_distribution": {
    "healthy": 0.0031,
    "mites": 0.0017,
    "rust": 0.9952
  },
  "agronomic_prescription": {
    "immediate_action": "Apply protective copper-based fungicide (Copper Oxychloride 50% WP @ 2.5–3.0 g/L) or curative systemic triazole (Cyproconazole / Triadimefon) if incidence exceeds 5%.",
    "cultural_management": [
      "Sanitize infected branches and fallen leaf litter; bury or incinerate away from plantation rows.",
      "Prune shade trees to improve airflow and reduce micro-humidity duration below 80% on lower leaves.",
      "Apply potassium and calcium foliar feeds to strengthen leaf cuticle resistance against germ tube penetration."
    ],
    "monitoring_protocol": "Inspect abaxial leaf surfaces every 7 days during warm, rainy cycles; initiate protective spray at onset of monsoon rains."
  },
  "timestamp": "2026-11-29T12:30:45Z"
}
```

---

### 🚨 4. Error Codes & Handling

| Status Code | Error Key | Cause | Remediation |
| :---: | :--- | :--- | :--- |
| `400 Bad Request` | `INVALID_IMAGE` | File payload is corrupt or unreadable by PIL | Ensure the file is a valid JPEG/PNG image. |
| `415 Unsupported Type` | `UNSUPPORTED_MEDIA` | File extension is not an image (e.g. `.pdf`, `.mp4`) | Submit only `.jpg`, `.jpeg`, `.png`, or `.webp`. |
| `422 Unprocessable` | `MISSING_PAYLOAD` | Form-data field `file` was omitted | Provide the multipart file in the `file` field. |
| `500 Server Error` | `MODEL_INFERENCE_FAIL` | Internal neural network execution error | Check host GPU/CPU memory and model checkpoint. |

**Error Response Format:**
```json
{
  "success": false,
  "error": {
    "code": "INVALID_IMAGE",
    "message": "Uploaded file could not be decoded as an image. Please verify file integrity."
  },
  "timestamp": "2026-11-29T12:31:00Z"
}
```

---

### 💻 5. Integration Code Snippets

#### A. Python (`requests`)
```python
import requests

url = "http://localhost:8000/api/v1/predict"
image_path = "test_samples/sample_rust_1.jpg"

with open(image_path, "rb") as f:
    files = {"file": (image_path, f, "image/jpeg")}
    response = requests.post(url, files=files)

data = response.json()
print(f"Pathology: {data['diagnosis']['display_name']}")
print(f"Confidence: {data['diagnosis']['confidence_percentage']}")
print(f"Immediate Action: {data['agronomic_prescription']['immediate_action']}")
```

#### B. cURL (Command Line)
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@test_samples/sample_rust_1.jpg"
```

#### C. JavaScript (Fetch API / Node.js / React)
```javascript
const formData = new FormData();
formData.append("file", fileInputElement.files[0]);

const response = await fetch("http://localhost:8000/api/v1/predict", {
  method: "POST",
  body: formData
});

const report = await response.json();
console.log("Diagnosed Disease:", report.diagnosis.display_name);
console.log("Confidence:", report.diagnosis.confidence_percentage);
```
