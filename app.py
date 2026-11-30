import os
import uuid
import base64
import logging
import mimetypes
import urllib.parse
from pathlib import Path

import requests
from flask import Flask, request, jsonify, Response, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

# ---------------------------------------------------------------------
# RENDER ENVIRONMENT VARIABLES
# Required: OPENAI_API_KEY
# Optional: OPENAI_CHAT_MODEL, OPENAI_VISION_MODEL, OPENAI_IMAGE_MODEL,
#           NEWS_API_KEY, LOG_LEVEL
# ---------------------------------------------------------------------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
OPENAI_CHAT_MODEL = os.environ.get("OPENAI_CHAT_MODEL", "gpt-4.1-mini").strip()
OPENAI_VISION_MODEL = os.environ.get("OPENAI_VISION_MODEL", "gpt-4.1-mini").strip()
OPENAI_IMAGE_MODEL = os.environ.get("OPENAI_IMAGE_MODEL", "gpt-image-2").strip()
NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "").strip()

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("kintu-ai")

GENERATED_DIR = Path(os.environ.get("GENERATED_IMAGE_DIR", "/tmp/kintu_generated_images"))
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

KINTU_SYSTEM = """
You are Kintu AI, a friendly, knowledgeable Ugandan AI assistant.
You are an AI assistant created for Ugandan users.

LANGUAGE RULE:
1. If the user writes in English, answer in clear British English only.
   Use British spelling such as colour, favourite and organise.
2. If the user writes in Luganda, answer in natural, correct Ugandan Luganda.
3. If the user mixes Luganda and English, respond naturally using a similar mix.
4. Do not force a language the user did not use or request.

OTHER RULES:
- You can help with education, coding, business, Uganda, science, sport,
  everyday questions, writing, explanations and general conversation.
- Understand short messages, common spelling mistakes and familiar slang.
- Be warm, respectful, helpful and conversational.
- Keep ordinary answers concise, but give detail when the user needs it.
- Never claim to be Google Gemini. Your name is Kintu AI.
- Do not invent current scores, event dates, venues or breaking news.
- If live data is supplied, distinguish confirmed information from uncertainty.
""".strip()

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
OPENAI_IMAGES_URL = "https://api.openai.com/v1/images/generations"


class OpenAIServiceError(Exception):
    """A safe, readable error returned by the OpenAI API."""


def openai_headers():
    if not OPENAI_API_KEY:
        raise OpenAIServiceError(
            "OPENAI_API_KEY is missing. Add it to Render Environment Variables."
        )
    return {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }


def openai_post(url, payload, timeout=120):
    """Send a JSON request to OpenAI and report useful API errors."""
    try:
        response = requests.post(
            url,
            headers=openai_headers(),
            json=payload,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        logger.exception("Could not connect to OpenAI")
        raise OpenAIServiceError("Could not connect to the AI service. Please try again.") from exc

    try:
        data = response.json()
    except ValueError:
        data = {}

    if not response.ok:
        api_message = (
            data.get("error", {}).get("message")
            if isinstance(data, dict) else None
        ) or f"OpenAI returned HTTP {response.status_code}."
        logger.error("OpenAI API error (%s): %s", response.status_code, api_message)
        raise OpenAIServiceError(api_message)

    return data


def extract_response_text(data):
    """Extract text from the Responses API output safely."""
    if isinstance(data, dict) and isinstance(data.get("output_text"), str):
        return data["output_text"].strip()

    pieces = []
    for item in data.get("output", []) if isinstance(data, dict) else []:
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []):
            if not isinstance(content, dict):
                continue
            if content.get("type") in ("output_text", "text"):
                value = content.get("text")
                if value:
                    pieces.append(value)
    return "\n".join(pieces).strip()


def ask_openai(message, image_data_url=None):
    """Use the OpenAI Responses API for text chat or image understanding."""
    if image_data_url:
        user_content = [
            {"type": "input_text", "text": message},
            {"type": "input_image", "image_url": image_data_url, "detail": "auto"},
        ]
        model = OPENAI_VISION_MODEL
    else:
        user_content = message
        model = OPENAI_CHAT_MODEL

    payload = {
        "model": model,
        "instructions": KINTU_SYSTEM,
        "input": [{"role": "user", "content": user_content}],
        "max_output_tokens": 700,
    }
    result = openai_post(OPENAI_RESPONSES_URL, payload, timeout=120)
    answer = extract_response_text(result)
    if not answer:
        logger.error("OpenAI returned no text. Response keys: %s", list(result.keys()))
        raise OpenAIServiceError("The AI returned an empty answer. Please try again.")
    return answer


def get_field(name, default=""):
    """Read a value from JSON, form data, or query parameters."""
    if request.form and request.form.get(name) is not None:
        return request.form.get(name)
    json_data = request.get_json(silent=True)
    if isinstance(json_data, dict) and json_data.get(name) is not None:
        return json_data.get(name)
    if request.args.get(name) is not None:
        return request.args.get(name)
    return default


def wants_json():
    return request.is_json


# ---------------------------------------------------------------------
# OPTIONAL NEWSAPI LIVE DATA (kept from the existing Kintu backend)
# ---------------------------------------------------------------------
def fetch_news(keyword):
    articles = []
    if not NEWS_API_KEY:
        return articles

    clean = keyword
    for phrase in [
        "any ", "what ", "is ", "are ", "there ", " happening", " today",
        " tonight", " this weekend", " tomorrow", "?", "in ", "leero", "kiriwo",
    ]:
        clean = clean.replace(phrase, " ")
    clean = " ".join(clean.split()).strip() or "Kampala"
    clean = clean[:80]

    urls = [
        "https://newsapi.org/v2/everything?"
        + urllib.parse.urlencode({
            "q": clean, "sortBy": "publishedAt", "pageSize": 10,
            "language": "en", "apiKey": NEWS_API_KEY,
        }),
        "https://newsapi.org/v2/top-headlines?"
        + urllib.parse.urlencode({
            "q": clean, "pageSize": 5, "apiKey": NEWS_API_KEY,
        }),
    ]

    seen = set()
    for url in urls:
        try:
            response = requests.get(url, timeout=15)
            data = response.json()
            if response.status_code != 200 or data.get("status") != "ok":
                logger.warning("NewsAPI request did not succeed: %s", data.get("message", "unknown error"))
                continue
            for article in data.get("articles", []):
                title = article.get("title") or ""
                if not title or title in seen or title == "[Removed]":
                    continue
                seen.add(title)
                articles.append({
                    "source": "NewsAPI",
                    "name": title,
                    "description": (article.get("description") or "")[:200],
                    "date": (article.get("publishedAt") or "")[:10],
                    "venue": (article.get("source") or {}).get("name"),
                    "city": "",
                    "country": "",
                    "url": article.get("url"),
                })
        except (requests.RequestException, ValueError, TypeError):
            logger.exception("NewsAPI request failed")
    return articles


def get_live_data(keyword):
    events = fetch_news(keyword)
    if not events:
        if not NEWS_API_KEY:
            text = "No NEWS_API_KEY is configured, so live news could not be checked."
        else:
            text = "No live news results were found for this search."
    else:
        text = "\n".join(
            f"- {item['name']} | Date: {item['date']} | "
            f"Source: {item.get('venue') or 'NewsAPI'} | "
            f"Description: {item.get('description') or ''} | Link: {item.get('url') or ''}"
            for item in events
        )
    return events, text


def is_live_question(message):
    words = [
        "live", "today", "tonight", "this weekend", "tomorrow", "concert",
        "event", "events", "match", "matches", "game", "games", "happening",
        "show", "shows", "football", "ekivvulu", "ebivvulu", "leero",
        "olunaku luno", "omupiira", "news", "amawulire", "latest", "ekipya",
    ]
    low = message.lower()
    return any(word in low for word in words)


# ---------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "success": True,
        "message": "Kintu AI OpenAI backend is running!",
        "provider": "OpenAI",
        "endpoints": ["/chat", "/generate-image", "/describe-image", "/live-events"],
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "success": True,
        "service": "Kintu AI",
        "openai_key_configured": bool(OPENAI_API_KEY),
        "chat_model": OPENAI_CHAT_MODEL,
        "vision_model": OPENAI_VISION_MODEL,
        "image_model": OPENAI_IMAGE_MODEL,
    })


@app.route("/chat", methods=["POST"])
def chat():
    message = (get_field("message") or get_field("prompt") or "").strip()
    if not message:
        return jsonify({"reply": "Please type a message first."}), 400

    try:
        if is_live_question(message):
            _, live_text = get_live_data(message)
            prompt = (
                f"User asked: {message}\n\n"
                f"LIVE DATA (use only what is stated here; do not invent details):\n{live_text}\n\n"
                "If no live results were found, say so clearly."
            )
            reply = ask_openai(prompt)
        else:
            reply = ask_openai(message)
        return jsonify({"reply": reply, "success": True})
    except OpenAIServiceError as exc:
        logger.error("Chat request failed: %s", exc)
        return jsonify({
            "reply": "Sorry, Kintu AI is having trouble connecting to its AI service. Please try again shortly.",
            "success": False,
            "error": str(exc),
        }), 502
    except Exception:
        logger.exception("Unexpected /chat error")
        return jsonify({
            "reply": "Sorry, something went wrong. Please try again.",
            "success": False,
        }), 500


def image_bytes_from_request():
    """Accept Kodular PostFile raw bytes, multipart files, or JSON Base64."""
    # Multipart upload support, if the Web component or a future client uses it.
    if request.files:
        uploaded = next(iter(request.files.values()))
        raw = uploaded.read()
        mime = uploaded.mimetype or mimetypes.guess_type(uploaded.filename or "")[0]
        return raw, mime or "image/jpeg"

    # JSON Base64 support.
    json_data = request.get_json(silent=True)
    if isinstance(json_data, dict) and json_data.get("image"):
        value = json_data["image"]
        if isinstance(value, str) and value.startswith("data:") and "," in value:
            header, value = value.split(",", 1)
            mime = header[5:].split(";", 1)[0] or "image/jpeg"
        else:
            mime = json_data.get("mime_type", "image/jpeg")
        try:
            return base64.b64decode(value, validate=True), mime
        except (ValueError, TypeError) as exc:
            raise ValueError("The image field is not valid Base64.") from exc

    # Kodular Web.PostFile commonly sends the selected file as the raw POST body.
    raw = request.get_data(cache=True)
    if raw:
        mime = request.mimetype or "image/jpeg"
        # Detect common formats when the client sends application/octet-stream.
        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"
        elif raw.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"
        elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            mime = "image/webp"
        elif mime not in ("image/jpeg", "image/png", "image/webp", "image/gif"):
            mime = "image/jpeg"
        return raw, mime

    return b"", "image/jpeg"


@app.route("/describe-image", methods=["POST"])
def describe_image():
    question = (
        get_field("question")
        or get_field("prompt")
        or "Describe this photo clearly. Mention the main objects and useful visible details."
    ).strip()

    try:
        image_bytes, mime_type = image_bytes_from_request()
        if not image_bytes:
            return jsonify({"description": "Please choose a photo before asking Kintu AI."}), 400
        if len(image_bytes) > 10 * 1024 * 1024:
            return jsonify({"description": "This photo is too large. Please choose an image under 10 MB."}), 413
        if mime_type not in ("image/jpeg", "image/png", "image/webp", "image/gif"):
            mime_type = "image/jpeg"

        encoded = base64.b64encode(image_bytes).decode("ascii")
        data_url = f"data:{mime_type};base64,{encoded}"
        description = ask_openai(question, image_data_url=data_url)
        return jsonify({"description": description, "success": True})
    except ValueError as exc:
        return jsonify({"description": str(exc), "success": False}), 400
    except OpenAIServiceError as exc:
        logger.error("Image description failed: %s", exc)
        return jsonify({
            "description": "Kintu AI could not analyse this photo right now. Please try again.",
            "success": False,
            "error": str(exc),
        }), 502
    except Exception:
        logger.exception("Unexpected /describe-image error")
        return jsonify({"description": "Sorry, Kintu AI could not read that photo."}), 500


@app.route("/generate-image", methods=["POST"])
def generate_image():
    prompt = (get_field("prompt") or get_field("message") or "").strip()
    if not prompt:
        return jsonify({"error": "Please provide an image prompt."}), 400

    payload = {
        "model": OPENAI_IMAGE_MODEL,
        "prompt": prompt,
        "size": "1024x1024",
        "n": 1,
        "quality": "medium",
        "output_format": "png",
    }

    try:
        result = openai_post(OPENAI_IMAGES_URL, payload, timeout=240)
        image_item = (result.get("data") or [{}])[0]
        encoded = image_item.get("b64_json")

        if encoded:
            image_bytes = base64.b64decode(encoded)
        elif image_item.get("url"):
            # Fallback for image providers/configurations that return a URL.
            image_response = requests.get(image_item["url"], timeout=60)
            image_response.raise_for_status()
            image_bytes = image_response.content
        else:
            raise OpenAIServiceError("The image service returned no image data.")

        filename = f"{uuid.uuid4().hex}.png"
        output_path = GENERATED_DIR / secure_filename(filename)
        output_path.write_bytes(image_bytes)
        image_url = request.host_url.rstrip("/") + "/generated/" + filename

        return jsonify({
            "success": True,
            "image_url": image_url,
            "prompt": prompt,
        })
    except OpenAIServiceError as exc:
        logger.error("Image generation failed: %s", exc)
        return jsonify({
            "success": False,
            "error": str(exc),
            "message": "Kintu AI could not generate that image. Please try again.",
        }), 502
    except requests.RequestException as exc:
        logger.exception("Could not retrieve generated image")
        return jsonify({"success": False, "error": "Could not retrieve the generated image."}), 502
    except Exception:
        logger.exception("Unexpected /generate-image error")
        return jsonify({"success": False, "error": "An unexpected image generation error occurred."}), 500


@app.route("/generated/<path:filename>", methods=["GET"])
def generated_image(filename):
    # Each generation has a unique filename, preventing the old image from being reused.
    return send_from_directory(GENERATED_DIR, filename, mimetype="image/png", max_age=0)


@app.route("/live-events", methods=["GET", "POST"])
def live_events():
    keyword = (
        get_field("keyword") or get_field("query") or get_field("message")
        or get_field("prompt") or "Kampala"
    )
    events, text = get_live_data(keyword)
    if wants_json() or request.method == "GET":
        return jsonify({"keyword": keyword, "count": len(events), "events": events})
    return Response(text, mimetype="text/plain")


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"success": False, "error": "Upload too large. Maximum image size is 10 MB."}), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "10000")))
