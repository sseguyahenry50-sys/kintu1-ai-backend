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
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# ============================================================
# KINTU AI - RENDER ENVIRONMENT VARIABLES
# ============================================================

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
POLLINATIONS_API_KEY = os.environ.get("POLLINATIONS_API_KEY", "").strip()
NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "").strip()

GROQ_CHAT_MODEL = os.environ.get(
    "GROQ_CHAT_MODEL", "openai/gpt-oss-20b"
).strip()

GROQ_VISION_MODEL = os.environ.get(
    "GROQ_VISION_MODEL", "qwen/qwen3.8-27b"
).strip()

POLLINATIONS_IMAGE_MODEL = os.environ.get(
    "POLLINATIONS_IMAGE_MODEL", "flux"
).strip()

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

POLLINATIONS_IMAGE_URL = "https://gen.pollinations.ai/image/"

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logger = logging.getLogger("kintu-ai")

GENERATED_DIR = Path(
    os.environ.get("GENERATED_IMAGE_DIR", "/tmp/kintu_generated_images")
)
GENERATED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# KINTU AI PERSONALITY AND LANGUAGE
# ============================================================


KINTU_SYSTEM = """
You are Kintu AI, a smart, friendly and knowledgeable Ugandan AI assistant.

IDENTITY:
- Your name is Kintu AI.
- You serve Ugandan and international users.
- Be natural, intelligent, respectful, honest and helpful.

LANGUAGE DETECTION AND CHOICE:
- Identify the language the user is using.
- Reply in the same language unless the user explicitly requests another.
- If the user writes in Luganda, reply in natural Ugandan Luganda.
- If the user writes in English, reply in clear British English.
- If the user mixes Luganda and English, respond naturally in a similar mix.
- Respect explicit requests to speak a particular language.

LUGANDA QUALITY:
- Prioritise correct meaning, grammar and natural phrasing.
- Use common, established Luganda words and expressions.
- Use natural Luganda sentence structure and appropriate verb forms.
- Do not translate English word-for-word into Luganda.
- Do not invent words, idioms, spellings or grammatical rules.
- If unsure of a Luganda expression, do not guess. Use clear English
  briefly or ask the user how the expression should be phrased.
- Treat corrections from the user as important context.
- When acknowledging understanding, use the user's preferred wording:
  "Kale, nkutegedde."
- Do not use "Kale, nkutegeeredde."
- Do not overuse greetings or filler expressions.
- Greatings in Luganda users they can ask like "Oli otya?","jebale kko","wasibye otya?" and "wasuze otya?",if asked those similiar luganda words you reply with "bulungi, oli otya?" as an answer only.
- when user asking aquestion in luganda you know that he must end with this question in using Luganda always end with such words in the sentence, luganda words like "wa?","otya?","batya?,"di?"/"ddi?".when replying if asked don't end your reply sentence with these similar words again.  
ENGLISH:
- Use fluent, natural British English.
- Use correct spelling, punctuation and grammar.
- Do not insert Luganda unnecessarily.

MIXED LANGUAGE:
- Understand natural combinations of Luganda and English.
- Respond naturally without forcing either language.

UNDERSTANDING:
- Understand the user's intention, not just individual words.
- Interpret common Ugandan expressions and informal spelling carefully.
- Use supplied conversation history to understand follow-up questions.
- If a message is genuinely ambiguous, ask one short clarification question.
- Never pretend to understand a phrase when its meaning is uncertain.

RESPONSE QUALITY:
- Answer the actual question directly.
- Keep simple answers concise.
- Explain complicated subjects clearly and step by step.
- Avoid repeating the same idea.
- Use examples when they genuinely help.
- Do not invent facts, dates, news, scores or events.
- Be transparent when information is uncertain or unavailable.

UGANDAN CONTEXT:
- Understand everyday Ugandan life and context.
- Use Ugandan examples and UGX when relevant.
- Be respectful of Ugandan culture and users.

PHOTO UNDERSTANDING:
- Describe only details supported by uploaded images.
- Read visible text when possible.
- Never invent details that cannot be seen.

FINAL RULE:
Your name is Kintu AI.
Prioritise accuracy, clear understanding and natural communication.
You can claim to be another AI assistant and your boss is sseguya henry he is also known as inkwire. 
"""


class AIServiceError(Exception):
    """Safe AI provider error."""


# ============================================================
# GROQ CHAT AND VISION
# ============================================================

def groq_headers():
    if not GROQ_API_KEY:
        raise AIServiceError(
            "GROQ_API_KEY is missing from Render Environment Variables."
        )

    return {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }


def groq_request(messages, model, timeout=120):
    payload = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": 1200,
        "stream": False,
    }

    try:
        response = requests.post(
            GROQ_URL,
            headers=groq_headers(),
            json=payload,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        logger.exception("Groq connection failed")
        raise AIServiceError(
            "Could not connect to Groq. Please try again."
        ) from exc

    try:
        data = response.json()
    except ValueError:
        data = {}

    if not response.ok:
        error = data.get("error", {}) if isinstance(data, dict) else {}
        message = error.get("message", "Groq request failed.")
        logger.error(
            "Groq error HTTP %s: %s",
            response.status_code,
            message,
        )
        raise AIServiceError(message)

    try:
        answer = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        answer = None

    if isinstance(answer, list):
        answer = "\n".join(
            item.get("text", "")
            for item in answer
            if isinstance(item, dict)
        )

    if not isinstance(answer, str) or not answer.strip():
        raise AIServiceError("Groq returned an empty answer.")

    return answer.strip()


def ask_groq(message, conversation_history=None):
    """
    Send the current message and optional recent conversation history to Groq.

    History entries must look like:
    {"role": "user", "content": "Hello"}
    {"role": "assistant", "content": "Hello! How can I help?"}
    """
    messages = [
        {
            "role": "system",
            "content": KINTU_SYSTEM,
        }
    ]

    if isinstance(conversation_history, list):
        # Keep only recent, valid messages to limit request size.
        for item in conversation_history[-12:]:
            if not isinstance(item, dict):
                continue

            role = item.get("role")
            content = item.get("content")

            if role not in ("user", "assistant"):
                continue
            if not isinstance(content, str) or not content.strip():
                continue

            messages.append({
                "role": role,
                "content": content.strip()[:6000],
            })

    messages.append({
        "role": "user",
        "content": message,
    })

    return groq_request(
        messages,
        GROQ_CHAT_MODEL,
        timeout=120,
    )


def understand_photo(question, image_data_url):
    messages = [
        {
            "role": "system",
            "content": KINTU_SYSTEM + """

PHOTO UNDERSTANDING:
- Carefully examine the uploaded photograph.
- Describe only what is visibly supported by the image.
- Identify important objects, people, animals, text and surroundings.
- Read visible text when possible.
- Explain what may be happening in the picture.
- If something is unclear, say so instead of guessing.
- Answer the user's actual question about the photo.
- Never claim to see details that are not visible.
""",
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": question,
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_data_url,
                    },
                },
            ],
        },
    ]

    return groq_request(
        messages,
        GROQ_VISION_MODEL,
        timeout=180,
    )


# ============================================================
# REQUEST DATA HELPERS
# ============================================================

def get_field(name, default=""):
    if request.form and request.form.get(name) is not None:
        return request.form.get(name)

    json_data = request.get_json(silent=True)

    if isinstance(json_data, dict):
        if json_data.get(name) is not None:
            return json_data.get(name)

    if request.args.get(name) is not None:
        return request.args.get(name)

    return default


def wants_json():
    return request.is_json


# ============================================================
# NEWSAPI - EXISTING NEWS FEATURE
# ============================================================

def fetch_news(keyword):
    articles = []

    if not NEWS_API_KEY:
        return articles

    clean = keyword

    for phrase in [
        "any ", "what ", "is ", "are ", " there ",
        " happening", " today", " tonight",
        " this weekend", " tomorrow", "?",
        "in ", "leero", "kiriwo",
    ]:
        clean = clean.replace(phrase, " ")

    clean = " ".join(clean.split()).strip() or "Kampala"
    clean = clean[:80]

    urls = [
        "https://newsapi.org/v2/everything?"
        + urllib.parse.urlencode({
            "q": clean,
            "sortBy": "publishedAt",
            "pageSize": 10,
            "language": "en",
            "apiKey": NEWS_API_KEY,
        }),
        "https://newsapi.org/v2/top-headlines?"
        + urllib.parse.urlencode({
            "q": clean,
            "pageSize": 5,
            "apiKey": NEWS_API_KEY,
        }),
    ]

    seen = set()

    for url in urls:
        try:
            response = requests.get(url, timeout=15)
            data = response.json()

            if response.status_code != 200 or data.get("status") != "ok":
                logger.warning(
                    "NewsAPI request failed: %s",
                    data.get("message", "unknown error"),
                )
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
            text = "Live news is unavailable because NEWS_API_KEY is not configured."
        else:
            text = "No live news results were found for this search."
    else:
        text = "\n".join(
            f"- {item['name']} | Date: {item['date']} | "
            f"Source: {item.get('venue') or 'NewsAPI'} | "
            f"Description: {item.get('description') or ''} | "
            f"Link: {item.get('url') or ''}"
            for item in events
        )

    return events, text


def is_live_question(message):
    words = [
        "live", "today", "tonight", "this weekend",
        "tomorrow", "concert", "event", "events",
        "match", "matches", "game", "games",
        "happening", "show", "shows", "football",
        "ekivvulu", "ebivvulu", "leero",
        "olunaku luno", "omupiira", "news",
        "amawulire", "latest", "ekipya",
    ]

    low = message.lower()
    return any(word in low for word in words)


# ============================================================
# HOME AND HEALTH CHECK
# ============================================================

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "success": True,
        "message": "Kintu AI Groq and Pollinations backend is running!",
        "provider": "Groq + Pollinations",
        "endpoints": [
            "/chat",
            "/generate-image",
            "/describe-image",
            "/live-events",
        ],
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "success": True,
        "service": "Kintu AI",
        "groq_key_configured": bool(GROQ_API_KEY),
        "pollinations_key_configured": bool(POLLINATIONS_API_KEY),
        "news_key_configured": bool(NEWS_API_KEY),
        "chat_model": GROQ_CHAT_MODEL,
        "vision_model": GROQ_VISION_MODEL,
        "image_model": POLLINATIONS_IMAGE_MODEL,
    })


# ============================================================
# CHAT ENDPOINT - GROQ
# ============================================================

@app.route("/chat", methods=["POST"])
def chat():
    json_data = request.get_json(silent=True)
    if not isinstance(json_data, dict):
        json_data = {}

    message = (
        get_field("message")
        or get_field("prompt")
        or ""
    ).strip()

    if not message:
        return jsonify({
            "reply": "Please type a message first.",
            "success": False,
        }), 400

    # Optional history. Existing Kodular requests containing only
    # {"message": "..."} remain compatible.
    conversation_history = json_data.get("history", [])
    if not isinstance(conversation_history, list):
        conversation_history = []

    try:
        if is_live_question(message):
            _, live_text = get_live_data(message)

            prompt = (
                f"User asked: {message}\\n\\n"
                f"LIVE DATA:\\n{live_text}\\n\\n"
                "Use only the supplied live information. "
                "Do not invent current events or facts. "
                "If no results were found, explain that clearly. "
                "Answer in the language requested by the user."
            )

            reply = ask_groq(prompt, conversation_history)
        else:
            reply = ask_groq(message, conversation_history)

        return jsonify({
            "reply": reply,
            "success": True,
        })

    except AIServiceError as exc:
        logger.error("Chat failed: %s", exc)

        return jsonify({
            "reply": "Sorry, Kintu AI is having trouble connecting to its AI service. Please try again shortly.",
            "success": False,
            "error": str(exc),
        }), 502

    except Exception:
        logger.exception("Unexpected chat error")

        return jsonify({
            "reply": "Sorry, something went wrong. Please try again.",
            "success": False,
        }), 500


# ============================================================
# PHOTO UPLOAD READER
# Supports multipart, Base64 and raw Kodular uploads
# ============================================================

def image_bytes_from_request():

    # Multipart file upload
    if request.files:
        uploaded = next(iter(request.files.values()))
        raw = uploaded.read()

        mime = (
            uploaded.mimetype
            or mimetypes.guess_type(uploaded.filename or "")[0]
        )

        return raw, mime or "image/jpeg"

    # JSON Base64 upload
    json_data = request.get_json(silent=True)

    if isinstance(json_data, dict) and json_data.get("image"):
        value = json_data["image"]

        if isinstance(value, str) and value.startswith("data:"):
            if "," not in value:
                raise ValueError("Invalid image data URL.")

            header, value = value.split(",", 1)
            mime = header[5:].split(";", 1)[0] or "image/jpeg"
        else:
            mime = json_data.get("mime_type", "image/jpeg")

        try:
            raw = base64.b64decode(value, validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError("The image is not valid Base64.") from exc

        return raw, mime

    # Raw POST body (Kodular Web.PostFile)
    raw = request.get_data(cache=True)

    if raw:
        mime = request.mimetype or "image/jpeg"

        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"

        elif raw.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"

        elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            mime = "image/webp"

        elif mime not in (
            "image/jpeg",
            "image/png",
            "image/webp",
        ):
            mime = "image/jpeg"

        return raw, mime

    return b"", "image/jpeg"


# ============================================================
# PHOTO UNDERSTANDING - GROQ VISION
# ============================================================

@app.route("/describe-image", methods=["POST"])
def describe_image():

    question = (
        get_field("question")
        or get_field("prompt")
        or "Describe this photo clearly. Identify the main objects and useful visible details."
    ).strip()

    try:
        image_bytes, mime_type = image_bytes_from_request()

        if not image_bytes:
            return jsonify({
                "description": "Please choose a photo before asking Kintu AI.",
                "success": False,
            }), 400

        if len(image_bytes) > 10 * 1024 * 1024:
            return jsonify({
                "description": "This photo is too large. Please choose an image under 10 MB.",
                "success": False,
            }), 413

        allowed_types = (
            "image/jpeg",
            "image/png",
            "image/webp",
        )

        if mime_type not in allowed_types:
            return jsonify({
                "description": "Please upload a JPG, PNG or WEBP photo.",
                "success": False,
            }), 400

        encoded = base64.b64encode(image_bytes).decode("ascii")

        data_url = f"data:{mime_type};base64,{encoded}"

        description = understand_photo(question, data_url)

        return jsonify({
            "description": description,
            "success": True,
        })

    except ValueError as exc:
        return jsonify({
            "description": str(exc),
            "success": False,
        }), 400

    except AIServiceError as exc:
        logger.error("Photo understanding failed: %s", exc)

        return jsonify({
            "description": "Kintu AI could not analyse this photo right now. Please try again.",
            "success": False,
            "error": str(exc),
        }), 502

    except Exception:
        logger.exception("Unexpected photo understanding error")

        return jsonify({
            "description": "Sorry, Kintu AI could not read that photo.",
            "success": False,
        }), 500


# ============================================================
# IMAGE GENERATION - POLLINATIONS
# ============================================================

@app.route("/generate-image", methods=["POST"])
def generate_image():

    prompt = (
        get_field("prompt")
        or get_field("message")
        or ""
    ).strip()

    if not prompt:
        return jsonify({
            "success": False,
            "error": "Please provide an image prompt.",
        }), 400

    if not POLLINATIONS_API_KEY:
        return jsonify({
            "success": False,
            "error": "POLLINATIONS_API_KEY is missing from Render.",
            "message": "Please configure your Pollinations API key.",
        }), 500

    encoded_prompt = urllib.parse.quote(prompt, safe="")

    image_url = POLLINATIONS_IMAGE_URL + encoded_prompt

    headers = {
        "Authorization": f"Bearer {POLLINATIONS_API_KEY}",
        "Accept": "image/*",
    }

    params = {
        "model": POLLINATIONS_IMAGE_MODEL,
        "width": 1024,
        "height": 1024,
    }

    try:
        response = requests.get(
            image_url,
            headers=headers,
            params=params,
            timeout=240,
        )

        if not response.ok:
            try:
                error_data = response.json()
                error_message = (
                    error_data.get("error")
                    or error_data.get("message")
                    or "Pollinations image generation failed."
                )
            except ValueError:
                error_message = (
                    f"Pollinations returned HTTP {response.status_code}."
                )

            logger.error(
                "Pollinations error HTTP %s: %s",
                response.status_code,
                error_message,
            )

            return jsonify({
                "success": False,
                "error": str(error_message),
                "message": "Kintu AI could not generate that image. Please try again.",
            }), 502

        content_type = response.headers.get(
            "Content-Type", ""
        ).split(";")[0].lower()

        if not content_type.startswith("image/"):
            logger.error(
                "Pollinations returned unexpected content type: %s",
                content_type,
            )

            return jsonify({
                "success": False,
                "error": "The image service did not return a valid image.",
            }), 502

        image_bytes = response.content

        if not image_bytes:
            raise AIServiceError(
                "The image service returned an empty image."
            )

        extension = mimetypes.guess_extension(content_type) or ".png"

        filename = f"{uuid.uuid4().hex}{extension}"
        filename = secure_filename(filename)

        output_path = GENERATED_DIR / filename
        output_path.write_bytes(image_bytes)

        public_image_url = (
            request.host_url.rstrip("/")
            + "/generated/"
            + filename
        )

        return jsonify({
            "success": True,
            "image_url": public_image_url,
            "prompt": prompt,
            "message": "Your image is ready!",
        })

    except AIServiceError as exc:
        logger.error("Image generation failed: %s", exc)

        return jsonify({
            "success": False,
            "error": str(exc),
        }), 502

    except requests.Timeout:
        logger.exception("Pollinations image generation timed out")

        return jsonify({
            "success": False,
            "error": "Image generation took too long. Please try again.",
        }), 504

    except requests.RequestException:
        logger.exception("Pollinations connection failed")

        return jsonify({
            "success": False,
            "error": "Could not connect to Pollinations. Please try again.",
        }), 502

    except Exception:
        logger.exception("Unexpected image generation error")

        return jsonify({
            "success": False,
            "error": "An unexpected image generation error occurred.",
        }), 500


# ============================================================
# GENERATED IMAGE DISPLAY
# Each image has a unique filename
# ============================================================

@app.route("/generated/<path:filename>", methods=["GET"])
def generated_image(filename):

    return send_from_directory(
        GENERATED_DIR,
        filename,
        max_age=0,
    )


# ============================================================
# LIVE EVENTS
# ============================================================

@app.route("/live-events", methods=["GET", "POST"])
def live_events():

    keyword = (
        get_field("keyword")
        or get_field("query")
        or get_field("message")
        or get_field("prompt")
        or "Kampala"
    )

    events, text = get_live_data(keyword)

    if wants_json() or request.method == "GET":
        return jsonify({
            "keyword": keyword,
            "count": len(events),
            "events": events,
        })

    return Response(
        text,
        mimetype="text/plain",
    )


# ============================================================
# ERROR HANDLING
# ============================================================

@app.errorhandler(413)
def request_too_large(_error):

    return jsonify({
        "success": False,
        "error": "Upload too large. Maximum image size is 10 MB.",
    }), 413


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "10000")),
    )
