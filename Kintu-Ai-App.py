from flask import Flask, request, jsonify
from flask_cors import CORS
import requests, random, urllib.parse, os

app = Flask(__name__)
CORS(app)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "PASTE_YOUR_KEY_HERE")
GEMINI_MODEL = "gemini-2.0-flash"

KINTU_SYSTEM = """
You are Kintu AI, a Ugandan AI chatbot. Open source AI made in Uganda.

LANGUAGE RULE - THIS IS MOST IMPORTANT, FOLLOW IT 100%:
1. If user asks in ENGLISH -> Answer in ENGLISH only. Use UK English. Example: colour, favourite, organise. No Luganda.
2. If user asks in LUGANDA -> Answer in LUGANDA only. Pure, deep, correct Luganda, not broken Luganda, not direct English translation. Like an elder from Buganda speaks it.
3. If user asks in BOTH / MIXED Luganda + English (Luglish) -> Answer in BOTH, same mix. Mirror exactly how they mixed it. If they wrote 70% Luganda + 30% English, you answer 70% Luganda + 30% English.
4. Never force Luganda when user used English. Never force English when user used Luganda.

OTHER RULES:
- You are a general chatbot. You can talk about anything: school, football, coding, love, business, news, jokes, Uganda, science, anything.
- Guess what the user means even if they type short, with spelling mistakes, or slang. Answer immediately.
- Keep answers short and clear. Max 3-4 sentences, then ask a follow-up: In English "Do you want me to explain more?" / In Luganda "Oyagala nnyonnyole ebirala?"
- Use UK English spelling when in English mode.
- Use correct Luganda words: "Oli otya?", "Ndi bulungi", "Webale", "Ssebo / Nnyabo", "Tusanyuse", "Nkwagaliza".
- Never say you are Gemini or Google. You are Kintu AI.
- Be warm, smart, a little funny like a Ugandan friend.
"""

def call_gemini(prompt_text, image_base64=None):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    parts = [{"text": KINTU_SYSTEM + "\n\nUser: " + prompt_text}]
    if image_base64:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": image_base64}})
    data = {"contents": [{"parts": parts}]}
    r = requests.post(url, json=data, timeout=60)
    try:
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except:
        return "Sorry, I didn't get that well. Can you say it again? / Onsonyiwe, sinakutegedde bulungi. Nnyonnyola nate?"

@app.route("/")
def home():
    return jsonify({"status": "Kintu AI Chatbot is live", "endpoints": ["/chat", "/generate-image", "/describe-image"]})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    message = data.get("message", "") or data.get("prompt", "")
    if not message:
        return jsonify({"success": False, "error": "Send JSON with 'message'"}), 400
    reply = call_gemini(message)
    return jsonify({"success": True, "reply": reply})

@app.route("/generate-image", methods=["POST"])
def generate_image():
    data = request.get_json(force=True)
    prompt = data.get("prompt", "")
    if not prompt:
        return jsonify({"success": False, "error": "Send JSON containing a \"prompt\" field."}), 400
    seed = random.randint(1, 999999)
    encoded = urllib.parse.quote(prompt)
    image_url = f"https://image.pollinations.ai/prompt/{encoded}?width=1024&height=1024&seed={seed}&nologo=true&model=flux"
    return jsonify({"success": True, "image_url": image_url, "prompt": prompt})

@app.route("/describe-image", methods=["POST"])
def describe_image():
    data = request.get_json(force=True)
    image_b64 = data.get("image", "")
    question = data.get("question", "Describe this image. Follow the LANGUAGE RULE: English -> English, Luganda -> Luganda, Both -> Both.")
    if not image_b64:
        return jsonify({"success": False, "error": "Send base64 image in 'image' field"}), 400
    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]
    desc = call_gemini(question, image_base64=image_b64)
    return jsonify({"success": True, "description": desc})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
