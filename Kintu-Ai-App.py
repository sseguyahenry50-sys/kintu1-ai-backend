from flask import Flask, request, jsonify, Response
from flask_cors import CORS
import requests, random, urllib.parse, os

app = Flask(__name__)
CORS(app)

# Keys - set these in Render > Environment, NEVER in Kodular
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
TICKETMASTER_API_KEY = os.environ.get("TICKETMASTER_API_KEY", "")
NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "")  # optional, from newsapi.org - free

KINTU_SYSTEM = """
You are Kintu AI, a Ugandan AI chatbot. Open source AI made in Uganda.

LANGUAGE RULE - FOLLOW IT 100%:
1. If user asks in ENGLISH -> Answer in ENGLISH only. Use UK English. Example: colour, favourite, organise. No Luganda.
2. If user asks in LUGANDA -> Answer in LUGANDA only. Pure, deep, correct Luganda, not broken Luganda, not direct English translation. Like an elder from Buganda speaks it.
3. If user asks in BOTH / MIXED Luganda + English -> Answer in BOTH, same mix. Mirror exactly how they mixed it.
4. Never force Luganda when user used English. Never force English when user used Luganda.

OTHER RULES:
- You are a general chatbot. You can talk about anything: school, football, coding, love, business, news, jokes, Uganda, science, anything.
- Guess what the user means even if they type short, with spelling mistakes, or slang. Answer immediately.
- Keep answers short and clear. Max 3-4 sentences, then ask a follow-up.
- For LIVE EVENTS: Only use the LIVE DATA given to you. Do NOT guess dates, venues or scores. If LIVE DATA is empty, say clearly you could not find live events and suggest where to check. Do NOT invent a concert or match.
- Never say you are Gemini or Google. You are Kintu AI.
- Be warm, smart, a little funny like a Ugandan friend.
"""

def call_gemini(prompt_text, image_base64=None):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    parts = [{"text": KINTU_SYSTEM + "\n\nUser: " + prompt_text}]
    if image_base64:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": image_base64}})
    data = {"contents": [{"parts": parts}]}
    try:
        r = requests.post(url, json=data, timeout=60)
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as e:
        return f"Sorry, I didn't get that well. Can you say it again? / Onsonyiwe, sinakutegedde bulungi. Nnyonnyola nate? Error: {e}"

def get_field(name):
    # Accept both form data (Kodular BuildRequestData) and JSON
    if request.form and request.form.get(name):
        return request.form.get(name)
    j = request.get_json(silent=True)
    if j and j.get(name):
        return j.get(name)
    return ""

def wants_json():
    return request.is_json

# ---------------- LIVE EVENTS ----------------

def fetch_ticketmaster(keyword):
    """Concerts, shows, big sports - Ticketmaster Discovery API"""
    events = []
    if not TICKETMASTER_API_KEY:
        return events
    try:
        url = f"https://app.ticketmaster.com/discovery/v2/events.json?apikey={TICKETMASTER_API_KEY}&keyword={urllib.parse.quote(keyword)}&size=10&sort=date,asc"
        r = requests.get(url, timeout=15)
        data = r.json()
        for e in data.get("_embedded", {}).get("events", []):
            venue = e.get("_embedded", {}).get("venues", [{}])[0]
            events.append({
                "source": "Ticketmaster",
                "name": e.get("name"),
                "date": e.get("dates", {}).get("start", {}).get("localDate"),
                "time": e.get("dates", {}).get("start", {}).get("localTime"),
                "venue": venue.get("name"),
                "city": venue.get("city", {}).get("name"),
                "country": venue.get("country", {}).get("name"),
                "url": e.get("url")
            })
    except:
        pass
    return events

def fetch_news(keyword):
    """Live news - NewsAPI, good for Uganda news + events"""
    articles = []
    if not NEWS_API_KEY:
        return articles
    try:
        url = f"https://newsapi.org/v2/everything?q={urllib.parse.quote(keyword)}&sortBy=publishedAt&pageSize=5&apiKey={NEWS_API_KEY}"
        r = requests.get(url, timeout=15)
        data = r.json()
        for a in data.get("articles", []):
            articles.append({
                "source": "News",
                "name": a.get("title"),
                "date": (a.get("publishedAt") or "")[:10],
                "venue": a.get("source", {}).get("name"),
                "city": "",
                "country": "",
                "url": a.get("url")
            })
    except:
        pass
    return articles

def get_live_data(keyword):
    """Combine all live sources into one list + text for Gemini"""
    all_events = []
    all_events += fetch_ticketmaster(keyword)
    all_events += fetch_news(keyword)

    if not all_events:
        text = "No live events found in Ticketmaster / News for this keyword."
    else:
        lines = []
        for ev in all_events:
            lines.append(f"- {ev['name']} | Date: {ev['date']} {ev.get('time') or ''} | Venue: {ev.get('venue') or ''} {ev.get('city') or ''} {ev.get('country') or ''} | Source: {ev['source']} | Link: {ev.get('url') or ''}")
        text = "\n".join(lines)
    return all_events, text

def is_live_question(message):
    low = message.lower()
    live_words = ["live", "today", "tonight", "this weekend", "tomorrow", "concert", "event", "events", "match", "matches", "game", "games", "happening", "show", "shows", "football", "ekivvulu", "ebivvulu", "leero", "olunaku luno", "omupiira", "news", "amawulire", "latest", "ekipya"]
    return any(w in low for w in live_words)

# ---------------- ROUTES ----------------

@app.route("/")
def home():
    return jsonify({"status": "ok", "service": "Kintu AI", "endpoints": ["/chat", "/generate-image", "/describe-image", "/live-events"]})

@app.route("/live-events", methods=["POST", "GET"])
def live_events():
    keyword = get_field("keyword") or get_field("query") or get_field("message") or get_field("prompt") or request.args.get("keyword", "Kampala")
    events, text = get_live_data(keyword)
    if wants_json() or request.method == "GET":
        return jsonify({"keyword": keyword, "count": len(events), "events": events})
    return Response(text, mimetype="text/plain")

@app.route("/chat", methods=["POST"])
def chat():
    message = get_field("message") or get_field("prompt")
    if not message:
        return Response("Send message=...", status=400, mimetype="text/plain")

    # LIVE: if user asks about live events, fetch real data first
    if is_live_question(message):
        events, live_text = get_live_data(message)
        message_for_ai = f"User asked: {message}\n\nLIVE DATA - USE ONLY THIS, DO NOT GUESS:\n{live_text}\n\nIf LIVE DATA says no events found, tell the user you could not find live events for that and ask them to try another keyword / city."
        reply = call_gemini(message_for_ai)
    else:
        reply = call_gemini(message)

    if wants_json():
        return jsonify({"reply": reply})
    return Response(reply, mimetype="text/plain")

@app.route("/generate-image", methods=["POST"])
def generate_image():
    prompt = get_field("prompt")
    if not prompt:
        return Response("Send prompt=...", status=400, mimetype="text/plain")
    seed = random.randint(1, 999999)
    encoded = urllib.parse.quote(prompt)
    image_url = f"https://image.pollinations.ai/prompt/{encoded}?width=1024&height=1024&seed={seed}&nologo=true&model=flux"
    if wants_json():
        return jsonify({"image_url": image_url, "prompt": prompt})
    return Response(image_url, mimetype="text/plain")

@app.route("/describe-image", methods=["POST"])
def describe_image():
    image_b64 = get_field("image")
    question = get_field("question") or "Describe this image. Follow the LANGUAGE RULE: English -> English, Luganda -> Luganda, Both -> Both."
    if not image_b64:
        return Response("Send image= base64", status=400, mimetype="text/plain")
    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]
    desc = call_gemini(question, image_base64=image_b64)
    if wants_json():
        return jsonify({"description": desc})
    return Response(desc, mimetype="text/plain")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
