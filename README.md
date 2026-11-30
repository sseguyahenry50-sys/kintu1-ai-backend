# Kintu AI backend for Render

This is a small Flask backend for the Kintu AI Kodular app. It has 3 endpoints: `/chat`, `/generate-image` and `/describe-image`.

It accepts a message at `POST /chat` as either form data (`message=...`) or JSON (`{"message":"..."}`) and returns the assistant reply as plain text, suitable for Kodular `Web1.GotText` using `responseContent`.

It accepts a prompt at `POST /generate-image` as either form data (`prompt=...`) or JSON (`{"prompt":"..."}`) and returns the image URL as plain text.

It accepts an image at `POST /describe-image` as either form data (`image=...` base64) or JSON (`{"image":"..."}`) and returns the description as plain text.

## Language Rule

Kintu AI is a general chatbot, not a receptionist.

- If asked in English, it answers in English only. UK English: colour, favourite, organise.
- If asked in Luganda, it answers in Luganda only. Pure, deep, correct Luganda, not broken Luganda.
- If asked in both / mixed Luganda + English, it answers in both, same mix as the user.

## Deploy on Render

1. Upload these four files (`app.py`, `requirements.txt`, `README.md`, `LICENSE`) to a GitHub repository.
2. In Render, choose **New + → Web Service** and connect that repository.
3. Use these settings:
   - Runtime: Python
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app`
4. In the Render service's **Environment** settings, add `GEMINI_API_KEY` with your own secret API key from Google AI Studio: https://aistudio.google.com. Optionally add `GEMINI_MODEL` (default: `gemini-2.0-flash`). Never put the API key in Kodular blocks or the app.
5. Deploy. Render will assign a real service URL, for example `https://your-service-name.onrender.com`.
6. In Kodular, set `Web1.Url` to the real URL plus `/chat`, e.g. `https://your-service-name.onrender.com/chat`.

## Kodular request

### For /chat
For a form-encoded request, use `Web1.BuildRequestData` with a list containing the pair `message` → `TxtMessage.Text`, then pass the result to `Web1.PostText`. This backend accepts that format. In `Web1.GotText`, if `responseCode = 200`, set your reply label's Text to `responseContent`.

For a JSON request, set `Web1.RequestHeaders` to `Content-Type: application/json` and pass `{"message":"..."}` to `Web1.PostText`. The backend will return JSON `{"reply":"..."}` if you send JSON.

### For /generate-image
For a form-encoded request, use `Web1.BuildRequestData` with the pair `prompt` → `TxtMessage.Text`, then `Web1.PostText`. The backend returns the image URL as plain text. Set `Image_Result.Picture` to `responseContent`.

For a JSON request, send `{"prompt":"..."}`. The backend will return JSON `{"image_url":"..."}`.

Image generation uses Pollinations (free, no key).

### For /describe-image
Send form data with `image` = base64 string of the photo, and `question` = your question (can be empty). The backend returns the description as plain text. Set your reply label's Text to `responseContent`.

For a JSON request, send `{"image":"...base64...", "question":"..."}`. The backend will return JSON `{"description":"..."}`.

## Check deployment

Open the service root URL in a browser. It should return JSON with `status: ok`. This only checks that the service is running; chat also requires a valid API key and available model access.
