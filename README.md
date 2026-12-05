# Kintu AI Backend
Kintu AI is an intelligent AI assistant designed for Ugandan
and international users.

It supports natural Ugandan Luganda, English and mixed
Luganda-English conversations.

## Features

- AI conversations powered by Groq.
- Photo understanding powered by Groq Vision.
- AI image generation powered by Pollinations.
- Live news and events powered by NewsAPI.
- Image uploads up to 10 MB.
- Luganda and English language support.
- Flask REST API.
- Render cloud deployment.

## AI Services

| Feature | Provider |
|---|---|
| Chat | Groq |
| Photo understanding | Groq Vision |
| Image generation | Pollinations |
| Live news | NewsAPI |

## API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Backend status |
| `/health` | GET | Service health |
| `/chat` | POST | AI conversations |
| `/describe-image` | POST | Understand uploaded photos |
| `/generate-image` | POST | Generate images |
| `/live-events` | GET/POST | Retrieve live news |

## Requirements

- Python 3.10 or newer
- Flask
- Requests
- Flask-CORS
- Gunicorn
- Groq API key
- Pollinations API key
- Optional NewsAPI key

## Environment Variables

Configure these in Render:

- `GROQ_API_KEY`
- `POLLINATIONS_API_KEY`
- `NEWS_API_KEY`
- `GROQ_CHAT_MODEL`
- `GROQ_VISION_MODEL`
- `POLLINATIONS_IMAGE_MODEL`
- `LOG_LEVEL`

Never publish secret API keys in this repository.

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Locally

```bash
python app.py
```

## Deployment

Kintu AI is designed to run on Render.

Connect this GitHub repository to a Render Web Service.

Recommended start command:

```bash
gunicorn app:app
```

## Language Support

Kintu AI automatically adapts to the user's language:

- Luganda questions receive Luganda answers.
- English questions receive English answers.
- Mixed questions receive naturally mixed answers.

## Project

Name: Kintu AI

Backend: Python Flask

Hosting: Render

Source Code: GitHub

## Security

- Keep API keys private.
- Store secrets in Render environment variables.
- Never commit secret keys to GitHub.

## Copyright

Kintu AI
# Kintu AI Backend

Kintu AI is an intelligent AI assistant designed for Ugandan
and international users.

It supports natural Ugandan Luganda, English and mixed
Luganda-English conversations.

## Features

- AI conversations powered by Groq.
- Photo understanding powered by Groq Vision.
- AI image generation powered by Pollinations.
- Live news and events powered by NewsAPI.
- Image uploads up to 10 MB.
- Luganda and English language support.
- Flask REST API.
- Render cloud deployment.

## AI Services

| Feature | Provider |
|---|---|
| Chat | Groq |
| Photo understanding | Groq Vision |
| Image generation | Pollinations |
| Live news | NewsAPI |

## API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Backend status |
| `/health` | GET | Service health |
| `/chat` | POST | AI conversations |
| `/describe-image` | POST | Understand uploaded photos |
| `/generate-image` | POST | Generate images |
| `/live-events` | GET/POST | Retrieve live news |

## Requirements

- Python 3.10 or newer
- Flask
- Requests
- Flask-CORS
- Gunicorn
- Groq API key
- Pollinations API key
- Optional NewsAPI key

## Environment Variables

Configure these in Render:

- `GROQ_API_KEY`
- `POLLINATIONS_API_KEY`
- `NEWS_API_KEY`
- `GROQ_CHAT_MODEL`
- `GROQ_VISION_MODEL`
- `POLLINATIONS_IMAGE_MODEL`
- `LOG_LEVEL`

Never publish secret API keys in this repository.

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Locally

```bash
python app.py
```

## Deployment

Kintu AI is designed to run on Render.

Connect this GitHub repository to a Render Web Service.

Recommended start command:

```bash
gunicorn app:app
```

## Language Support

Kintu AI automatically adapts to the user's language:

- Luganda questions receive Luganda answers.
- English questions receive English answers.
- Mixed questions receive naturally mixed answers.

## Project

Name: Kintu AI

Backend: Python Flask

Hosting: Render

Source Code: GitHub

## Security

- Keep API keys private.
- Store secrets in Render environment variables.
- Never commit secret keys to GitHub.

## Copyright

Kintu AI
