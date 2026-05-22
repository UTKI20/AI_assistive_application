from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
from groq import Groq

# ── CONFIG ──────────────────────────────────────────────────────────────
GROQ_API_KEY = "Your Api key"
GROQ_MODEL   = "llama-3.1-8b-instant"
# ────────────────────────────────────────────────────────────────────────

# Load BLIP once at import time so it never reloads mid-session
print("[CaptionEngine] Loading BLIP model...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model     = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
model.eval()
print("[CaptionEngine] BLIP ready.")

# Groq client — initialised once
_groq_client = Groq(api_key=GROQ_API_KEY)


def get_blip_caption(image_path: str) -> str:
    """
    Run BLIP on an image and return the raw caption string.
    """
    image = Image.open(image_path).convert("RGB")
    inputs = processor(image, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=60)
    caption = processor.decode(output[0], skip_special_tokens=True)
    return caption


def answer_user_question(user_question: str, image_path: str) -> str:
    """
    Main function called by app.py.

    1. Gets a raw BLIP caption from the image.
    2. Sends the caption + the user's original question to Groq.
    3. Returns a natural, direct spoken answer for the TTS engine.

    If user_question is empty or None, it defaults to a general
    scene description request so the pipeline never breaks.
    """

    # Fallback if speech recognition returned nothing useful
    if not user_question or user_question.strip() == "":
        user_question = "describe what is around me"

    # Step 1: raw visual context from BLIP
    blip_caption = get_blip_caption(image_path)
    print(f"[CaptionEngine] BLIP raw caption: {blip_caption}")

    # Step 2: ask Groq to turn that into a real answer
    system_prompt = (
        "You are an assistive AI for a visually impaired person. "
        "You receive two things: what the camera currently sees (a short scene description), "
        "and the user's spoken question about their surroundings. "
        "Your job is to answer the user's question directly and clearly in ONE sentence, "
        "using only what the camera description tells you. "
        "Do not make up information that is not in the scene description. "
        "Speak naturally, as if talking to a person — no bullet points, no lists."
    )

    user_prompt = (
        f"Camera sees: {blip_caption}\n"
        f"User asked: {user_question}\n\n"
        "Answer the user's question in one clear spoken sentence."
    )

    try:
        response = _groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            max_tokens=100,
            temperature=0.4,   # low = more factual, less creative
        )
        answer = response.choices[0].message.content.strip()
        print(f"[CaptionEngine] Groq answer: {answer}")
        return answer

    except Exception as e:
        # If Groq fails (no internet, bad key, rate limit), fall back to raw caption
        print(f"[CaptionEngine] Groq error: {e}")
        return f"The camera sees: {blip_caption}"