from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def generate_summary(prediction, strengths, weaknesses, recommendations):

    # ---------- Convert data ----------

    strengths_text = "\n".join(
        f"- {item['title']}: {item['reason']}"
        for item in strengths
    )

    weaknesses_text = "\n".join(
        f"- {item['title']}: {item['reason']}"
        for item in weaknesses
    )

    recommendations_text = "\n".join(
        f"- {rec}"
        for rec in recommendations
    )

    prompt = f"""
You are an expert educational assistant.

Student Prediction Report

Predicted Score:
{prediction}

Strengths:
{strengths_text}

Weaknesses:
{weaknesses_text}

Recommendations:
{recommendations_text}

Write ONE concise, natural paragraph. Limit length to a maximum of 6 to 7 sentences.

Structure:
1. State the overall predicted score.
2. Highlight the main positive habits or factors.
3. Highlight the primary areas for improvement.
4. End with a brief, encouraging conclusion.

Requirements:
- Do NOT repeat the exact detailed phrasing or lists shown in the report. Summarize them conceptually.
- Do NOT use headings or bullet points.
- Do NOT use markdown formatting.
- Return ONLY the final paragraph.
"""

    try:

        response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.7,
                max_output_tokens=300
            )
        )

        print("\n=========== GEMINI RESPONSE ===========")
        print(response)
        print("=======================================\n")

        if hasattr(response, "text") and response.text:
            text = response.text.strip()

            print("\n=========== GENERATED TEXT ===========")
            print(text)
            print("======================================\n")

            return text

        return (
            f"Your predicted exam score is {prediction}. "
            "This prediction was influenced by your current academic habits. "
            "Continue building on your strengths and work on the suggested "
            "areas for improvement to achieve even better results."
        )

    except Exception as e:

        error = str(e)

        print("\n=========== GEMINI ERROR ===========")
        print(error)
        print("===================================\n")

        if "503" in error:
            return (
                f"Your predicted exam score is {prediction}. "
                "The AI summary service is temporarily experiencing high demand. "
                "Your prediction and recommendations are still valid. "
                "Please try again in a few minutes."
            )

        elif "429" in error:
            return (
                f"Your predicted exam score is {prediction}. "
                "The AI summary service has reached its current usage limit. "
                "Please try again later."
            )

        elif "404" in error:
            return (
                "The selected Gemini model is unavailable. "
                "Please update the model name."
            )

        return (
            f"Your predicted exam score is {prediction}. "
            "The AI summary is temporarily unavailable."
        )


def generate_chat_reply(message, prediction, strengths, weaknesses, recommendations, history=None):
    if history is None:
        history = []

    strengths_text = "\n".join(
        f"- {item.get('title', '')}: {item.get('reason', '')}"
        for item in strengths
    ) if isinstance(strengths, list) else str(strengths)

    weaknesses_text = "\n".join(
        f"- {item.get('title', '')}: {item.get('reason', '')}"
        for item in weaknesses
    ) if isinstance(weaknesses, list) else str(weaknesses)

    recommendations_text = "\n".join(
        f"- {rec}"
        for rec in recommendations
    ) if isinstance(recommendations, list) else str(recommendations)

    system_instruction = f"""You are an educational mentor helping students understand their prediction results.

Student Prediction Context:
- Predicted Score: {prediction}
- Strengths:
{strengths_text}
- Weaknesses:
{weaknesses_text}
- Recommendations:
{recommendations_text}

Instructions:
1. Keep answers friendly, encouraging, and educational.
2. Never invent prediction values. Always use the provided student context.
3. Help the student understand their performance, answer questions like:
   - Why is my score low?
   - How can I improve?
   - Give me a study plan.
   - Explain my strengths.
   - Explain my weaknesses.
   - Motivation.
   - Time management.
   - Exam preparation.
"""

    contents = []
    for chat_msg in history:
        role = "user" if chat_msg.get("role") == "user" else "model"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=chat_msg.get("text", ""))]
            )
        )

    # Append current user message
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=message)]
        )
    )

    try:
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7,
                max_output_tokens=800
            )
        )

        if hasattr(response, "text") and response.text:
            return response.text.strip()
        return "I'm sorry, I couldn't generate a response. Please try again."

    except Exception as e:
        print("\n=========== CHAT GEMINI ERROR ===========")
        print(e)
        print("=========================================\n")
        return "Sorry, I am having trouble connecting to the AI Mentor service. Please try again later."