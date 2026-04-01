import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

STANDARDS = [
    "Has a clear role or persona (e.g. Act as a...)",
    "States the task clearly and specifically",
    "Defines the desired output format",
    "Provides relevant background context",
    "Specifies the target audience",
    "Sets the tone or writing style",
    "Avoids vague words like good, better, nice",
    "Has a single clear objective (not multiple tasks)",
    "Includes examples if needed (few-shot)",
    "Specifies length or depth of response",
    "Avoids unnecessary filler or padding",
    "Uses active voice and direct language",
    "Defines constraints or limitations",
    "Mentions what NOT to do if relevant",
    "Is free from ambiguous pronouns or references",
    "Separates instructions from content clearly",
    "Asks for step-by-step reasoning if needed",
    "Requests a specific perspective or framework",
    "Mentions the domain or field of expertise",
    "Is self-contained (no missing info)"
]

def check_prompt(user_prompt: str) -> dict:
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    meta_prompt = f"""You are an expert prompt engineer. Evaluate the following prompt against these 20 standards.

STANDARDS:
{chr(10).join(f"{i+1}. {s}" for i, s in enumerate(STANDARDS))}

USER PROMPT:
{user_prompt}

Respond in EXACTLY this format:

SCORES:
1. [PASS/FAIL] - [one line reason]
2. [PASS/FAIL] - [one line reason]
3. [PASS/FAIL] - [one line reason]
4. [PASS/FAIL] - [one line reason]
5. [PASS/FAIL] - [one line reason]
6. [PASS/FAIL] - [one line reason]
7. [PASS/FAIL] - [one line reason]
8. [PASS/FAIL] - [one line reason]
9. [PASS/FAIL] - [one line reason]
10. [PASS/FAIL] - [one line reason]
11. [PASS/FAIL] - [one line reason]
12. [PASS/FAIL] - [one line reason]
13. [PASS/FAIL] - [one line reason]
14. [PASS/FAIL] - [one line reason]
15. [PASS/FAIL] - [one line reason]
16. [PASS/FAIL] - [one line reason]
17. [PASS/FAIL] - [one line reason]
18. [PASS/FAIL] - [one line reason]
19. [PASS/FAIL] - [one line reason]
20. [PASS/FAIL] - [one line reason]

OVERALL_SCORE: [X/20]

ANALYSIS:
[2-3 sentences on biggest weaknesses]

IMPROVED_PROMPT:
[Full rewritten prompt]"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": meta_prompt}],
        max_tokens=2000,
        temperature=0.3
    )
    response_text = response.choices[0].message.content
    score = None
    for line in response_text.split("\n"):
        if "OVERALL_SCORE:" in line:
            score = line.split(":")[1].strip()
            break
    return {"raw_response": response_text, "score": score}
