from groq import Groq
from .prompts import build_prompt

class Generator:
    def __init__(self, api_key, model):
        self.api_key = api_key
        self.client = Groq(api_key=api_key) if api_key else None
        self.model = model

    def answer(self, question, retrieved):
        if not self.client:
            raise ValueError("GROQ_API_KEY is missing. Add it to .env before asking questions.")
        prompt = build_prompt(question, retrieved)
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": "Follow the policy-grounding instructions exactly."},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content.strip()
