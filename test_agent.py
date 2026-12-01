import os
import anthropic
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")

client = anthropic.Anthropic(
    api_key=api_key,
    base_url="https://api.proxyapi.ru/anthropic",
)

message = client.messages.create(
    model="claude-sonnet-4-5",
    thinking={
        "type": "enabled",
        "budget_tokens": 1024,  # минимальный бюджет размышлений в API Claude — 1024 токена
    },
    max_tokens=2000,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Привет!",
                }
            ],
        }
    ],
)

print(message)