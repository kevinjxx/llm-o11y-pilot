import os
from openai import OpenAI

oai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
completion = oai_client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "system",
            "content": "You are a helpful customer assistant for a furniture store.",
        },
        {"role": "user", "content": "I'd like to buy a chair for my living room."},
    ],
)
