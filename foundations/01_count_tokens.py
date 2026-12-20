"""
Chapter 2: count tokens before you send a request.

messages.count_tokens is free (it has its own rate limit) and uses the tokenizer
of the model you name. Needs ANTHROPIC_API_KEY in .env.

Run: python foundations/01_count_tokens.py
"""

import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic()
for text in ['What causes an OOM error in AWS Glue?',
             '{"jobRunId": "jr_abc123", "status": "FAILED"}']:
    count = client.messages.count_tokens(
        model="claude-sonnet-5-5",
        messages=[{"role": "user", "content": text}],
    )
    print(count.input_tokens, "tokens:", text)
