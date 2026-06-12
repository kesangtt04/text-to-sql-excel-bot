"""OpenAI API client for generating SQL from natural language questions."""

import logging
import os

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class OpenAIClient:
    """Client for interacting with OpenAI API."""

    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment. Please set it in .env file.")

        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def generate_sql(self, prompt: str) -> str:
        """Generate SQL from a prompt using OpenAI API.

        Args:
            prompt: The prompt to send to OpenAI.

        Returns:
            Raw text response from OpenAI.
        """
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=self.base_url,
            )

            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that converts natural language questions into SQL queries."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=4096,
            )

            if response.choices and response.choices[0].message.content:
                return response.choices[0].message.content.strip()

            return "ERROR: CANNOT_GENERATE_SQL"

        except Exception as e:
            error_message = str(e).lower()
            if "api key" in error_message or "unauthorized" in error_message or "invalid" in error_message or "401" in error_message:
                return "ERROR: OPENAI_API_INVALID"
            if "quota" in error_message or "rate limit" in error_message or "429" in error_message:
                return "ERROR: OPENAI_QUOTA_EXCEEDED"
            if "500" in error_message or "internal" in error_message or "502" in error_message or "503" in error_message:
                return "ERROR: OPENAI_SERVER_ERROR"
            if "timeout" in error_message or "deadline" in error_message:
                return "ERROR: OPENAI_TIMEOUT"
            return f"ERROR: OPENAI_ERROR - {str(e)}"


_openai_client_instance: OpenAIClient | None = None


def get_openai_client() -> OpenAIClient:
    """Get or create singleton OpenAI client instance."""
    global _openai_client_instance
    if _openai_client_instance is None:
        _openai_client_instance = OpenAIClient()
    return _openai_client_instance
