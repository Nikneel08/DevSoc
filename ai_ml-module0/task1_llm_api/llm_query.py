"""Read questions from a text file, send them to Gemini, save the reply as JSON."""

import json
import os
from datetime import datetime

from google import genai

INPUT_FILE = "text.txt"
MODEL_NAME = "gemini-3.6-flash"


def read_prompt(path):
    """Return the full contents of the input text file."""
    with open(path, "r") as file:
        return file.read()


def ask_gemini(client, prompt):
    """Send the prompt to Gemini and return its text reply."""
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return response.text


def save_json(prompt, answer):
    """Save prompt + answer to a timestamped JSON file and return the filename."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"gemini_response_{timestamp}.json"
    with open(filename, "w") as file:
        json.dump({"prompt": prompt, "response": answer}, file, indent=2)
    return filename


def main():
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = read_prompt(INPUT_FILE)
    answer = ask_gemini(client, prompt)
    filename = save_json(prompt, answer)
    print(f"Saved to {filename}")


if __name__ == "__main__":
    main()