import requests
import json

def test_ollama():
    url = "http://localhost:11434/api/generate"
    data = {
        "model": "llama3",
        "prompt": "Hello, are you working?",
        "stream": False
    }
    try:
        response = requests.post(url, json=data)
        print("Ollama Response Status:", response.status_code)
        print("Response:", response.json().get("response"))
    except Exception as e:
        print("Ollama Error:", e)

if __name__ == "__main__":
    test_ollama()
