import requests

def list_models():
    try:
        response = requests.get("http://localhost:11434/api/tags")
        print(response.json())
    except Exception as e:
        print("Error:", e)

if __name__ == "__main__":
    list_models()
