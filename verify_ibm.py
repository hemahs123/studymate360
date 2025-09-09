import os
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Debug: Print loaded values
print("🔍 Checking loaded environment variables...")
print("IBM_API_KEY:", os.getenv("IBM_API_KEY"))
print("IBM_PROJECT_ID:", os.getenv("IBM_PROJECT_ID"))
print("IBM_GRANITE_MODEL_ID:", os.getenv("IBM_GRANITE_MODEL_ID"))

API_KEY = os.getenv("IBM_API_KEY")
PROJECT_ID = os.getenv("IBM_PROJECT_ID")
MODEL_ID = os.getenv("IBM_GRANITE_MODEL_ID")

def get_ibm_token(api_key):
    url = "https://iam.cloud.ibm.com/identity/token"
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    data = {
        "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
        "apikey": api_key
    }
    response = requests.post(url, headers=headers, data=data)
    print("🔍 Token Response:", response.text)
    return response.json().get("access_token")

def test_ibm_granite():
    if not API_KEY:
        print("❌ API key is missing. Check your .env file and restart your terminal.")
        return

    token = get_ibm_token(API_KEY)
    if not token:
        print("❌ Failed to retrieve access token. Check your API key.")
        return

    url = "https://us-south.ml.cloud.ibm.com/ml/v1/text/generation?version=2023-05-29"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }
    payload = {
        "model_id": MODEL_ID,
        "project_id": PROJECT_ID,
        "input": "Say hello in one sentence.",
        "parameters": {
            "decoding_method": "greedy",
            "max_new_tokens": 50
        }
    }

    response = requests.post(url, json=payload, headers=headers)
    if response.status_code == 200:
        print("✅ Credentials verified!")
        print("Response:", response.json()["results"][0]["generated_text"])
    else:
        print("❌ Verification failed.")
        print("Status Code:", response.status_code)
        print("Details:", response.text)

test_ibm_granite()
