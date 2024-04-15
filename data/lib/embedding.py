import requests
import json

def get_embedding(text):
    api_key = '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'
    headers = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json',
    }
    data = {
        'model': "text-embedding-3-large",
        'input': text,
    }
    try:
        response = requests.post('https://api.openai.com/v1/embeddings',
                                json=data,
                                headers=headers)
        if response.status_code == 200:
            return json.loads(response.text)['data'][0]['embedding']
        else:
            return response.status_code, response.text
    except Exception as e:
        print(f"Error getting embeddings: {str(e)}")
        return get_embedding(text)