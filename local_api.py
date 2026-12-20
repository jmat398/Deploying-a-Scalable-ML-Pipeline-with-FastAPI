import requests


url = "http://127.0.0.1:8000"

response = requests.get(f"{url}/", timeout=10)

print("GET status code:", response.status_code)
print("GET response:", response.json())

data = {
    "age": 37,
    "workclass": "Private",
    "fnlgt": 178356,
    "education": "HS-grad",
    "education-num": 10,
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

response = requests.post(f"{url}/data/", json=data, timeout=10)

print("POST status code:", response.status_code)
print("POST response:", response.json())
