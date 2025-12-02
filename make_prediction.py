import requests
import os

# URL of the Flask API
url = 'http://127.0.0.1:5000/predict'

# Path to the sample image (located in the parent directory)
image_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sample_images.png')

if not os.path.exists(image_path):
    print(f"Error: Image not found at {image_path}")
    # Create a dummy image if not found
    from PIL import Image
    img = Image.new('RGB', (32, 32), color = 'red')
    image_path = 'dummy_image.png'
    img.save(image_path)
    print(f"Created dummy image at {image_path}")

print(f"Sending request to {url} with image {image_path}...")

try:
    with open(image_path, 'rb') as img:
        files = {'file': img}
        response = requests.post(url, files=files)

    print(f"Status Code: {response.status_code}")
    print("Response:")
    print(response.json())
except Exception as e:
    print(f"An error occurred: {e}")
