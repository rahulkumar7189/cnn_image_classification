import unittest
import os
import json
from io import BytesIO
from deploy_model import app

class TestDeployment(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True
        
    def test_predict_no_file(self):
        response = self.app.post('/predict')
        self.assertEqual(response.status_code, 400)
        self.assertIn('No file part', response.get_json()['error'])
        
    def test_predict_no_selected_file(self):
        data = {'file': (BytesIO(b''), '')}
        response = self.app.post('/predict', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 400)
        self.assertIn('No selected file', response.get_json()['error'])

    # Note: To test actual prediction, we would need a valid image file and a loaded model.
    # For CI/CD environments without a trained model, we might mock the model or skip this test.
    
if __name__ == '__main__':
    unittest.main()
