import unittest
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from cnn_model import create_cnn_model

class TestCNNModel(unittest.TestCase):
    def test_model_creation(self):
        model = create_cnn_model()
        self.assertIsNotNone(model)
        
    def test_input_shape(self):
        model = create_cnn_model()
        self.assertEqual(model.input_shape, (None, 32, 32, 3))
        
    def test_output_shape(self):
        model = create_cnn_model()
        self.assertEqual(model.output_shape, (None, 10))

if __name__ == '__main__':
    unittest.main()
