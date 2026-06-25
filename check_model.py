import tensorflow as tf
from tensorflow.keras.models import load_model

# Load your model file
try:
    model = load_model('smnist.h5')
    print("✅ Model loaded successfully!")
    
    print("\n--- Model Input Shape ---")
    print(model.input_shape)
    
    print("\n--- Model Output Shape ---")
    print(model.output_shape)
    
    print("\n--- Model Summary Layer Info ---")
    model.summary()
    
except Exception as e:
    print(f"❌ Error loading model: {e}")