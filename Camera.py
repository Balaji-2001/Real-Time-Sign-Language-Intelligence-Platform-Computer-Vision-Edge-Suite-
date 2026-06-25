import os
# Suppress unnecessary TensorFlow warning spam
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
from tensorflow.keras.models import load_model
import numpy as np
import time

# ==========================================
# 1. INITIALIZE MODEL & LABEL ALIGNMENTS
# ==========================================
try:
    model = load_model('smnist.h5')
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model 'smnist.h5': {e}")
    print("Ensure the model file is in the exact same directory as this script.")
    exit()

# Sign Language MNIST maps to 24 classes (0 to 23), skipping J and Z completely
letterpred = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 
              'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']

# ==========================================
# 2. WEBCAM INTERFACE CONFIGURATION
# ==========================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Could not access the webcam device.")
    exit()

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Target frame bounding box layout properties
# Forces the hand to occupy ~90% of the frame to match the dataset distribution
box_size = 220
x_min = int((w - box_size) / 2)
y_min = int((h - box_size) / 2)
x_max = x_min + box_size
y_max = y_min + box_size

# Application UI State Parameters
last_prediction_time = 0
prediction_interval = 1.2  # Input throttling cooldown delay
current_prediction = "Position hand & press SPACE"
final_sentence = ""        

# Instantiate Contrast Limited Adaptive Histogram Equalization
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

print("\n🚀 APP RUNNING!")
print("💡 KEYBOARD CONTROLS:")
print(" -> [SPACE] : Capture current hand sign and run matrix diagnostics.")
print(" -> [ b ]   : Backspace / remove the last character in the sentence.")
print(" -> [ESC]   : Safely shut down hardware links and close application.")
print("-" * 50)

# ==========================================
# 3. LIVE STREAM PROCESSING LOOP
# ==========================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("Warning: Camera read stream dropped.")
        break
        
    # Standard horizontal flip for mirror perspective alignment
    frame = cv2.flip(frame, 1)
    k = cv2.waitKey(1) & 0xFF
    
    # Check escape condition keys
    if k == 27:  # ESC
        break
    elif k == ord('b') or k == ord('B'):  # Backspace
        final_sentence = final_sentence[:-1]
        time.sleep(0.2)  # Short debounce delay
        
    # Overlay the target bounding frame
    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
    cv2.putText(frame, "FILL THIS BOX", (x_min, y_min - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    
    # Isolate the target Region of Interest (ROI) matrix array
    crop_img = frame[y_min:y_max, x_min:x_max]
    
    if crop_img.size > 0:
        # Preprocessing Step A: Convert to Grayscale
        gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
        
        # Preprocessing Step B: Apply local contrast normalization
        normalized_gray = clahe.apply(gray)
        
        # Preprocessing Step C: Downsample directly to 28x28 pixels
        resized = cv2.resize(normalized_gray, (28, 28))
        
        # Display scaling preview window monitor
        debug_preview = cv2.resize(resized, (150, 150))
        cv2.imshow("What the Model Sees (28x28 Input Grid)", debug_preview)
        
        # Check Execution Event Trigger: SPACE bar pressed and cooldown cleared
        if k == 32 and (time.time() - last_prediction_time > prediction_interval):
            try:
                # Preprocessing Step D: Normalize float boundaries and expand array dimensions
                pixeldata = resized.astype('float32') / 255.0
                pixeldata = np.expand_dims(pixeldata, axis=0)   # (1, 28, 28)
                pixeldata = np.expand_dims(pixeldata, axis=-1)  # (1, 28, 28, 1)
                
                # Execute Forward Pass through Neural Network
                prediction = model.predict(pixeldata, verbose=0)
                predarray = prediction[0]
                top_idx = predarray.argmax()
                confidence = predarray[top_idx] * 100
                
                stable_letter = letterpred[top_idx]
                current_prediction = f"Letter: {stable_letter} ({confidence:.1f}%)"
                final_sentence += stable_letter
                
                # 🔍 MONITOR LOG: Display full classification probabilities in the terminal
                print("\n" + "="*40)
                print("📊 RAW CONFIDENCE DISTRIBUTION MATRIX:")
                print("="*40)
                for letter, probability in zip(letterpred, predarray):
                    percentage = probability * 100
                    # Highlight classes with higher activations to aid debugging
                    marker = " 👈 *" if percentage > 10.0 else ""
                    print(f"  Sign Class [{letter}]: {percentage:6.2f}%{marker}")
                print("="*40)
                
                last_prediction_time = time.time()
                
            except Exception as e:
                print(f"⚠️ Runtime Inference Warning: {e}")

    # ==========================================
    # 4. HEADS-UP DISPLAY (HUD) CANVAS OVERLAY
    # ==========================================
    # Draw dark translucent UI background panel strip
    cv2.rectangle(frame, (10, 10), (w - 10, 110), (35, 35, 35), -1)
    
    # Draw interactive strings onto frame surface
    cv2.putText(frame, f"LIVE MATCH: {current_prediction}", (30, 45), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"SENTENCE: {final_sentence}", (30, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    
    cv2.imshow("Sign Language Detection HUD", frame)

# Release interface hooks cleanly
cap.release()
cv2.destroyAllWindows()
print("\n⚙️ System interfaces closed cleanly. Execution terminated.")