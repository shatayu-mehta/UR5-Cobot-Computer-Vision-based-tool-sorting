import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import os

class_names = ['Hammer', 'Pliers', 'Screwdriver', 'Wrench']

stored_model_path = "G:\My Drive\LAB ASSIGNS\CV ASSIGNMENTS\mehta_Shatayu_ME5286_HW2_PartD_E_OLD\A100_50Epochs_04_22_01_38.keras"
model = keras.models.load_model(stored_model_path)

test_folder = 'TEST_FILE'
assert os.path.isdir(test_folder), "invalid path"

for filename in os.listdir(test_folder):
    image_path = os.path.join(test_folder, filename)
    image_bgr_original = cv2.imread(image_path)
    img_rgb = cv2.imread(image_path)
    img_x = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB)
    img_y = cv2.resize(img_x, (320, 240))
    img_tensor = tf.expand_dims(img_y, axis=0)           
    
    # inference
    logits = model(img_tensor)                         
    
    # 1) convert to numpy
    probs = logits.numpy()                             
    
    # 2) print raw scores
    print(f"\nFile: {filename}")
    print("Raw model output:", probs[0])
    
    # 3) pick top class
    pred_idx = np.argmax(probs[0])
    pred_label = class_names[pred_idx]
    pred_conf  = probs[0][pred_idx]
    
    # 4) print predicted label
    print(f"Predicted class: {pred_label}  (confidence: {pred_conf:.4f})")

     # --- Draw Prediction on the Original BGR Image ---
    # Format the text to display
    text_to_display = f"{pred_label}"
    # Define text parameters
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7 # You might need to adjust this scale based on your image size
    color = (0, 255, 0)  # Green color in BGR
    thickness = 2
    text_position = (10, 30) # Coordinates (x, y) from top-left corner

    # Put the text on the original BGR image
    cv2.putText(image_bgr_original, text_to_display, text_position, font,
                font_scale, color, thickness, cv2.LINE_AA)

    # --- Save the Marked Image ---
    # Construct the full path for the output image inside the 'detected tools' folder
    output_image_path = os.path.join('DETECTED_TOOLS', filename)
    # Save the image with the drawn text
    cv2.imwrite(output_image_path, image_bgr_original)
    # <<< ADDED END >>>

# End of loop
print("\nProcessing complete. Marked images saved in 'detected tools' folder.")