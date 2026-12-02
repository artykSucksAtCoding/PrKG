import cv2
import numpy as np

def load_image(filepath):
    # Using cv2 only for loading as allowed (Pillow/opencv ONLY loading/showing/saving)
    img = cv2.imread(filepath)
    if img is None:
        raise ValueError(f"Could not load image: {filepath}")
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def save_image(img, filepath):
    # Convert RGB to BGR for cv2 saving
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(filepath, img_bgr)
