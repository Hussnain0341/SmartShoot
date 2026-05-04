import cv2
import numpy as np
import os

# Cloth mask processing script
def process_cloth_image(input_image_path):
    output_image_path = 'GmmTom/data/test/cloth-mask/cloth_input.jpg'
    
    # Load image
    image = cv2.imread(input_image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    mask = cv2.dilate(edges, None, iterations=2)
    mask = cv2.erode(mask, None, iterations=2)
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    cloth_mask = np.zeros_like(gray)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(cloth_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
    
    cv2.imwrite(output_image_path, cloth_mask)
    return output_image_path