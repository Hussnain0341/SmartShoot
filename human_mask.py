

# Check if output file exists and remove it
import os
from functools import reduce
import wget
import cv2
import numpy as np
from PIL import Image
import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("[INFO] TensorFlow GPU memory growth enabled.")
    except RuntimeError as e:
        print("Runtime error:", e)

import mediapipe as mp

# Constants for mask options
MASK_OPTION_1_HAIR = 'hair'
MASK_OPTION_2_BODY = 'body (skin)'
MASK_OPTION_3_FACE = 'face (skin)'
MASK_OPTION_4_CLOTHES = 'clothes'


# Human mask processing script using Mediapipe
def process_human_image(input_image_path):
    output_image_path = 'GmmTom/data/test/image-mask/human_input.png'
    
    # Load the image
    image = Image.open(input_image_path)
    
    # Define the mask targets
    mask_targets = [MASK_OPTION_1_HAIR, MASK_OPTION_2_BODY, MASK_OPTION_3_FACE, MASK_OPTION_4_CLOTHES]
    
    # Setup Mediapipe model
    model_folder_path = 'mediapipe'
    os.makedirs(model_folder_path, exist_ok=True)
    
    model_path = os.path.join(model_folder_path, 'selfie_multiclass_256x256.tflite')
    model_url = 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite'
    if not os.path.exists(model_path):
        print(f"Downloading 'selfie_multiclass_256x256.tflite' model")
        wget.download(model_url, model_path)
    
    # Initialize Mediapipe ImageSegmenter
    options = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        output_category_mask=True
    )
    
    def get_mediapipe_image(image: Image) -> mp.Image:
        numpy_image = np.asarray(image)
        image_format = mp.ImageFormat.SRGB
    
        if numpy_image.shape[-1] == 4:
            image_format = mp.ImageFormat.SRGBA
        elif numpy_image.shape[-1] == 3:
            image_format = mp.ImageFormat.SRGB
            numpy_image = cv2.cvtColor(numpy_image, cv2.COLOR_BGR2RGB)
    
        return mp.Image(image_format=image_format, data=numpy_image)

    # Create the image segmenter
    with mp.tasks.vision.ImageSegmenter.create_from_options(options) as segmenter:
        media_pipe_image = get_mediapipe_image(image=image)
        segmented_masks = segmenter.segment(media_pipe_image)
    
        masks = []
        for target in mask_targets:
            mask_index = {
                MASK_OPTION_1_HAIR: 1,
                MASK_OPTION_2_BODY: 2,
                MASK_OPTION_3_FACE: 3,
                MASK_OPTION_4_CLOTHES: 4
            }.get(target, 0)
    
            masks.append(segmented_masks.confidence_masks[mask_index])
    
        image_data = media_pipe_image.numpy_view()
    
        # Convert the image shape from "rgb" to "rgba" (add alpha channel)
        if image_data.shape[-1] == 3:
            image_shape = (image_data.shape[0], image_data.shape[1], 4)
            alpha_channel = np.ones((image_shape[0], image_shape[1], 1), dtype=np.uint8) * 255
            image_data = np.concatenate((image_data, alpha_channel), axis=2)
    
        image_shape = image_data.shape
    
        # Define the black background and white human mask
        mask_background_array = np.zeros(image_shape, dtype=np.uint8)
        mask_background_array[:] = (0, 0, 0, 255)  # Black background with full opacity
    
        mask_foreground_array = np.zeros(image_shape, dtype=np.uint8)
        mask_foreground_array[:] = (255, 255, 255, 255)  # White mask with full opacity
    
        mask_arrays = []
        for mask in masks:
            condition = np.stack((mask.numpy_view(),) * image_shape[-1], axis=-1) > 0.25
            mask_array = np.where(condition, mask_foreground_array, mask_background_array)
            mask_arrays.append(mask_array)
    
        # Merge the masks
        merged_mask_arrays = reduce(np.maximum, mask_arrays)
    
        # Save the final mask image as PNG
        mask_image = Image.fromarray(merged_mask_arrays, 'RGBA')
        mask_image.save(output_image_path)
    
    return output_image_path