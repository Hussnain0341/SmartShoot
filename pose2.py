import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
import json
import os
import cv2

# Force CPU usage
#os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Check if GPU is available
# Add these lines to enable GPU memory growth (prevents TensorFlow from taking all GPU memory)
physical_devices = tf.config.list_physical_devices('GPU')
if len(physical_devices) > 0:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
    print("GPU acceleration enabled")
else:
    print("No GPU found, using CPU")
    
# Create a separate graph for pose detection
pose_graph = tf.Graph()

# MoveNet keypoint indices for mapping
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6

def calculate_neck_position(left_shoulder, right_shoulder):
    return [
        (left_shoulder[0] + right_shoulder[0]) / 2,
        (left_shoulder[1] + right_shoulder[1]) / 2,
        min(left_shoulder[2], right_shoulder[2])
    ]

def process_pose(image_path):
    """Process a human image and extract pose keypoints.
    Args:
        image_path: Path to the input image file
    Returns:
        None (saves keypoints JSON to specified output directory)
    """
    try:
        # Create output directory
        output_dir = os.path.join("GmmTom", "data", "test", "pose")
        os.makedirs(output_dir, exist_ok=True)

        # Load image using OpenCV
        image = cv2.imread(image_path)
        if image is None:
            raise Exception(f"Could not load image from {image_path}")
            
        img_height, img_width = image.shape[:2]
        
        # Preprocess image
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_resized = cv2.resize(image_rgb, (192, 192))
        input_image = np.expand_dims(image_resized, axis=0)
        
        # Use a separate graph and session for pose detection
        with pose_graph.as_default():
            # Create a session for this graph
            with tf.compat.v1.Session(graph=pose_graph) as sess:
                try:
                    # Try loading the model with explicit cache directory
                    model_url = "https://tfhub.dev/google/movenet/singlepose/lightning/4"
                    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache")
                    os.makedirs(cache_dir, exist_ok=True)
                    
                    # Set environment variable for TF Hub cache
                    os.environ['TFHUB_CACHE_DIR'] = cache_dir
                    
                    # Load the model
                    model = hub.load(model_url)
                except Exception as model_error:
                    # Fallback to alternative model if the first one fails
                    print(f"Failed to load primary model: {str(model_error)}")
                    print("Attempting to load alternative model...")
                    model_url = "https://tfhub.dev/google/movenet/singlepose/thunder/4"
                    model = hub.load(model_url)
                
                movenet = model.signatures['serving_default']
                
                # Initialize all variables in this graph
                init_op = tf.compat.v1.global_variables_initializer()
                sess.run(init_op)
                
                # Create placeholders for input
                input_tensor = tf.compat.v1.placeholder(tf.int32, shape=[1, 192, 192, 3])
                
                # Get the model output
                outputs = movenet(input=input_tensor)
                output_tensor = outputs['output_0']
                
                # Run the session to get keypoints
                keypoints = sess.run(output_tensor, feed_dict={input_tensor: input_image})
                keypoints = keypoints.reshape(-1, 3)

        # Convert keypoints to the desired format
        pose_keypoints = []
        height = float(img_height)
        width = float(img_width)

        # Extract original keypoints
        original_keypoints = [
            [float(kp[1] * width), float(kp[0] * height), float(kp[2])]
            for kp in keypoints
        ]

        # Calculate neck position
        neck = calculate_neck_position(
            original_keypoints[LEFT_SHOULDER],
            original_keypoints[RIGHT_SHOULDER]
        )

        # Map to COCO-18 format
        keypoint_mapping = [
            (0, "Nose"), (None, "Neck"),
            (6, "RShoulder"), (8, "RElbow"), (10, "RWrist"),
            (5, "LShoulder"), (7, "LElbow"), (9, "LWrist"),
            (12, "RHip"), (14, "RKnee"), (16, "RAnkle"),
            (11, "LHip"), (13, "LKnee"), (15, "LAnkle"),
            (2, "REye"), (1, "LEye"), (4, "REar"), (3, "LEar")
        ]

        # Map keypoints to COCO format
        for movenet_idx, _ in keypoint_mapping:
            kp = neck if movenet_idx is None else original_keypoints[movenet_idx]
            pose_keypoints.extend(kp)

        # Prepare output
        output = {
            "version": 1.0,
            "people": [{
                "pose_keypoints": pose_keypoints,
                "face_keypoints": [],
                "hand_right_keypoints": [],
                "hand_left_keypoints": []
            }]
        }

        # Save output
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(output_dir, f"{base_name}_keypoints.json")
        with open(output_path, 'w') as f:
            json.dump(output, f)

    except Exception as e:
        raise Exception(f"Error processing image: {str(e)}")

if __name__ == "__main__":
    # Example usage
    image_path = "path/to/your/image.jpg"
    process_pose(image_path)
