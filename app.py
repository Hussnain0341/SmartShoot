import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress TensorFlow logging
os.environ['TF_ENABLE_GPU_GARBAGE_COLLECTION'] = 'false'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Enable GPU for TensorFlow

# --- Windows Multiprocessing Setup ---
if __name__ == "__main__":
    import torch
    torch.multiprocessing.freeze_support()
    print("[MAIN] Initialized multiprocessing support")

# --- Delayed Imports for Child Processes ---
def configure_torch():
    import torch
    torch.backends.cudnn.benchmark = True  # Optimize CUDA performance
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Flask Application ---
from flask import Flask, request, send_file, render_template, jsonify
app = Flask(__name__, static_folder='static', template_folder='Templates')

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATHS = {
    'human_input': os.path.join('GmmTom', 'data', 'test', 'image', 'human_input.jpg'),
    'cloth_input': os.path.join('GmmTom', 'data', 'test', 'cloth', 'cloth_input.jpg'),
    'result': os.path.join('GmmTom', 'result', 'TOM', 'test', 'try-on', 'human_input.jpg')
}

# --- Helper Functions ---
def initialize_directories():
    """Ensure all required directories exist"""
    required_paths = [
        os.path.join('GmmTom', 'data', 'test', 'image'),
        os.path.join('GmmTom', 'data', 'test', 'cloth'),
        os.path.join('GmmTom', 'result', 'TOM', 'test', 'try-on')
    ]
    for path in required_paths:
        os.makedirs(path, exist_ok=True)

def resize_and_save(image_file, target_size=(192, 256)):
    """Process and resize uploaded images"""
    from PIL import Image
    img = Image.open(image_file)
    img = img.resize(target_size, Image.LANCZOS)
    return img

# --- Flask Routes ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/try-now')
def try_now():
    return render_template('try-now.html')

@app.route('/customization')
def customization():
    return render_template('customization.html')

@app.route('/demo')
def demo():
    return render_template('demo.html')

@app.route('/upload_cloth', methods=['POST'])
def upload_cloth():
    try:
        if 'clothImage' not in request.files:
            return jsonify(error="No cloth image uploaded"), 400
        
        cloth_image = request.files['clothImage']
        img = resize_and_save(cloth_image)
        img.save(DATA_PATHS['cloth_input'])
        
        from clothmask import process_cloth_image
        output_path = process_cloth_image(DATA_PATHS['cloth_input'])
        return send_file(output_path, mimetype='image/png')
    
    except Exception as e:
        return jsonify(error=str(e)), 500

@app.route('/upload_human', methods=['POST'])
def upload_human():
    try:
        if 'humanImage' not in request.files:
            return jsonify(error="No human image uploaded"), 400
        
        human_image = request.files['humanImage']
        img = resize_and_save(human_image)
        img.save(DATA_PATHS['human_input'])
        
        from pose2 import process_pose
        process_pose(DATA_PATHS['human_input'])
        
        from human_mask import process_human_image
        output_path = process_human_image(DATA_PATHS['human_input'])
        return send_file(output_path, mimetype='image/png')
    
    except Exception as e:
        return jsonify(error=str(e)), 500

@app.route('/run_virtual_try_on', methods=['POST'])
def run_virtual_try_on():
    try:
        # Validate input files
        if 'humanImage' not in request.files or 'clothImage' not in request.files:
            return jsonify(error="Both human and cloth images required"), 400

        # Process uploads
        resize_and_save(request.files['humanImage']).save(DATA_PATHS['human_input'])
        resize_and_save(request.files['clothImage']).save(DATA_PATHS['cloth_input'])

        # Run preprocessing steps
        from pose2 import process_pose
        from human_mask import process_human_image
        from clothmask import process_cloth_image
        from ImgParse.test_pgn import process_human_parse

        process_pose(DATA_PATHS['human_input'])
        process_human_image(DATA_PATHS['human_input'])
        process_cloth_image(DATA_PATHS['cloth_input'])
        process_human_parse(DATA_PATHS['human_input'])

        # --- Critical Section: GMM/TOM Processing ---
        import sys
        os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Disable GPU for PyTorch
        try:
            import torch
            from gmm_tom_utils import run_gmm, run_tom
            gmm_result = run_gmm()
            tom_result = run_tom()
            print(f"[VTO] GMM result: {gmm_result}")
            print(f"[VTO] TOM result: {tom_result}")
            # Serve the final try-on image
            if os.path.exists(tom_result):
                return send_file(tom_result, mimetype='image/jpeg')
            else:
                print(f"[VTO] ERROR: Try-on result not found at {tom_result}")
                return jsonify(error=f"Try-on result not found at {tom_result}"), 500
        except Exception as e:
            import traceback
            print(f"[VTO] Exception in GMM/TOM: {str(e)}")
            traceback.print_exc()
            return jsonify(error=str(e), stack=traceback.format_exc()), 500

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify(
            error=str(e),
            stack=traceback.format_exc()
        ), 500

@app.route('/get_tryon_image')
def get_tryon_image():
    try:
        if os.path.exists(DATA_PATHS['result']):
            return send_file(DATA_PATHS['result'], mimetype='image/jpeg')
        return send_file(os.path.join('static', 'images', 'M1.jpg'), mimetype='image/jpeg')
    except Exception as e:
        print(f"Image serve error: {str(e)}")
        return send_file(os.path.join('static', 'images', 'M1.jpg'), mimetype='image/jpeg')

# --- Main Execution ---
if __name__ == '__main__':
    initialize_directories()
    
    # Configure Torch after multiprocessing setup
    device = configure_torch()
    
    # GPU status check
    if torch.cuda.is_available():
        print(f"[MAIN] GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"[MAIN] CUDA Memory: {torch.cuda.get_device_properties(0).total_memory/1024**3:.2f} GB")
    else:
        print("[MAIN] Running in CPU-only mode")

    # Start Flask server
    try:
        print("[SERVER] Starting Flask server on http://127.0.0.1:5000")
        app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)
    finally:
        # Cleanup resources
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[SERVER] Cleaned up GPU resources")