import os
from rembg import remove
from PIL import Image
import io

def remove_background(input_image_path, output_image_path=None):
    """
    Remove the background from an image using rembg library.
    
    Args:
        input_image_path (str): Path to the input image
        output_image_path (str, optional): Path to save the output image with transparent background.
                                          If None, returns the processed image without saving.
    
    Returns:
        PIL.Image.Image or str: If output_image_path is None, returns the processed PIL Image.
                               Otherwise, returns the path to the saved image.
    """
    try:
        # Read the input image
        with open(input_image_path, 'rb') as input_file:
            input_data = input_file.read()
            
        # Remove the background
        output_data = remove(input_data)
        
        # Convert to PIL Image
        pil_img = Image.open(io.BytesIO(output_data))
        
        # Save if output path is provided
        if output_image_path:
            # Ensure directory exists
            os.makedirs(os.path.dirname(os.path.abspath(output_image_path)), exist_ok=True)
            pil_img.save(output_image_path, format='PNG')
            return output_image_path
        
        return pil_img
        
    except Exception as e:
        print(f"Error removing background: {str(e)}")
        return None

if __name__ == "__main__":
    # Example usage
    input_path = "path/to/input/image.jpg"
    output_path = "path/to/output/image_no_bg.png"
    remove_background(input_path, output_path)
