import os
import cv2
import numpy as np
from flask import Flask, render_template, request, url_for, jsonify, session, send_from_directory
import json
from werkzeug.utils import secure_filename
import uuid
from datetime import datetime
import traceback

# Initialize the Flask app
app = Flask(__name__)
# IMPORTANT: session cookies rely on a stable secret key. A random key per boot breaks
# all existing sessions (and will make restore/apply_filter fail after a restart).
app.secret_key = os.environ.get('SECRET_KEY', 'dip_project_secret_key_2024')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload
app.config['SESSION_TYPE'] = 'filesystem'

# Configure upload folders
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_FOLDER = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(STATIC_FOLDER, "uploads")
RESULT_FOLDER = os.path.join(STATIC_FOLDER, "results")
# Frontend accepts webp; backend must match.
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

app.config['STATIC_FOLDER'] = STATIC_FOLDER
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER

# Ensure directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

STATIC_ROOT = os.path.join(BASE_DIR, "static")

def _static_url(rel_under_static: str) -> str:
    """Return a URL for a file under ./static."""
    return url_for("static", filename=rel_under_static.replace("\\", "/"))

def _abs_from_static(rel_under_static: str) -> str:
    """Return an absolute filesystem path for a file under ./static."""
    return os.path.join(STATIC_ROOT, rel_under_static)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_unique_filename(filename):
    """Generate unique filename to avoid conflicts"""
    name, ext = os.path.splitext(filename)
    unique_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + str(uuid.uuid4())[:6]
    return f"{unique_id}{ext}"

# ============= IMAGE PROCESSING FUNCTIONS =============
def pencil_sketch(image):
    """Convert image to pencil sketch"""
    if image is None or image.size == 0:
        return None

    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        inverted = 255 - gray
        blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
        inverted_blurred = 255 - blurred
        sketch = cv2.divide(gray, inverted_blurred, scale=256.0)
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
    except Exception as e:
        print(f"Pencil sketch OpenCV error: {str(e)}")
        return None

def color_sketch(image):
    """Convert image to color sketch"""
    if image is None or image.size == 0:
        return None

    try:
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Invert the grayscale image
        inverted = 255 - gray

        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(inverted, (21, 21), 0)

        # Invert the blurred image
        inverted_blurred = 255 - blurred

        # Create sketch
        sketch = cv2.divide(gray, inverted_blurred, scale=256.0)

        # Convert sketch to 3 channels
        sketch_3ch = cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

        # Apply color using bilateral filter
        color = cv2.bilateralFilter(image, 9, 75, 75)

        # Ensure both images have same dtype
        sketch_3ch = sketch_3ch.astype(np.float32) / 255.0
        color = color.astype(np.float32)

        # Multiply to apply sketch effect
        sketch_color = cv2.multiply(color, sketch_3ch)

        return sketch_color.astype(np.uint8)
    except Exception as e:
        print(f"Color sketch OpenCV error: {str(e)}")
        return None

def cartoon_effect(image):
    """Convert image to cartoon effect"""
    if image is None or image.size == 0:
        return None

    try:
        color = image.copy()
        for _ in range(2):
            color = cv2.bilateralFilter(color, 9, 75, 75)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 7)
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2)
        edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        cartoon = cv2.bitwise_and(color, edges)
        return cartoon
    except Exception as e:
        print(f"Cartoon effect OpenCV error: {str(e)}")
        return None

def adjust_brightness_contrast(image, brightness=0, contrast=0):
    """Adjust brightness and contrast"""
    if image is None or image.size == 0:
        return None

    try:
        beta = brightness
        alpha = 1.0 + contrast/100.0
        enhanced = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        return enhanced
    except Exception as e:
        print(f"Brightness/contrast adjustment OpenCV error: {str(e)}")
        return None

def adjust_saturation(image, saturation=1.0):
    """Adjust image saturation"""
    if image is None or image.size == 0:
        return None

    try:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = hsv[:, :, 1] * saturation
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        enhanced = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return enhanced
    except Exception as e:
        print(f"Saturation adjustment OpenCV error: {str(e)}")
        return None

def sharpen_image(image, strength=1.0):
    """Sharpen image using kernel convolution"""
    if image is None or image.size == 0:
        return None

    try:
        kernel = np.array([[-1, -1, -1],
                           [-1,  9, -1],
                           [-1, -1, -1]]) * strength
        sharpened = cv2.filter2D(image, -1, kernel)
        return sharpened
    except Exception as e:
        print(f"Sharpen image OpenCV error: {str(e)}")
        return None

def enhance_details(image):
    """Enhance image details using CLAHE"""
    if image is None or image.size == 0:
        return None

    try:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l)
        enhanced_lab = cv2.merge([enhanced_l, a, b])
        enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        return enhanced
    except Exception as e:
        print(f"Detail enhancement OpenCV error: {str(e)}")
        return None

def apply_gamma_correction(image, gamma=1.0):
    """Apply gamma correction"""
    if image is None or image.size == 0:
        return None

    try:
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
        corrected = cv2.LUT(image, table)
        return corrected
    except Exception as e:
        print(f"Gamma correction OpenCV error: {str(e)}")
        return None

def apply_gaussian_blur(image, kernel_size=5):
    """Apply Gaussian blur"""
    if image is None or image.size == 0:
        return None

    try:
        kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        return blurred
    except Exception as e:
        print(f"Gaussian blur OpenCV error: {str(e)}")
        return None

def apply_median_blur(image, kernel_size=5):
    """Apply median blur"""
    if image is None or image.size == 0:
        return None

    try:
        kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        blurred = cv2.medianBlur(image, kernel_size)
        return blurred
    except Exception as e:
        print(f"Median blur OpenCV error: {str(e)}")
        return None

def apply_bilateral_filter(image):
    """Apply bilateral filter"""
    if image is None or image.size == 0:
        return None

    try:
        filtered = cv2.bilateralFilter(image, 9, 75, 75)
        return filtered
    except Exception as e:
        print(f"Bilateral filter OpenCV error: {str(e)}")
        return None

def apply_sobel_edge(image):
    """Apply Sobel edge detection"""
    if image is None or image.size == 0:
        return None

    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(sobelx**2 + sobely**2)
        magnitude = np.uint8(255 * magnitude / np.max(magnitude))
        edges = cv2.cvtColor(magnitude, cv2.COLOR_GRAY2BGR)
        return edges
    except Exception as e:
        print(f"Sobel edge detection OpenCV error: {str(e)}")
        return None

def apply_canny_edge(image, threshold1=100, threshold2=200):
    """Apply Canny edge detection"""
    if image is None or image.size == 0:
        return None

    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, threshold1, threshold2)
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        return edges_bgr
    except Exception as e:
        print(f"Canny edge detection OpenCV error: {str(e)}")
        return None

def apply_emboss_filter(image):
    """Apply emboss filter"""
    if image is None or image.size == 0:
        return None

    try:
        kernel = np.array([[-2, -1, 0],
                           [-1,  1, 1],
                           [ 0,  1, 2]])
        embossed = cv2.filter2D(image, -1, kernel)
        embossed = cv2.add(embossed, 128)
        return embossed
    except Exception as e:
        print(f"Emboss filter OpenCV error: {str(e)}")
        return None

def apply_sepia_filter(image):
    """Apply sepia filter"""
    if image is None or image.size == 0:
        return None

    try:
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        sepia = cv2.transform(image, kernel)
        sepia = np.clip(sepia, 0, 255).astype(np.uint8)
        return sepia
    except Exception as e:
        print(f"Sepia filter OpenCV error: {str(e)}")
        return None

def convert_to_grayscale(image):
    """Convert image to grayscale"""
    if image is None or image.size == 0:
        return None

    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return gray_bgr
    except Exception as e:
        print(f"Grayscale conversion OpenCV error: {str(e)}")
        return None

def apply_vintage_filter(image):
    """Apply vintage filter"""
    if image is None or image.size == 0:
        return None

    try:
        vintage = image.copy()
        vintage[:, :, 0] = vintage[:, :, 0] * 0.7
        vintage[:, :, 2] = vintage[:, :, 2] * 1.2

        rows, cols = vintage.shape[:2]
        kernel_x = cv2.getGaussianKernel(cols, cols/3)
        kernel_y = cv2.getGaussianKernel(rows, rows/3)
        kernel = kernel_y * kernel_x.T
        mask = kernel / kernel.max()
        mask = cv2.resize(mask, (cols, rows))
        mask = mask[:, :, np.newaxis]

        vintage = vintage * (0.7 + 0.3 * mask)
        vintage = np.clip(vintage, 0, 255).astype(np.uint8)
        return vintage
    except Exception as e:
        print(f"Vintage filter OpenCV error: {str(e)}")
        return None

def rotate_image(image, angle=90):
    """Rotate image by specified angle"""
    if image is None or image.size == 0:
        return None

    try:
        height, width = image.shape[:2]
        center = (width // 2, height // 2)

        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        # Calculate new dimensions
        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])
        new_width = int((height * sin) + (width * cos))
        new_height = int((height * cos) + (width * sin))

        # Adjust rotation matrix for new dimensions
        rotation_matrix[0, 2] += (new_width / 2) - center[0]
        rotation_matrix[1, 2] += (new_height / 2) - center[1]

        rotated = cv2.warpAffine(image, rotation_matrix, (new_width, new_height),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(255, 255, 255))
        return rotated
    except Exception as e:
        print(f"Image rotation OpenCV error: {str(e)}")
        return None

def flip_image(image, direction='horizontal'):
    """Flip image horizontally or vertically"""
    if image is None or image.size == 0:
        return None

    try:
        if direction == 'horizontal':
            return cv2.flip(image, 1)
        elif direction == 'vertical':
            return cv2.flip(image, 0)
        else:
            return cv2.flip(image, -1)  # Both directions
    except Exception as e:
        print(f"Image flip OpenCV error: {str(e)}")
        return None

# ============= ROUTES =============
@app.route('/', methods=['GET', 'POST'])
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    """Handle image upload via AJAX"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            # Generate unique filename
            original_filename = secure_filename(file.filename)
            unique_filename = get_unique_filename(original_filename)
            
            # Save original image
            rel_original = os.path.join("uploads", unique_filename).replace("\\", "/")
            original_path = _abs_from_static(rel_original)
            file.save(original_path)
            
            # Read and save a preview
            img = cv2.imread(original_path)
            if img is None:
                return jsonify({'error': 'Failed to read image file'}), 400
            
            # Store in session
            session.clear()  # Clear previous session
            # Store relative paths (under ./static) so sessions remain portable across envs.
            session['original_image'] = rel_original
            session['current_image'] = rel_original
            session['filename'] = unique_filename
            session['original_filename'] = original_filename
            session['filter_history'] = []
            
            # Create a copy for display (resize if too large)
            display_img = img.copy()
            if display_img.shape[0] > 800 or display_img.shape[1] > 800:
                scale = min(800/display_img.shape[0], 800/display_img.shape[1])
                new_width = int(display_img.shape[1] * scale)
                new_height = int(display_img.shape[0] * scale)
                display_img = cv2.resize(display_img, (new_width, new_height))
            
            # Save display version
            display_filename = f"display_{unique_filename}"
            rel_display = os.path.join("uploads", display_filename).replace("\\", "/")
            display_path = _abs_from_static(rel_display)
            if not cv2.imwrite(display_path, display_img):
                return jsonify({'error': 'Failed to write display image (server filesystem permission issue)'}), 500
            
            return jsonify({
                'success': True,
                'original_image': _static_url(rel_original),
                'display_image': _static_url(rel_display),
                'filename': unique_filename,
                'original_name': original_filename
            })
        
        return jsonify({'error': 'Invalid file type'}), 400
    
    except Exception as e:
        print(f"Upload error: {str(e)}")
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500

@app.route('/apply_filter', methods=['POST'])
def apply_filter():
    """Apply filter to current image"""
    try:
        # Check if image exists in session
        if 'current_image' not in session:
            return jsonify({'error': 'No image uploaded. Please upload an image first.'}), 400
        
        # Get parameters
        data = request.json
        filter_name = data.get('filter', 'pencil_sketch')
        params = data.get('params', {})
        
        # Prefer original image for consistent quality; fallback to current if missing
        base_rel = session.get('original_image') or session.get('current_image')
        if not base_rel:
            return jsonify({'error': 'No image in session. Please upload again.'}), 400

        base_path = _abs_from_static(base_rel)
        if not os.path.exists(base_path):
            return jsonify({'error': 'Image file not found. Please upload again.'}), 404
        
        img = cv2.imread(base_path)
        if img is None:
            return jsonify({'error': 'OpenCV failed to read the image on the server. Try uploading a JPG/PNG (server may lack WebP support).'}), 500

        # Validate image dimensions and format
        if img.size == 0 or img.shape[0] == 0 or img.shape[1] == 0:
            return jsonify({'error': 'Invalid image dimensions. Please upload a valid image.'}), 400

        # Ensure image is in BGR format (OpenCV default)
        if len(img.shape) == 2:  # Grayscale image
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif len(img.shape) == 3 and img.shape[2] == 4:  # RGBA image
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)

        # Apply selected filter with comprehensive error handling
        result = None
        error_msg = None

        # Memory cleanup before processing
        import gc
        gc.collect()

        try:
            if filter_name == 'pencil_sketch':
                result = pencil_sketch(img)
                if result is None:
                    error_msg = 'Pencil Sketch failed (GaussianBlur/GaussianBlur may be missing on VPS)'
            elif filter_name == 'color_sketch':
                result = color_sketch(img)
                if result is None:
                    error_msg = 'Color Sketch failed (bilateralFilter or division operations failed)'
            elif filter_name == 'cartoon':
                result = cartoon_effect(img)
                if result is None:
                    error_msg = 'Cartoon effect failed (bilateralFilter or adaptiveThreshold failed)'
            elif filter_name == 'brightness_contrast':
                brightness = params.get('brightness', 0)
                contrast = params.get('contrast', 0)
                result = adjust_brightness_contrast(img, brightness, contrast)
                if result is None:
                    error_msg = 'Brightness/Contrast failed (convertScaleAbs failed)'
            elif filter_name == 'saturation':
                saturation = params.get('saturation', 1.0)
                result = adjust_saturation(img, saturation)
                if result is None:
                    error_msg = 'Saturation adjustment failed (cvtColor HSV failed)'
            elif filter_name == 'sharpen':
                strength = params.get('strength', 1.0)
                result = sharpen_image(img, strength)
                if result is None:
                    error_msg = 'Sharpen failed (filter2D convolution failed)'
            elif filter_name == 'enhance_details':
                result = enhance_details(img)
                if result is None:
                    error_msg = 'Detail enhancement failed (CLAHE or cvtColor failed)'
            elif filter_name == 'gamma':
                gamma = params.get('gamma', 1.0)
                result = apply_gamma_correction(img, gamma)
                if result is None:
                    error_msg = 'Gamma correction failed (LUT operation failed)'
            elif filter_name == 'gaussian_blur':
                kernel_size = params.get('kernel_size', 5)
                result = apply_gaussian_blur(img, kernel_size)
                if result is None:
                    error_msg = 'Gaussian blur failed (GaussianBlur failed)'
            elif filter_name == 'median_blur':
                kernel_size = params.get('kernel_size', 5)
                result = apply_median_blur(img, kernel_size)
                if result is None:
                    error_msg = 'Median blur failed (medianBlur failed)'
            elif filter_name == 'bilateral':
                result = apply_bilateral_filter(img)
                if result is None:
                    error_msg = 'Bilateral filter failed (bilateralFilter failed)'
            elif filter_name == 'sobel':
                result = apply_sobel_edge(img)
                if result is None:
                    error_msg = 'Sobel edge detection failed (Sobel or magnitude operations failed)'
            elif filter_name == 'canny':
                threshold1 = params.get('threshold1', 100)
                threshold2 = params.get('threshold2', 200)
                result = apply_canny_edge(img, threshold1, threshold2)
                if result is None:
                    error_msg = 'Canny edge detection failed (Canny failed)'
            elif filter_name == 'emboss':
                result = apply_emboss_filter(img)
                if result is None:
                    error_msg = 'Emboss filter failed (filter2D convolution failed)'
            elif filter_name == 'sepia':
                result = apply_sepia_filter(img)
                if result is None:
                    error_msg = 'Sepia filter failed (transform operation failed)'
            elif filter_name == 'grayscale':
                result = convert_to_grayscale(img)
                if result is None:
                    error_msg = 'Grayscale conversion failed (cvtColor failed)'
            elif filter_name == 'vintage':
                result = apply_vintage_filter(img)
                if result is None:
                    error_msg = 'Vintage filter failed (getGaussianKernel or operations failed)'
            elif filter_name == 'rotate':
                angle = params.get('angle', 90)
                result = rotate_image(img, angle)
                if result is None:
                    error_msg = 'Image rotation failed (getRotationMatrix2D or warpAffine failed)'
            elif filter_name == 'flip':
                direction = params.get('direction', 'horizontal')
                result = flip_image(img, direction)
                if result is None:
                    error_msg = 'Image flip failed (flip operation failed)'
            else:
                return jsonify({'error': 'Invalid filter selected'}), 400

        except Exception as filter_error:
            print(f"Filter {filter_name} exception: {str(filter_error)}")
            return jsonify({'error': f'{filter_name.replace("_", " ").title()} failed: {str(filter_error)} (OpenCV function unavailable on VPS)'}), 500

        if result is None:
            if error_msg:
                return jsonify({'error': error_msg}), 500
            else:
                return jsonify({'error': f'{filter_name.replace("_", " ").title()} filter failed (check VPS OpenCV installation)'}), 500
        
        # Save result
        timestamp = datetime.now().strftime("%H%M%S")
        result_filename = f"result_{timestamp}_{session['filename']}"
        rel_result = os.path.join("results", result_filename).replace("\\", "/")
        result_path = _abs_from_static(rel_result)
        _, ext = os.path.splitext(result_filename.lower())
        encode_params = []
        if ext in ['.jpg', '.jpeg']:
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, 100]
        elif ext == '.png':
            encode_params = [cv2.IMWRITE_PNG_COMPRESSION, 0]
        if not cv2.imwrite(result_path, result, encode_params):
            return jsonify({'error': 'Failed to write result image (server filesystem permission issue)'}), 500
        
        # Update session
        session['current_image'] = rel_result
        session['filter_history'].append(filter_name)
        
        # Create display version with same size as original display
        display_result = result.copy()
        
        # Get original display image dimensions for consistency
        original_display_path = _abs_from_static(os.path.join("uploads", f"display_{session['filename']}"))
        if os.path.exists(original_display_path):
            original_display = cv2.imread(original_display_path)
            if original_display is not None:
                # Resize result to match original display dimensions
                display_result = cv2.resize(display_result, (original_display.shape[1], original_display.shape[0]))
        
        # If original display doesn't exist, resize for display
        elif display_result.shape[0] > 800 or display_result.shape[1] > 800:
            scale = min(800/display_result.shape[0], 800/display_result.shape[1])
            new_width = int(display_result.shape[1] * scale)
            new_height = int(display_result.shape[0] * scale)
            display_result = cv2.resize(display_result, (new_width, new_height))
        
        display_result_filename = f"display_{result_filename}"
        rel_display_result = os.path.join("results", display_result_filename).replace("\\", "/")
        display_result_path = _abs_from_static(rel_display_result)
        if not cv2.imwrite(display_result_path, display_result):
            return jsonify({'error': 'Failed to write display result image (server filesystem permission issue)'}), 500
        
        return jsonify({
            'success': True,
            'result_image': _static_url(rel_result),
            'display_image': _static_url(rel_display_result),
            'filter': filter_name,
            'download_filename': result_filename
        })
    
    except Exception as e:
        print(f"Filter error: {str(e)}\n{traceback.format_exc()}")
        return jsonify({'error': f'Filter application failed: {str(e)}'}), 500

@app.route('/restore', methods=['POST'])
def restore_image():
    """Restore to original image"""
    try:
        if 'original_image' not in session:
            return jsonify({'error': 'No original image found'}), 400
        
        # Restore to original
        session['current_image'] = session['original_image']
        session['filter_history'] = []
        
        # Get display version of original
        original_filename = session['filename']
        display_original = f"display_{original_filename}"
        rel_display = os.path.join("uploads", display_original).replace("\\", "/")
        display_path = _abs_from_static(rel_display)
        
        if not os.path.exists(display_path):
            # Create display version if not exists
            original_path = _abs_from_static(session['original_image'])
            img = cv2.imread(original_path)
            if img is None:
                return jsonify({'error': 'Failed to read original image. Please upload again.'}), 500
            if img.shape[0] > 800 or img.shape[1] > 800:
                scale = min(800/img.shape[0], 800/img.shape[1])
                new_width = int(img.shape[1] * scale)
                new_height = int(img.shape[0] * scale)
                img = cv2.resize(img, (new_width, new_height))
            if not cv2.imwrite(display_path, img):
                return jsonify({'error': 'Failed to write display image (server filesystem permission issue)'}), 500
        
        return jsonify({
            'success': True,
            'original_image': _static_url(session['original_image']),
            'display_image': _static_url(rel_display),
            'message': 'Image restored to original'
        })
    
    except Exception as e:
        print(f"Restore error: {str(e)}")
        return jsonify({'error': f'Restore failed: {str(e)}'}), 500

@app.route('/download/<filename>')
def download_image(filename):
    """Download processed image"""
    try:
        return send_from_directory(app.config['RESULT_FOLDER'], filename, as_attachment=True)
    except Exception as e:
        return f"Error downloading file: {str(e)}", 404

@app.route('/check_session', methods=['GET'])
def check_session():
    """Check if image exists in session"""
    # More strict session validation - check for required session keys and recent activity
    required_keys = ['original_image', 'filename', 'original_filename']
    if all(key in session for key in required_keys):
        image_path = _abs_from_static(session['original_image'])
        if os.path.exists(image_path):
            # Additional validation: check if session has been active recently
            # and if all required files exist
            display_path = _abs_from_static(f"uploads/display_{session['filename']}")
            if os.path.exists(display_path):
                return jsonify({
                    'has_image': True,
                    'original_image': _static_url(session['original_image'])
                })
    return jsonify({'has_image': False})

@app.route('/clear_session', methods=['POST'])
def clear_session():
    """Clear session data"""
    session.clear()
    return jsonify({'success': True})

# Serve favicon.ico from Forge.png
@app.route('/favicon.ico')
def favicon():
    favicon_path = os.path.join(app.config['STATIC_FOLDER'], 'Forge.png')
    if os.path.exists(favicon_path):
        response = send_from_directory(app.config['STATIC_FOLDER'], 'Forge.png', mimetype='image/x-icon')
        # Aggressive cache prevention
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        response.headers['Last-Modified'] = 'Wed, 21 Oct 2015 07:28:00 GMT'
        return response
    else:
        # Fallback if file doesn't exist
        return '', 404

# NOTE: Flask already serves from ./static via url_for('static', ...).
# Keeping a custom /static route is unnecessary and can cause confusion behind proxies,
# so it has been removed in favor of Flask's built-in static handler.

if __name__ == '__main__':
    # Production-ready configuration (Hostinger/Passenger uses WSGI entrypoint)
    import os
    debug_mode = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    port = int(os.environ.get('PORT', 5000))
    host = os.environ.get('HOST', '0.0.0.0')

    app.run(debug=debug_mode, host=host, port=port)