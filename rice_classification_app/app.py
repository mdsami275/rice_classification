import os
import tensorflow as tf
from flask import Flask, request, render_template, redirect, url_for, send_from_directory # Added send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np

# --- Initialization ---
app = Flask(__name__)

# --- Configuration ---
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# --- Load the pre-trained Keras model ---
# Use the correct model filename
MODEL_PATH = 'rice_classification_model_final.keras' # Or .keras if you are using that format and fixed version issues
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"🛑 Error loading model: {e}")
    exit()

# Define the class names (in the same order as training data)
CLASS_NAMES = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']

# --- Helper Functions ---
def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path, target_size=(224, 224)):
    """Load and preprocess the image for model prediction."""
    try:
        img = Image.open(image_path)
        img = img.resize(target_size)
        img_array = np.array(img)
        
        # Ensure 3 channels (RGB)
        if img_array.ndim == 2:
            img_array = np.stack((img_array,)*3, axis=-1)
        if img_array.shape[2] == 4:
            img_array = img_array[:, :, :3]
            
        # Add batch dimension and normalize
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0  # Rescale to [0, 1]
        
        return img_array
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

# --- Flask Routes ---
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serves files from the UPLOAD_FOLDER."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/', methods=['GET', 'POST'])
def upload_and_predict():
    """Handles file uploads and predictions."""
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            processed_image = preprocess_image(filepath)
            
            if processed_image is not None:
                prediction = model.predict(processed_image)
                predicted_class_index = np.argmax(prediction)
                predicted_class_name = CLASS_NAMES[predicted_class_index]
                confidence = np.max(prediction) * 100
                
                # Pass the filename (not full path) to the template
                return render_template(
                    'index.html',
                    prediction_text=f'Predicted Variety: {predicted_class_name}',
                    confidence_text=f'Confidence: {confidence:.2f}%',
                    filename=filename # Use filename for the uploaded_file route
                )

    # Render initial page or if POST failed before prediction
    return render_template('index.html', prediction_text='', filename=None)

# --- Main execution ---
if __name__ == '__main__':
    # Create uploads directory if it doesn't exist
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    # Run the app in debug mode
    app.run(debug=True)