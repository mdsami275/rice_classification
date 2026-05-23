import os
import tensorflow as tf
from flask import Flask, request, render_template, redirect, url_for
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np

# --- Initialization ---
app = Flask(__name__)

# --- Configuration ---
# Define the path to the upload folder
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
# Define allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# --- Load the pre-trained Keras model ---
# Ensure the model file is in the same directory as this script
MODEL_PATH = 'rice_classification_model_final.keras'
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"🛑 Error loading model: {e}")
    # Exit if the model can't be loaded
    exit()

# Define the class names (must be in the same order as the training data)
CLASS_NAMES = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']

# --- Helper Functions ---
def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path, target_size=(224, 224)):
    """Load and preprocess the image for model prediction."""
    try:
        # Load the image
        img = Image.open(image_path)
        # Resize the image
        img = img.resize(target_size)
        # Convert the image to a numpy array
        img_array = np.array(img)
        # Ensure it's 3 channels (for RGB)
        if img_array.ndim == 2:
            img_array = np.stack((img_array,)*3, axis=-1)
        # Remove alpha channel if it exists
        if img_array.shape[2] == 4:
            img_array = img_array[:, :, :3]
            
        # Add a batch dimension and normalize the pixel values
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0  # Rescale to [0, 1]
        
        return img_array
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

# --- Flask Routes ---
@app.route('/', methods=['GET', 'POST'])
def upload_and_predict():
    if request.method == 'POST':
        # Check if a file was posted
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        
        # If the user does not select a file, the browser submits an empty file
        if file.filename == '':
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            # Secure the filename to prevent malicious file paths
            filename = secure_filename(file.filename)
            # Create the full path to save the file
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Preprocess the image and make a prediction
            processed_image = preprocess_image(filepath)
            
            if processed_image is not None:
                prediction = model.predict(processed_image)
                # Get the index of the highest probability
                predicted_class_index = np.argmax(prediction)
                # Get the corresponding class name
                predicted_class_name = CLASS_NAMES[predicted_class_index]
                # Get the confidence score
                confidence = np.max(prediction) * 100
                
                # Render the page again with the prediction results
                return render_template(
                    'index.html',
                    prediction_text=f'Predicted Variety: {predicted_class_name}',
                    confidence_text=f'Confidence: {confidence:.2f}%',
                    img_path=filepath
                )

    # For a GET request, just render the initial page
    return render_template('index.html', prediction_text='', img_path=None)

# --- Main execution ---
if __name__ == '__main__':
    # Create the uploads directory if it doesn't exist
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    # Run the app
    app.run(debug=True)