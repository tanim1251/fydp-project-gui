import os
import io
import base64
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB5
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.models import Model
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import uuid
import time

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# ─── Disease Classes ──────────────────────────────────────────────────────────
CLASS_NAMES = [
    'Angular Leaf Spot',
    'Cercospora Leaf Spot',
    'Fungi Pathogens',
    'Good Leaves (Healthy)',
    'Halo Blight',
    'Potassium Deficiency',
    'Tobacco Caterpillar',
    'Yellow Mosaic'
]

CLASS_INFO = {
    'Angular Leaf Spot': {
        'type': 'Bacterial',
        'icon': '🦠',
        'color': '#e74c3c',
        'severity': 'High',
        'description': 'Caused by Pseudomonas syringae pv. phaseolicola. Appears as water-soaked, angular lesions on leaves limited by leaf veins.',
        'treatment': 'Apply copper-based bactericides. Remove infected plant debris. Use disease-free seeds. Practice crop rotation.',
        'prevention': 'Use resistant varieties, avoid overhead irrigation, maintain proper plant spacing.'
    },
    'Cercospora Leaf Spot': {
        'type': 'Fungal',
        'icon': '🍄',
        'color': '#e67e22',
        'severity': 'Medium',
        'description': 'Caused by Cercospora canescens. Shows circular spots with grayish-white centers and dark brown margins.',
        'treatment': 'Apply fungicides containing mancozeb or chlorothalonil. Remove severely infected leaves.',
        'prevention': 'Improve air circulation, avoid wet foliage, use resistant varieties.'
    },
    'Fungi Pathogens': {
        'type': 'Fungal',
        'icon': '🍄',
        'color': '#8e44ad',
        'severity': 'High',
        'description': 'General fungal infection affecting bean leaves. Causes discoloration, wilting, and necrosis of leaf tissue.',
        'treatment': 'Apply broad-spectrum fungicides. Improve drainage. Remove infected plant parts.',
        'prevention': 'Ensure proper drainage, avoid overcrowding, apply preventive fungicides.'
    },
    'Good Leaves (Healthy)': {
        'type': 'Healthy',
        'icon': '✅',
        'color': '#27ae60',
        'severity': 'None',
        'description': 'The leaf appears healthy with no visible signs of disease or nutrient deficiency.',
        'treatment': 'No treatment needed. Continue regular care.',
        'prevention': 'Maintain good agricultural practices, regular monitoring, balanced fertilization.'
    },
    'Halo Blight': {
        'type': 'Bacterial',
        'icon': '🦠',
        'color': '#c0392b',
        'severity': 'High',
        'description': 'Caused by Pseudomonas savastanoi pv. phaseolicola. Shows small, water-soaked spots surrounded by a yellow halo.',
        'treatment': 'Apply copper-based sprays. Remove and destroy infected plant material. Use certified disease-free seeds.',
        'prevention': 'Avoid working with wet plants, use resistant cultivars, practice 2-3 year crop rotation.'
    },
    'Potassium Deficiency': {
        'type': 'Nutritional',
        'icon': '🌿',
        'color': '#f39c12',
        'severity': 'Medium',
        'description': 'Nutrient deficiency causing yellowing and browning of leaf margins, starting with older leaves.',
        'treatment': 'Apply potassium-rich fertilizers (potassium sulfate or potassium chloride). Conduct soil pH test.',
        'prevention': 'Regular soil testing, balanced fertilization program, proper irrigation management.'
    },
    'Tobacco Caterpillar': {
        'type': 'Pest',
        'icon': '🐛',
        'color': '#16a085',
        'severity': 'High',
        'description': 'Spodoptera litura larvae feed on leaf tissue causing irregular holes, defoliation, and significant yield loss.',
        'treatment': 'Apply insecticides (spinosad, chlorpyrifos). Use biological controls like Bacillus thuringiensis (Bt).',
        'prevention': 'Install pheromone traps, encourage natural predators, monitor plants regularly, intercrop with repellent plants.'
    },
    'Yellow Mosaic': {
        'type': 'Viral',
        'icon': '🧬',
        'color': '#d35400',
        'severity': 'Very High',
        'description': 'Caused by Bean Yellow Mosaic Virus (BYMV) transmitted by aphids. Causes yellow-green mottling pattern on leaves.',
        'treatment': 'No cure for viral infections. Remove and destroy infected plants immediately to prevent spread. Control aphid vectors.',
        'prevention': 'Use virus-free seeds, control aphid populations, use reflective mulches, plant resistant varieties.'
    }
}

SEVERITY_COLOR = {
    'None': '#27ae60',
    'Medium': '#f39c12',
    'High': '#e74c3c',
    'Very High': '#c0392b'
}

# ─── Model Loading ─────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join('model', 'bean_leaf_model.h5')
model = None
grad_model = None

def load_model():
    global model, grad_model
    if os.path.exists(MODEL_PATH):
        print("✅ Loading saved model...")
        model = tf.keras.models.load_model(MODEL_PATH)
    else:
        print("⚡ No saved model found. Building EfficientNetB5 architecture for inference...")
        base = EfficientNetB5(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        x = base.output
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        predictions = tf.keras.layers.Dense(len(CLASS_NAMES), activation='softmax')(x)
        model = Model(inputs=base.input, outputs=predictions)
        print("⚠️  Using ImageNet pretrained weights (untrained on bean diseases).")
        print("   → Place your trained 'bean_leaf_model.h5' in the model/ folder for real predictions.")

    # Grad-CAM model (last conv layer)
    last_conv_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer.name
            break
    if last_conv_layer:
        grad_model = Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_layer).output, model.output]
        )
    print(f"✅ Model ready! Last conv layer: {last_conv_layer}")

def preprocess_image(image_path, target_size=(224, 224)):
    img = Image.open(image_path).convert('RGB')
    img = img.resize(target_size)
    img_array = np.array(img, dtype=np.float32)
    img_array = preprocess_input(img_array)
    return np.expand_dims(img_array, axis=0), img

def generate_gradcam(img_array, pred_index):
    """Generate Grad-CAM heatmap."""
    if grad_model is None:
        return None
    try:
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            loss = predictions[:, pred_index]
        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception as e:
        print(f"Grad-CAM error: {e}")
        return None

def overlay_gradcam(original_img, heatmap, alpha=0.4):
    """Overlay Grad-CAM on original image and return base64 string."""
    try:
        orig = np.array(original_img.resize((224, 224)))
        heatmap_resized = cv2.resize(heatmap, (224, 224))
        heatmap_colored = np.uint8(255 * heatmap_resized)
        heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        superimposed = heatmap_colored * alpha + orig * (1 - alpha)
        superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.patch.set_facecolor('#0f172a')
        for ax in axes:
            ax.set_facecolor('#0f172a')
            ax.axis('off')

        axes[0].imshow(orig)
        axes[0].set_title('Original Image', color='white', fontsize=14, fontweight='bold', pad=10)

        axes[1].imshow(heatmap_resized, cmap='jet')
        axes[1].set_title('Grad-CAM Heatmap', color='white', fontsize=14, fontweight='bold', pad=10)

        axes[2].imshow(superimposed)
        axes[2].set_title('XAI Overlay', color='white', fontsize=14, fontweight='bold', pad=10)

        plt.tight_layout(pad=2)
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', facecolor='#0f172a', dpi=100)
        plt.close()
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')
    except Exception as e:
        print(f"Overlay error: {e}")
        return None

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', classes=CLASS_NAMES, class_info=CLASS_INFO)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    allowed = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}
    ext = file.filename.rsplit('.', 1)[-1].lower()
    if ext not in allowed:
        return jsonify({'error': 'Invalid file type. Use PNG, JPG, JPEG, WEBP or BMP.'}), 400

    try:
        filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        start = time.time()
        img_array, pil_img = preprocess_image(filepath)
        preds = model.predict(img_array, verbose=0)[0]
        elapsed = round((time.time() - start) * 1000, 1)

        pred_index = int(np.argmax(preds))
        pred_class = CLASS_NAMES[pred_index]
        confidence = float(preds[pred_index]) * 100

        # Top 3 predictions
        top3_idx = np.argsort(preds)[::-1][:3]
        top3 = [
            {'class': CLASS_NAMES[i], 'confidence': round(float(preds[i]) * 100, 2)}
            for i in top3_idx
        ]

        # All class probabilities
        all_probs = [
            {'class': CLASS_NAMES[i], 'confidence': round(float(preds[i]) * 100, 2)}
            for i in range(len(CLASS_NAMES))
        ]

        # Grad-CAM
        gradcam_b64 = None
        heatmap = generate_gradcam(img_array, pred_index)
        if heatmap is not None:
            gradcam_b64 = overlay_gradcam(pil_img, heatmap)

        info = CLASS_INFO.get(pred_class, {})

        return jsonify({
            'success': True,
            'predicted_class': pred_class,
            'confidence': round(confidence, 2),
            'inference_time_ms': elapsed,
            'top3': top3,
            'all_probs': all_probs,
            'gradcam': gradcam_b64,
            'uploaded_image': filename,
            'disease_info': info,
            'severity_color': SEVERITY_COLOR.get(info.get('severity', 'None'), '#27ae60')
        })

    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
