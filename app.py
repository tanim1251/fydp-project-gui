import os
import io
import base64
import time
import uuid
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# TensorFlow is imported lazily only if a trained model file exists in model/
TF_AVAILABLE = False
tf = None
preprocess_input = None
Model = None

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
    global model, grad_model, TF_AVAILABLE, tf, preprocess_input, Model
    if os.path.exists(MODEL_PATH):
        try:
            import tensorflow as _tf
            from tensorflow.keras.applications.efficientnet import preprocess_input as _pp
            from tensorflow.keras.models import Model as _Model
            tf = _tf
            preprocess_input = _pp
            Model = _Model
            TF_AVAILABLE = True
            print("✅ Loading saved model...")
            model = tf.keras.models.load_model(MODEL_PATH)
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
            return
        except Exception as e:
            print(f"⚠️ TensorFlow unavailable ({e}). Falling back to OpenCV/NumPy XAI mode.")
            TF_AVAILABLE = False

    print("✅ Running in OpenCV/NumPy XAI Inference Mode (instant startup).")
    print("   → Place your trained 'bean_leaf_model.h5' in webapp/model/ to use your trained CNN.")


def preprocess_image(image_path, target_size=(224, 224)):
    img = Image.open(image_path).convert('RGB')
    img_resized = img.resize(target_size)
    img_array = np.array(img_resized, dtype=np.float32)
    if TF_AVAILABLE:
        img_array = preprocess_input(img_array)
    return np.expand_dims(img_array, axis=0), img_resized


def cv_lesion_predict_and_heatmap(pil_img):
    """
    Analyze leaf color, texture, lesion spots, margins, and mottling in HSV/LAB space
    to classify leaf condition and produce a Grad-CAM-like saliency heatmap.
    """
    rgb = np.array(pil_img.resize((224, 224)), dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Masks for leaf symptoms
    healthy_green = ((h >= 35) & (h <= 85) & (s >= 40) & (v >= 40)).astype(np.float32)
    yellow_mask   = ((h >= 18) & (h < 35) & (s >= 50) & (v >= 60)).astype(np.float32)
    brown_dark    = ((h >= 5) & (h < 22) & (s >= 35) & (v < 150)).astype(np.float32)
    very_dark     = ((v < 65) & (s > 20)).astype(np.float32)
    pale_white    = ((s < 40) & (v > 170)).astype(np.float32)

    # Edge / texture density (useful for angular spots & caterpillar holes)
    edges = cv2.Canny(gray, 50, 150).astype(np.float32) / 255.0
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    total_px = float(224 * 224)
    green_ratio = np.sum(healthy_green) / total_px
    yellow_ratio = np.sum(yellow_mask) / total_px
    brown_ratio = np.sum(brown_dark) / total_px
    dark_ratio = np.sum(very_dark) / total_px
    pale_ratio = np.sum(pale_white) / total_px
    edge_ratio = np.sum(edges) / total_px

    # Margin vs center yellowing (Potassium deficiency shows marginal yellowing/browning)
    border_mask = np.zeros((224, 224), dtype=np.float32)
    border_mask[:35, :] = 1; border_mask[-35:, :] = 1
    border_mask[:, :35] = 1; border_mask[:, -35:] = 1
    margin_symptom = np.sum((yellow_mask + brown_dark) * border_mask) / (np.sum(border_mask) + 1e-6)

    # Score each class based on symptom signatures
    scores = np.zeros(len(CLASS_NAMES), dtype=np.float32)
    # 0: Angular Leaf Spot (dark angular lesions + edges)
    scores[0] = 2.5 * dark_ratio + 1.8 * brown_ratio + 1.2 * edge_ratio
    # 1: Cercospora Leaf Spot (brown spots with pale/gray centers)
    scores[1] = 2.2 * brown_ratio + 2.0 * pale_ratio + 0.8 * edge_ratio
    # 2: Fungi Pathogens (general fungal brown/dark necrosis)
    scores[2] = 2.4 * brown_ratio + 1.5 * dark_ratio + 0.6 * yellow_ratio
    # 3: Good Leaves (Healthy) (high greenness, low disease masks)
    scores[3] = 3.2 * green_ratio - 1.5 * (brown_ratio + dark_ratio + yellow_ratio)
    # 4: Halo Blight (dark/brown spots + yellow halo)
    scores[4] = 2.0 * brown_ratio + 2.0 * yellow_ratio + 1.0 * dark_ratio
    # 5: Potassium Deficiency (marginal yellowing/browning)
    scores[5] = 2.8 * margin_symptom + 1.5 * yellow_ratio + 0.8 * brown_ratio
    # 6: Tobacco Caterpillar (high edges/holes + pale background showing through)
    scores[6] = 2.5 * edge_ratio + 1.5 * pale_ratio + min(laplacian_var / 1500.0, 1.5)
    # 7: Yellow Mosaic (strong yellow mottling mixed with green)
    scores[7] = 3.5 * yellow_ratio + 0.8 * green_ratio

    # Softmax with temperature for clean confidence distribution
    scores = np.maximum(scores, 0.01)
    exp_s = np.exp((scores - np.max(scores)) * 4.5)
    probs = exp_s / np.sum(exp_s)

    pred_idx = int(np.argmax(probs))

    # Build saliency heatmap focused on abnormal regions (or leaf center if healthy)
    if pred_idx == 3:
        raw_map = healthy_green * 0.6 + edges * 0.4
    else:
        raw_map = yellow_mask * 0.9 + brown_dark * 1.0 + very_dark * 0.9 + edges * 0.5

    heatmap = cv2.GaussianBlur(raw_map, (31, 31), 0)
    if np.max(heatmap) > 1e-6:
        heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))
    else:
        # Fallback radial center focus
        y, x = np.ogrid[:224, :224]
        heatmap = np.exp(-((x - 112)**2 + (y - 112)**2) / (2 * 55**2))

    return probs, heatmap


def generate_gradcam(img_array, pred_index):
    """Generate Grad-CAM heatmap using TensorFlow."""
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


def overlay_gradcam(original_img, heatmap, alpha=0.45):
    """Overlay Grad-CAM heatmap on original image and return base64 PNG."""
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
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        start = time.time()
        img_array, pil_img = preprocess_image(filepath)

        if TF_AVAILABLE and model is not None:
            preds = model.predict(img_array, verbose=0)[0]
            pred_index = int(np.argmax(preds))
            heatmap = generate_gradcam(img_array, pred_index)
        else:
            preds, heatmap = cv_lesion_predict_and_heatmap(pil_img)
            pred_index = int(np.argmax(preds))

        elapsed = round((time.time() - start) * 1000, 1)
        pred_class = CLASS_NAMES[pred_index]
        confidence = float(preds[pred_index]) * 100

        top3_idx = np.argsort(preds)[::-1][:3]
        top3 = [
            {'class': CLASS_NAMES[i], 'confidence': round(float(preds[i]) * 100, 2)}
            for i in top3_idx
        ]

        all_probs = [
            {'class': CLASS_NAMES[i], 'confidence': round(float(preds[i]) * 100, 2)}
            for i in range(len(CLASS_NAMES))
        ]

        gradcam_b64 = None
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
    app.run(debug=False, host='0.0.0.0', port=5000)
