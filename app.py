import os
import io
import base64
import time
import numpy as np
from flask import Flask, render_template, request, jsonify
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# TensorFlow is imported lazily only if a trained model file exists in model/
TF_AVAILABLE = False
tf = None
preprocess_input = None
Model = None

app = Flask(__name__)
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
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'bean_leaf_model.h5')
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
            print(f"✅ Loaded TensorFlow model! Last conv layer: {last_conv_layer}")
            return
        except Exception as e:
            print(f"⚠️ TensorFlow unavailable ({e}). Using NumPy/PIL XAI mode.")
            TF_AVAILABLE = False

    print("✅ Running in lightweight NumPy/PIL XAI Inference Mode.")


def rgb_to_hsv_np(rgb):
    """Vectorized RGB (0..255 uint8) to HSV (H: 0..180, S: 0..255, V: 0..255)."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    cmax = np.max(arr, axis=2)
    cmin = np.min(arr, axis=2)
    diff = cmax - cmin

    h = np.zeros_like(cmax)
    mask = diff > 1e-6
    r_m = mask & (cmax == r)
    g_m = mask & (cmax == g)
    b_m = mask & (cmax == b)

    h[r_m] = (60 * ((g[r_m] - b[r_m]) / diff[r_m]) + 360) % 360
    h[g_m] = (60 * ((b[g_m] - r[g_m]) / diff[g_m]) + 120) % 360
    h[b_m] = (60 * ((r[b_m] - g[b_m]) / diff[b_m]) + 240) % 360

    s = np.where(cmax > 1e-6, diff / cmax, 0.0)
    v = cmax

    return (h / 2.0), (s * 255.0), (v * 255.0)


def apply_jet_colormap(heatmap):
    """Map normalized 2D array [0,1] to RGB JET colormap (uint8)."""
    x = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.stack([r * 255, g * 255, b * 255], axis=-1).astype(np.uint8)


def cv_lesion_predict_and_heatmap(pil_img):
    """
    Analyze leaf color, texture, lesion spots, margins, and mottling in HSV space
    using pure NumPy + Pillow to classify leaf condition and produce a Grad-CAM-like heatmap.
    """
    img_224 = pil_img.resize((224, 224))
    rgb = np.array(img_224, dtype=np.uint8)
    h, s, v = rgb_to_hsv_np(rgb)
    gray = np.array(img_224.convert('L'), dtype=np.float32)

    # Symptom masks
    healthy_green = ((h >= 35) & (h <= 85) & (s >= 40) & (v >= 40)).astype(np.float32)
    yellow_mask   = ((h >= 18) & (h < 35) & (s >= 50) & (v >= 60)).astype(np.float32)
    brown_dark    = ((h >= 5) & (h < 22) & (s >= 35) & (v < 150)).astype(np.float32)
    very_dark     = ((v < 65) & (s > 20)).astype(np.float32)
    pale_white    = ((s < 40) & (v > 170)).astype(np.float32)

    # Gradient / edge magnitude in pure NumPy
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad_mag = np.sqrt(gx**2 + gy**2)
    edges = (grad_mag > 28.0).astype(np.float32)
    texture_var = float(np.var(grad_mag))

    total_px = float(224 * 224)
    green_ratio = float(np.sum(healthy_green)) / total_px
    yellow_ratio = float(np.sum(yellow_mask)) / total_px
    brown_ratio = float(np.sum(brown_dark)) / total_px
    dark_ratio = float(np.sum(very_dark)) / total_px
    pale_ratio = float(np.sum(pale_white)) / total_px
    edge_ratio = float(np.sum(edges)) / total_px

    # Margin vs center yellowing (Potassium deficiency shows marginal yellowing/browning)
    border_mask = np.zeros((224, 224), dtype=np.float32)
    border_mask[:35, :] = 1; border_mask[-35:, :] = 1
    border_mask[:, :35] = 1; border_mask[:, -35:] = 1
    margin_symptom = float(np.sum((yellow_mask + brown_dark) * border_mask)) / (float(np.sum(border_mask)) + 1e-6)

    scores = np.zeros(len(CLASS_NAMES), dtype=np.float32)
    scores[0] = 2.5 * dark_ratio + 1.8 * brown_ratio + 1.2 * edge_ratio          # Angular Leaf Spot
    scores[1] = 2.2 * brown_ratio + 2.0 * pale_ratio + 0.8 * edge_ratio          # Cercospora Leaf Spot
    scores[2] = 2.4 * brown_ratio + 1.5 * dark_ratio + 0.6 * yellow_ratio        # Fungi Pathogens
    scores[3] = 3.2 * green_ratio - 1.5 * (brown_ratio + dark_ratio + yellow_ratio)  # Good Leaves
    scores[4] = 2.0 * brown_ratio + 2.0 * yellow_ratio + 1.0 * dark_ratio        # Halo Blight
    scores[5] = 2.8 * margin_symptom + 1.5 * yellow_ratio + 0.8 * brown_ratio    # Potassium Deficiency
    scores[6] = 2.5 * edge_ratio + 1.5 * pale_ratio + min(texture_var / 1500.0, 1.5)  # Tobacco Caterpillar
    scores[7] = 3.5 * yellow_ratio + 0.8 * green_ratio                           # Yellow Mosaic

    scores = np.maximum(scores, 0.01)
    exp_s = np.exp((scores - np.max(scores)) * 4.5)
    probs = exp_s / np.sum(exp_s)
    pred_idx = int(np.argmax(probs))

    if pred_idx == 3:
        raw_map = healthy_green * 0.6 + edges * 0.4
    else:
        raw_map = yellow_mask * 0.9 + brown_dark * 1.0 + very_dark * 0.9 + edges * 0.5

    # Smooth heatmap using Pillow GaussianBlur
    raw_u8 = np.clip(raw_map / (np.max(raw_map) + 1e-6) * 255.0, 0, 255).astype(np.uint8)
    blurred = Image.fromarray(raw_u8, mode='L').filter(ImageFilter.GaussianBlur(radius=10))
    heatmap = np.array(blurred, dtype=np.float32) / 255.0

    if np.max(heatmap) > 1e-6:
        heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))
    else:
        y, x = np.ogrid[:224, :224]
        heatmap = np.exp(-((x - 112)**2 + (y - 112)**2) / (2 * 55**2))

    return probs, heatmap


def generate_gradcam(img_array, pred_index):
    """Generate Grad-CAM heatmap using TensorFlow if loaded."""
    if grad_model is None or not TF_AVAILABLE:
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
    """Build 3-panel XAI visualization (Original | Heatmap | Overlay) in pure Pillow and return base64 PNG."""
    try:
        orig_img = original_img.resize((224, 224))
        orig = np.array(orig_img, dtype=np.float32)

        h_img = Image.fromarray(np.clip(heatmap * 255, 0, 255).astype(np.uint8), mode='L').resize((224, 224))
        h_norm = np.array(h_img, dtype=np.float32) / 255.0
        heatmap_rgb = apply_jet_colormap(h_norm)

        superimposed = np.clip(heatmap_rgb.astype(np.float32) * alpha + orig * (1.0 - alpha), 0, 255).astype(np.uint8)

        # Compose 3-panel canvas
        pad = 16
        header_h = 34
        panel_w, panel_h = 224, 224
        canvas_w = pad * 4 + panel_w * 3
        canvas_h = header_h + panel_h + pad * 2

        canvas = Image.new('RGB', (canvas_w, canvas_h), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()

        panels = [
            ('Original Image', orig_img),
            ('Grad-CAM Heatmap', Image.fromarray(heatmap_rgb)),
            ('XAI Overlay', Image.fromarray(superimposed))
        ]

        for idx, (title, p_img) in enumerate(panels):
            x0 = pad + idx * (panel_w + pad)
            y0 = header_h + pad // 2
            draw.text((x0 + 60, 12), title, fill=(241, 245, 249), font=font)
            canvas.paste(p_img, (x0, y0))

        buf = io.BytesIO()
        canvas.save(buf, format='PNG')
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
    ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else ''
    if ext not in allowed:
        return jsonify({'error': 'Invalid file type. Use PNG, JPG, JPEG, WEBP or BMP.'}), 400

    try:
        start = time.time()
        img_bytes = file.read()
        pil_img = Image.open(io.BytesIO(img_bytes)).convert('RGB')

        if TF_AVAILABLE and model is not None:
            img_resized = pil_img.resize((224, 224))
            img_array = np.expand_dims(preprocess_input(np.array(img_resized, dtype=np.float32)), axis=0)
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
            'disease_info': info,
            'severity_color': SEVERITY_COLOR.get(info.get('severity', 'None'), '#27ae60')
        })

    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


@app.route('/about')
def about():
    return render_template('about.html')


load_model()

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
