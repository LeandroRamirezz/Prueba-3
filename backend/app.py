"""
Backend Flask OPTIMIZADO para velocidad
- Mejoras de imagen OPCIONALES
- Preprocesamiento rápido
- Caché de imágenes
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from pymongo import MongoClient
from bson import ObjectId
from datetime import datetime
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import io
import base64
import json
import cv2
import tensorflow as tf
from tensorflow import keras

# Importar funciones de preprocesamiento específicas
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

# Importar YOLO
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠️  Ultralytics no instalado. Segmentación no disponible.")

# ============================================
# CONFIGURACIÓN
# ============================================

app = Flask(__name__)
CORS(app)

# Configuración MongoDB
MONGO_URI = os.getenv('MONGO_URI', 'mongodb://localhost:27017/')
MONGO_DB = os.getenv('MONGO_DB', 'tomato_classifier')

try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    client.server_info()
    db = client[MONGO_DB]
    predictions_collection = db['predictions']
    print("✅ MongoDB conectado")
except Exception as e:
    print(f"⚠️  MongoDB no disponible: {e}")
    db = None
    predictions_collection = None

# Directorios
MODELS_DIR = Path('../models')
UPLOAD_FOLDER = Path('uploads')
RESULTS_FOLDER = Path('results')
UPLOAD_FOLDER.mkdir(exist_ok=True)
RESULTS_FOLDER.mkdir(exist_ok=True)

app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['RESULTS_FOLDER'] = str(RESULTS_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

# ============================================
# CLASE OPTIMIZADA
# ============================================

class ClassificationModel:
    """Modelo optimizado para velocidad"""
    
    PREPROCESS_MAP = {
        'resnet50': resnet_preprocess,
        'mobilenetv2': mobilenet_preprocess,
        'efficientnetb2': efficientnet_preprocess,
    }
    
    def __init__(self, model_path, config_path):
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        
        with open(self.config_path, 'r') as f:
            self.config = json.load(f)
        
        self.model_name = self.config['model_name']
        self.img_size = tuple(self.config['img_size'])
        self.classes = self.config['classes']
        self.class_indices = self.config['class_indices']
        self.idx_to_class = {v: k for k, v in self.class_indices.items()}
        
        self.preprocess_fn = self.PREPROCESS_MAP.get(
            self.model_name, 
            lambda x: x / 255.0
        )
        
        print(f"⏳ Cargando {self.model_name}...")
        self.model = keras.models.load_model(str(self.model_path))
        
        # ⚡ OPTIMIZACIÓN: Compilar modelo para inferencia
        self.model.compile()
        
        print(f"✅ {self.model_name} listo")
    
    def enhance_image_fast(self, img_array):
        """
        Mejoras LIGERAS y RÁPIDAS (opcional)
        Solo corrección de iluminación básica
        """
        # Corrección rápida de contraste
        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # CLAHE más rápido (menor tile size)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        l = clahe.apply(l)
        
        lab = cv2.merge((l, a, b))
        img_enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        return img_enhanced
    
    def preprocess_image(self, image_input, enhance=False):
        """
        Preprocesamiento RÁPIDO
        enhance=False por defecto para velocidad
        """
        # Cargar imagen
        if isinstance(image_input, (str, Path)):
            # Usar PIL (más rápido que OpenCV para cargar)
            img = Image.open(str(image_input))
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img = np.array(img)
        elif isinstance(image_input, np.ndarray):
            img = image_input
        else:
            img = np.array(image_input.convert('RGB'))
        
        # Mejoras OPCIONALES (solo si se pide)
        if enhance:
            img = self.enhance_image_fast(img)
        
        # Redimensionar (usar PIL es más rápido)
        img_pil = Image.fromarray(img)
        img_pil = img_pil.resize(self.img_size, Image.BILINEAR)  # BILINEAR es más rápido
        img_resized = np.array(img_pil, dtype=np.float32)
        
        # Expandir dimensiones
        img_array = np.expand_dims(img_resized, axis=0)
        
        # Preprocesamiento del modelo
        img_preprocessed = self.preprocess_fn(img_array)
        
        return img_preprocessed
    
    def predict(self, image_input, top_k=3, enhance=False):
        """
        Predicción RÁPIDA
        enhance=False por defecto
        """
        # Preprocesar
        img_array = self.preprocess_image(image_input, enhance=enhance)
        
        # Predecir (sin verbose para más velocidad)
        predictions = self.model.predict(img_array, verbose=0)[0]
        
        # Top K
        top_indices = np.argsort(predictions)[::-1][:top_k]
        
        results = {
            'predictions': [],
            'top_class': None,
            'top_confidence': None
        }
        
        for idx in top_indices:
            class_name = self.idx_to_class[idx]
            confidence = float(predictions[idx])
            
            results['predictions'].append({
                'class': class_name,
                'confidence': confidence,
                'confidence_percent': f"{confidence * 100:.2f}%"
            })
        
        results['top_class'] = results['predictions'][0]['class']
        results['top_confidence'] = results['predictions'][0]['confidence']
        
        return results


class YOLOSegmentationModel:
    """Modelo YOLO optimizado"""
    
    def __init__(self, model_path):
        if not YOLO_AVAILABLE:
            raise ImportError("Ultralytics no está instalado")
        
        self.model_path = Path(model_path)
        print(f"⏳ Cargando YOLO...")
        self.model = YOLO(str(self.model_path))
        
        # ⚡ OPTIMIZACIÓN: Warmup
        # Hacer una predicción dummy para cargar todo en memoria
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.model.predict(dummy, verbose=False)
        
        print(f"✅ YOLO listo")
    
    def predict(self, image_path, conf=0.25):
        """Predicción rápida"""
        
        results = self.model.predict(
            source=str(image_path),
            conf=conf,
            verbose=False
        )
        
        result = results[0]
        
        pred_info = {
            'num_detections': len(result.boxes) if result.boxes else 0,
            'detections': [],
            'image_shape': result.orig_shape
        }
        
        if result.boxes:
            for i in range(len(result.boxes)):
                box = result.boxes[i]
                
                detection = {
                    'class_id': int(box.cls),
                    'class_name': result.names[int(box.cls)],
                    'confidence': float(box.conf),
                    'bbox': box.xyxy.tolist()[0],
                }
                
                pred_info['detections'].append(detection)
        
        return pred_info, result
    
    def predict_and_save(self, image_path, save_path, conf=0.25):
        """Predice y guarda"""
        
        pred_info, result = self.predict(image_path, conf=conf)
        
        img_with_masks = result.plot()
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), img_with_masks)
        
        pred_info['visualization_path'] = str(save_path)
        
        return pred_info


# ============================================
# CARGAR MODELOS
# ============================================

classification_models = {}
segmentation_model = None

def load_models():
    """Carga modelos con optimizaciones"""
    
    global classification_models, segmentation_model
    
    print("\n" + "="*60)
    print("⚡ CARGANDO MODELOS (MODO RÁPIDO)")
    print("="*60)
    
    model_names = ['resnet50', 'mobilenetv2','efficientnetb2']
    
    for model_name in model_names:
        model_dir = MODELS_DIR / model_name
        
        model_file = None
        
        if (model_dir / f"{model_name}_model.keras").exists():
            model_file = model_dir / f"{model_name}_model.keras"
        elif (model_dir / f"{model_name}_model.h5").exists():
            model_file = model_dir / f"{model_name}_model.h5"
        elif (model_dir / f"{model_name}_model").exists():
            model_file = model_dir / f"{model_name}_model"
        else:
            keras_files = list(model_dir.glob("*.keras"))
            h5_files = list(model_dir.glob("*.h5"))
            if keras_files:
                model_file = keras_files[0]
            elif h5_files:
                model_file = h5_files[0]
        
        config_path = model_dir / 'config.json'
        
        if model_file and config_path.exists():
            try:
                classification_models[model_name] = ClassificationModel(
                    model_file, config_path
                )
            except Exception as e:
                print(f"❌ Error: {model_name}: {e}")
        else:
            print(f"⚠️  {model_name} no encontrado")
    
    yolo_path = MODELS_DIR / 'yolo' / 'tomato_segmentation' / 'weights' / 'best.pt'
    
    if yolo_path.exists() and YOLO_AVAILABLE:
        try:
            segmentation_model = YOLOSegmentationModel(yolo_path)
        except Exception as e:
            print(f"❌ YOLO: {e}")
    else:
        print(f"⚠️  YOLO no encontrado")
    
    print("="*60)
    print(f"✅ Modelos: {list(classification_models.keys())}")
    print(f"⚡ Modo: RÁPIDO (enhance=false por defecto)")
    print("="*60 + "\n")

load_models()

# ============================================
# UTILIDADES
# ============================================

def allowed_file(filename):
    ALLOWED = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED

def save_uploaded_file(file):
    if file and allowed_file(file.filename):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{file.filename}"
        filepath = UPLOAD_FOLDER / filename
        file.save(str(filepath))
        return filepath
    return None

def save_to_db(data):
    if predictions_collection is not None:
        try:
            data['timestamp'] = datetime.utcnow()
            result = predictions_collection.insert_one(data)
            return str(result.inserted_id)
        except:
            return None
    return None

# ============================================
# RUTAS API
# ============================================

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'models': {
            'classification': list(classification_models.keys()),
            'segmentation': segmentation_model is not None
        },
        'mode': 'fast',
        'database': predictions_collection is not None
    })

@app.route('/api/models', methods=['GET'])
def get_models():
    classification = []
    for name, model in classification_models.items():
        classification.append({
            'name': name,
            'type': 'classification',
            'classes': model.classes,
            'num_classes': len(model.classes)
        })
    
    segmentation = []
    if segmentation_model:
        segmentation.append({
            'name': 'yolov11_segmentation',
            'type': 'segmentation'
        })
    
    return jsonify({
        'classification_models': classification,
        'segmentation_models': segmentation,
        'total_models': len(classification) + len(segmentation)
    })

@app.route('/api/classify', methods=['POST'])
def classify_image():
    """Clasificación RÁPIDA"""
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400
    
    model_name = request.form.get('model', 'resnet50')
    top_k = int(request.form.get('top_k', 3))
    
    # ⚡ enhance=false por defecto para velocidad
    enhance = request.form.get('enhance', 'false').lower() == 'true'
    
    if model_name not in classification_models:
        return jsonify({
            'error': f'Model {model_name} not available',
            'available_models': list(classification_models.keys())
        }), 400
    
    try:
        import time
        start = time.time()
        
        filepath = save_uploaded_file(file)
        if not filepath:
            return jsonify({'error': 'Invalid file type'}), 400
        
        model = classification_models[model_name]
        result = model.predict(str(filepath), top_k=top_k, enhance=enhance)
        
        elapsed = time.time() - start
        
        response = {
            'model': model_name,
            'predictions': result['predictions'],
            'top_class': result['top_class'],
            'top_confidence': float(result['top_confidence']),
            'image_name': file.filename,
            'timestamp': datetime.utcnow().isoformat(),
            'processing_time': f"{elapsed:.2f}s",
            'enhanced': enhance
        }
        
        pred_id = save_to_db({
            'type': 'classification',
            'model': model_name,
            'result': response,
            'image_path': str(filepath)
        })
        
        if pred_id:
            response['prediction_id'] = pred_id
        
        return jsonify(response)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/segment', methods=['POST'])
def segment_image():
    """Segmentación RÁPIDA"""
    
    if not segmentation_model:
        return jsonify({'error': 'Segmentation model not available'}), 503
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400
    
    conf = float(request.form.get('conf', 0.25))
    
    try:
        import time
        start = time.time()
        
        filepath = save_uploaded_file(file)
        if not filepath:
            return jsonify({'error': 'Invalid file type'}), 400
        
        result_path = RESULTS_FOLDER / f"seg_{filepath.name}"
        pred_info = segmentation_model.predict_and_save(
            str(filepath),
            str(result_path),
            conf=conf
        )
        
        elapsed = time.time() - start
        
        response = {
            'num_detections': pred_info['num_detections'],
            'detections': pred_info['detections'],
            'original_image': filepath.name,
            'result_image': result_path.name,
            'confidence_threshold': conf,
            'timestamp': datetime.utcnow().isoformat(),
            'processing_time': f"{elapsed:.2f}s"
        }
        
        pred_id = save_to_db({
            'type': 'segmentation',
            'model': 'yolov11',
            'result': response,
            'image_path': str(filepath)
        })
        
        if pred_id:
            response['prediction_id'] = pred_id
        
        return jsonify(response)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/compare', methods=['POST'])
def compare_models():
    """Comparación RÁPIDA"""
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    top_k = int(request.form.get('top_k', 3))
    enhance = request.form.get('enhance', 'false').lower() == 'true'
    
    try:
        import time
        start = time.time()
        
        filepath = save_uploaded_file(file)
        if not filepath:
            return jsonify({'error': 'Invalid file type'}), 400
        
        comparisons = {}
        for model_name, model in classification_models.items():
            result = model.predict(str(filepath), top_k=top_k, enhance=enhance)
            comparisons[model_name] = result
        
        elapsed = time.time() - start
        
        response = {
            'comparisons': comparisons,
            'image_name': file.filename,
            'timestamp': datetime.utcnow().isoformat(),
            'processing_time': f"{elapsed:.2f}s",
            'models_compared': len(comparisons)
        }
        
        pred_id = save_to_db({
            'type': 'comparison',
            'models': list(comparisons.keys()),
            'result': response,
            'image_path': str(filepath)
        })
        
        if pred_id:
            response['prediction_id'] = pred_id
        
        return jsonify(response)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/image/<filename>', methods=['GET'])
def get_image(filename):
    filepath = UPLOAD_FOLDER / filename
    if filepath.exists():
        return send_file(str(filepath), mimetype='image/jpeg')
    
    filepath = RESULTS_FOLDER / filename
    if filepath.exists():
        return send_file(str(filepath), mimetype='image/jpeg')
    
    return jsonify({'error': 'Image not found'}), 404

@app.route('/api/predictions', methods=['GET'])
def get_predictions():
    if predictions_collection is None:
        return jsonify({'error': 'Database not available'}), 503
    
    try:
        limit = int(request.args.get('limit', 50))
        pred_type = request.args.get('type')
        model = request.args.get('model')
        
        query = {}
        if pred_type:
            query['type'] = pred_type
        if model:
            query['model'] = model
        
        predictions = list(
            predictions_collection.find(query)
            .sort('timestamp', -1)
            .limit(limit)
        )
        
        for pred in predictions:
            pred['_id'] = str(pred['_id'])
        
        return jsonify({
            'predictions': predictions,
            'count': len(predictions)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predictions/<prediction_id>', methods=['GET'])
def get_prediction(prediction_id):
    if predictions_collection is None:
        return jsonify({'error': 'Database not available'}), 503
    
    try:
        prediction = predictions_collection.find_one({'_id': ObjectId(prediction_id)})
        
        if not prediction:
            return jsonify({'error': 'Prediction not found'}), 404
        
        prediction['_id'] = str(prediction['_id'])
        return jsonify(prediction)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/stats', methods=['GET'])
def get_stats():
    if predictions_collection is None:
        return jsonify({'error': 'Database not available'}), 503
    
    try:
        total = predictions_collection.count_documents({})
        
        stats = {
            'total_predictions': total,
            'by_type': {
                'classification': predictions_collection.count_documents({'type': 'classification'}),
                'segmentation': predictions_collection.count_documents({'type': 'segmentation'}),
                'comparison': predictions_collection.count_documents({'type': 'comparison'})
            },
            'by_model': {},
            'available_models': {
                'classification': list(classification_models.keys()),
                'segmentation': ['yolov11'] if segmentation_model else []
            }
        }
        
        for model_name in classification_models.keys():
            count = predictions_collection.count_documents({'model': model_name})
            stats['by_model'][model_name] = count
        
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("\n" + "="*60)
    print("⚡ TOMATO CLASSIFIER - MODO RÁPIDO")
    print("="*60)
    print(f"MongoDB: {MONGO_URI}")
    print(f"Modelos: {list(classification_models.keys())}")
    print(f"Segmentación: {'✅' if segmentation_model else '❌'}")
    print(f"Optimización: enhance=false (cambiar a true para calidad)")
    print("="*60 + "\n")
    
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False,  # ⚡ False para producción
        threaded=True  # ⚡ Activar multi-threading
    )