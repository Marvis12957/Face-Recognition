import os

# Đường dẫn thư mục
BASE_DIR = 'datasets'
RAW_IMAGES_DIR = os.path.join(BASE_DIR, 'raw_images')
COLLECTED_IMAGES_DIR = os.path.join(BASE_DIR, 'test')
AUGMENTED_IMAGES_DIR = os.path.join(BASE_DIR, 'augmented_images')
CROPPED_IMAGES_DIR = os.path.join(BASE_DIR, 'cropped_images')
TEST_IMAGES_DIR = os.path.join(BASE_DIR, 'test_images')
EMBEDDINGS_DIR = 'embeddings'
MODELS_DIR = 'models'
CHART_DIR = 'charts'

# Tham số cho chụp ảnh
MAX_IMAGES_PER_PERSON = 50
MIN_IMAGES_PER_PERSON = 50
DELAY_AUTO_CAPTURE = 2.0  # giây
FRAME_SIZE = (640, 480)

# Tham số cho augmentation
TARGET_IMAGES_PER_PERSON = 300
TARGET_TEST_IMAGES_PER_PERSON = 200
MIN_FACE_SIZE = 60
MIN_IMAGE_SIZE = (60, 60)

# Tham số cho cắt khuôn mặt
TARGET_CROPPED_IMAGES = 200
QUALITY_BRIGHTNESS_RANGE = (30, 220)
QUALITY_SHARPNESS_THRESHOLD = 30

# Tham số cho FaceNet
FACENET_IMAGE_SIZE = (160, 160)
FACENET_MEAN = [0.5, 0.5, 0.5]
FACENET_STD = [0.5, 0.5, 0.5]

# Tham số cho SVM
SVM_PROB_THRESHOLD = 0.7
SVM_COSINE_THRESHOLD = 0.75
SVM_COSINE_THRESHOLD_UNKNOWN = 0.65  # Ngưỡng để xác định Unknown

# Tham số cho YOLO
YOLO_CONF_THRESHOLD = 0.6

# Đường dẫn file mô hình và embedding
YOLO_MODEL_PATH = os.path.join(MODELS_DIR, 'yolov11s-face.pt')
FACENET_FINETUNED_PATH = os.path.join(MODELS_DIR, 'facenet_classifier.pth')#  facenet_finetuned.pth
SVM_MODEL_PATH = os.path.join(MODELS_DIR, 'svm_model.pkl')
EMBEDDINGS_PATH = os.path.join(EMBEDDINGS_DIR, 'embeddings.npy')
LABELS_PATH = os.path.join(EMBEDDINGS_DIR, 'labels.npy')
