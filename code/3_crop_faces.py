import os
import cv2
import numpy as np
import random
import torch
from ultralytics import YOLO
from torchvision import transforms
from PIL import Image
import config

INPUT_DIR = config.AUGMENTED_IMAGES_DIR
OUTPUT_DIR = config.CROPPED_IMAGES_DIR

# Tạo thư mục nếu chưa tồn tại
def create_folder(folder_name):
    try:
        if not os.path.exists(folder_name):
            os.makedirs(folder_name)
    except Exception as e:
        print(f"Lỗi khi tạo thư mục {folder_name}: {e}")
        raise

# Tải mô hình YOLO
try:
    yolo = YOLO(config.YOLO_MODEL_PATH)
    yolo.conf = config.YOLO_CONF_THRESHOLD
except Exception as e:
    print(f"Lỗi khi tải mô hình YOLO tại {config.YOLO_MODEL_PATH}: {e}")
    exit(1)

# Kiểm tra chất lượng ảnh
def is_good_quality(frame, img_path):
    if frame is None or frame.size == 0:
        print(f"Ảnh {img_path}: Ảnh đầu vào rỗng hoặc không hợp lệ")
        return False
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        is_good = (config.QUALITY_BRIGHTNESS_RANGE[0] < brightness < config.QUALITY_BRIGHTNESS_RANGE[1] and
                   sharpness > config.QUALITY_SHARPNESS_THRESHOLD)
        if not is_good:
            print(f"Ảnh {img_path}: Khuôn mặt bị loại - Brightness: {brightness:.2f}, Sharpness: {sharpness:.2f}")
        return is_good
    except Exception as e:
        print(f"Ảnh {img_path}: Lỗi kiểm tra chất lượng - {e}")
        return False

# Chuyển ảnh từ OpenCV sang PIL
def cv2_to_pil(img):
    try:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img_rgb)
    except Exception as e:
        print(f"Lỗi chuyển ảnh sang PIL: {e}")
        return None

# Chuyển ảnh từ PIL hoặc tensor sang OpenCV
def pil_to_cv2(img):
    try:
        if isinstance(img, Image.Image):
            img = np.array(img)
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif isinstance(img, np.ndarray):
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        raise ValueError("Đầu vào phải là ảnh PIL hoặc numpy array")
    except Exception as e:
        print(f"Lỗi chuyển ảnh sang OpenCV: {e}")
        return None

# Biến đổi che ngẫu nhiên và thêm nhiễu Gaussian
occlusion_transform = transforms.Compose([
    transforms.RandomErasing(p=0.3, scale=(0.05, 0.15), ratio=(0.3, 3.3), value='random'),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x + torch.randn_like(x) * 0.02),  # Thêm nhiễu Gaussian
])

# Tạo thư mục đầu ra
create_folder(OUTPUT_DIR)

# Kiểm tra thư mục đầu vào
if not os.path.exists(INPUT_DIR):
    print(f"Lỗi: Thư mục {INPUT_DIR} không tồn tại!")
    exit(1)

persons = [p for p in os.listdir(INPUT_DIR) if os.path.isdir(os.path.join(INPUT_DIR, p))]
if not persons:
    print(f"Lỗi: Không tìm thấy thư mục người nào trong {INPUT_DIR}")
    exit(1)

for person in persons:
    person_folder = os.path.join(INPUT_DIR, person)
    out_person_dir = os.path.join(OUTPUT_DIR, person)
    create_folder(out_person_dir)

    face_candidates = []
    for fname in os.listdir(person_folder):
        if not fname.lower().endswith(('.jpg', '.png')):
            continue
        img_path = os.path.join(person_folder, fname)
        try:
            img = cv2.imread(img_path)
            if img is None:
                raise ValueError("Không đọc được ảnh")
        except Exception as e:
            print(f"Lỗi đọc ảnh {img_path}: {e}")
            continue

        # Kiểm tra kích thước ảnh
        if img.shape[0] < config.MIN_IMAGE_SIZE[0] or img.shape[1] < config.MIN_IMAGE_SIZE[1]:
            print(f"Ảnh {img_path}: Kích thước quá nhỏ ({img.shape[0]}x{img.shape[1]})")
            continue

        # Phát hiện khuôn mặt bằng YOLO
        try:
            results = yolo(img)
            detections = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()
        except Exception as e:
            print(f"Lỗi khi chạy YOLO trên {img_path}: {e}")
            continue

        if len(detections) == 0:
            print(f"Ảnh {img_path}: Không tìm thấy khuôn mặt")
            continue

        # Chọn khuôn mặt có độ tin cậy cao nhất
        max_conf_idx = np.argmax(confidences)
        x1, y1, x2, y2 = detections[max_conf_idx]
        conf = confidences[max_conf_idx]
        cls = classes[max_conf_idx]

        if int(cls) != 0 or conf < config.YOLO_CONF_THRESHOLD:
            print(f"Ảnh {img_path}: Đối tượng không phải khuôn mặt hoặc độ tin cậy thấp ({conf:.2f})")
            continue

        face_width, face_height = x2 - x1, y2 - y1
        if face_width < config.MIN_FACE_SIZE or face_height < config.MIN_FACE_SIZE:
            print(f"Ảnh {img_path}: Khuôn mặt quá nhỏ ({face_width}x{face_height})")
            continue

        # Đảm bảo tọa độ hợp lệ
        h, w = img.shape[:2]
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w-1, int(x2)), min(h-1, int(y2))
        if x2 <= x1 or y2 <= y1:
            print(f"Ảnh {img_path}: Tọa độ khuôn mặt không hợp lệ")
            continue

        # Cắt khuôn mặt
        try:
            face = img[y1:y2, x1:x2]
            if face.size == 0 or face.shape[0] < config.MIN_FACE_SIZE or face.shape[1] < config.MIN_FACE_SIZE:
                print(f"Ảnh {img_path}: Khuôn mặt sau khi cắt quá nhỏ")
                continue
            if not is_good_quality(face, img_path):
                continue

            # Áp dụng random occlusion và nhiễu Gaussian
            face_pil = cv2_to_pil(face)
            if face_pil is None:
                print(f"Ảnh {img_path}: Lỗi chuyển sang PIL")
                continue
            face_tensor = occlusion_transform(face_pil)
            if not torch.isfinite(face_tensor).all():
                print(f"Ảnh {img_path}: Tensor sau biến đổi chứa NaN/Inf")
                continue
            face = pil_to_cv2(face_tensor.permute(1, 2, 0).numpy() * 255.0)
            if face is None:
                print(f"Ảnh {img_path}: Lỗi chuyển tensor về OpenCV")
                continue
            face = face.astype(np.uint8)

            face_candidates.append((face, fname))
        except Exception as e:
            print(f"Lỗi xử lý {img_path}: {e}")
            continue

    # Lưu các khuôn mặt được chọn
    img_count = 0
    if len(face_candidates) < config.TARGET_CROPPED_IMAGES:
        print(f"Cảnh báo: Chỉ có {len(face_candidates)} ảnh hợp lệ cho {person}, không đủ {config.TARGET_CROPPED_IMAGES} ảnh.")
    else:
        face_candidates = random.sample(face_candidates, config.TARGET_CROPPED_IMAGES)

    for face, fname in face_candidates:
        img_count += 1
        save_path = os.path.join(out_person_dir, f"{person}_{img_count}.jpg")
        try:
            cv2.imwrite(save_path, face)
            print(f"Đã lưu khuôn mặt: {save_path}")
        except Exception as e:
            print(f"Lỗi lưu khuôn mặt {save_path}: {e}")

    print(f"Đã cắt {img_count} khuôn mặt cho {person}")
    if img_count < config.TARGET_CROPPED_IMAGES:
        print(f"Cảnh báo: Chỉ cắt được {img_count} ảnh cho {person}. Nên kiểm tra ảnh trong '{INPUT_DIR}' hoặc thu thập thêm ảnh gốc.")

print(f"Hoàn tất cắt khuôn mặt vào '{OUTPUT_DIR}/'!")