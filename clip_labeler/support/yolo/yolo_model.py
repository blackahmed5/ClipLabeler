# Clip Labeler YOLO model support

from ultralytics import YOLO
from ..logging_adapter import get_logger
from pathlib import Path
import cv2
import json
import shutil
from ..model_registry import MODEL_REGISTRY

logger = get_logger("YOLOModel")

YOLO_WEIGHTS_PATH = MODEL_REGISTRY["yolo"].checkpoint

class YOLOModel:
    def __init__(self, model_path):
        """
        Initializes and loads the YOLO model from the given path.
        """
        try:
            model_identifier = Path(model_path).name
            # التحقق من وجود ملف الأوزان قبل التحميل
            if not Path(model_path).is_file():
                logger.warning(f"YOLO weights are unavailable ({model_identifier}); inference is disabled.")
                self.model = None
                self.class_names = []
                return
            self.model = YOLO(model_path)
                
            names = self.model.names
            self.class_names = ([str(names[index]) for index in range(len(names))]
                                if isinstance(names, dict) else [str(name) for name in names])
            logger.info(f"YOLO model loaded ({model_identifier}) with {len(self.class_names)} classes.")
            logger.debug(f"Available YOLO classes: {self.class_names}")
        except Exception as e:
            logger.error(f"Failed to load YOLO model ({Path(model_path).name}): {e}", exception=True)
            self.model = None
            self.class_names = []

    def predict(self, image):
        # ... (باقي كود دالة predict بدون تغيير) ...
        if self.model is None:
            logger.error("YOLO model is not loaded, cannot perform prediction.")
            return None
            
        try:
            # Ultralytics' NumPy interface accepts OpenCV BGR uint8 frames.
            return self.model(image, verbose=False)
        except Exception as e:
            logger.error(f"An error occurred during YOLO prediction: {e}", exception=True)
            return None

    @staticmethod
    def train(data_path: str, model_save_path: str):
        """
        Starts the YOLO model training process.
        
        Args:
            data_path (str): المسار إلى ملف data.yaml الخاص بتدريب YOLO.
            model_save_path (str): Output checkpoint path selected by the caller.
        """
        logger.info(f"Starting YOLO training using configuration from: {data_path}")
        try:
            # Reuse the current project model and never download an implicit model.
            initial_weights = MODEL_REGISTRY["yolo"].resolved_checkpoint()
            if not initial_weights.is_file():
                raise FileNotFoundError(f"Active YOLO weights are missing: {initial_weights}")
            model = YOLO(str(initial_weights))
            
            # [التعديل هنا] نستخدم دالة train الخاصة بمكتبة ultralytics
            # name='temp_yolo_run' لضمان عدم إنشاء مجلدات log غير ضرورية، ونستخدم save=True
            run_dir = Path(model_save_path).parent / 'temp_yolo_run'
            if run_dir.exists():
                shutil.rmtree(run_dir)
            Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
            model.train(
                data=data_path, 
                epochs=50, 
                imgsz=640, 
                save=True, 
                project=Path(model_save_path).parent,
                name='temp_yolo_run',
                exist_ok=True # لتجنب الأخطاء إذا كان المجلد موجوداً
            )
            
            # يتم حفظ أفضل نموذج تلقائياً كـ 'best.pt' في مجلد 'runs/detect/temp_yolo_run'
            # نحتاج إلى نقل أو إعادة تسمية الملف 'best.pt' إلى المسار النهائي المطلوب: model_save_path
            
            final_best_path = Path(model_save_path).parent / 'temp_yolo_run' / 'weights' / 'best.pt'
            
            if not final_best_path.is_file() or final_best_path.stat().st_size == 0:
                logger.error("YOLO best checkpoint was not produced.")
                return False
            shutil.copy2(final_best_path, model_save_path)
            logger.info(f"YOLO candidate saved without replacing active model: {model_save_path}")
            return True

        except Exception as e:
            logger.error(f"YOLO training failed: {e}", exception=True)
            return False
