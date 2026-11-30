import cv2
import torch
from pathlib import Path
from ultralytics import YOLO


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "yolo26n.pt"


# ==========================================
# AI ENGINE
# ==========================================

class IBVAPAIEngine:

    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path

        self.device = "0" if torch.cuda.is_available() else "cpu"
        print(f"Loading IBVAP AI Engine on device: {self.device}...")

        self.model = YOLO(str(self.model_path))
        print(
            "YOLO model parameter device:",
             next(self.model.model.parameters()).device
          )
        print("CUDA available:", torch.cuda.is_available())
        print("PyTorch CUDA build:", torch.version.cuda)
        print("Selected device:", self.device)

        print("YOLO model loaded.")


    # ======================================
    # PROCESS ONE FRAME
    # ======================================

    def process_frame(self, frame):

        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            device=0,
            verbose=False
        )
        print("YOLO device:", self.model.device)
        print("YOLO result tensor device:", results[0].boxes.data.device)
        result = results[0]

        person_count = 0
        vehicle_count = 0

        tracked_objects = []


        # ==================================
        # READ DETECTIONS
        # ==================================

        if result.boxes is not None:

            boxes = result.boxes

            for i, box in enumerate(boxes):

                class_id = int(box.cls[0])

                confidence = float(box.conf[0])

                class_name = result.names[class_id]


                # ------------------------------
                # TRACK ID
                # ------------------------------

                track_id = None

                if boxes.id is not None:

                    track_id = int(
                        boxes.id[i]
                    )


                # ------------------------------
                # BOUNDING BOX
                # ------------------------------

                x1, y1, x2, y2 = box.xyxy[0].tolist()


                # ------------------------------
                # COUNT OBJECTS
                # ------------------------------

                if class_name == "person":

                    person_count += 1


                elif class_name in [
                    "car",
                    "motorcycle",
                    "bus",
                    "truck"
                ]:

                    vehicle_count += 1


                # ------------------------------
                # STORE OBJECT
                # ------------------------------

                tracked_objects.append({

                    "track_id": track_id,

                    "class_id": class_id,

                    "class_name": class_name,

                    "confidence": confidence,

                    "bbox": (
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2)
                    )

                })


        # ==================================
        # DRAW DETECTIONS
        # ==================================

        annotated_frame = result.plot()


        # ==================================
        # RETURN AI OUTPUT
        # ==================================

        return {

            "frame": annotated_frame,

            "person_count": person_count,

            "vehicle_count": vehicle_count,

            "objects": tracked_objects

        }


    # ======================================
    # VIDEO GENERATOR
    # ======================================

    def process_video(self, video_path):

        cap = cv2.VideoCapture(
            str(video_path)
        )

        if not cap.isOpened():

            raise RuntimeError(
                f"Could not open video: {video_path}"
            )


        try:

            while True:

                success, frame = cap.read()

                if not success:

                    break


                output = self.process_frame(
                    frame
                )


                yield output


        finally:

            cap.release()