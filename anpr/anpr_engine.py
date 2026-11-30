from pathlib import Path
from collections import Counter
import re

import cv2
import easyocr
from ultralytics import YOLO


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PLATE_MODEL_PATH = (
    PROJECT_ROOT
    / "anpr_models"
    / "license_plate_detector.pt"
)


# ============================================================
# ANPR ENGINE
# ============================================================

class IBVAPANPREngine:

    def __init__(
        self,
        plate_model_path=PLATE_MODEL_PATH,
        detection_confidence=0.25,
        min_observations=3,
        minimum_ratio=0.60
    ):

        print("Loading IBVAP ANPR Engine...")

        # ----------------------------------------------------
        # Plate detector
        # ----------------------------------------------------

        self.plate_model = YOLO(
            str(plate_model_path)
        )

        print("Plate detector loaded.")

        # ----------------------------------------------------
        # OCR
        # ----------------------------------------------------

        self.ocr_reader = easyocr.Reader(
            ["en"],
            gpu=True
        )

        print("EasyOCR loaded.")

        # ----------------------------------------------------
        # Settings
        # ----------------------------------------------------

        self.detection_confidence = (
            detection_confidence
        )

        self.min_observations = (
            min_observations
        )

        self.minimum_ratio = (
            minimum_ratio
        )

        # ----------------------------------------------------
        # Temporal observations
        #
        # {
        #     track_id: [
        #         "MH12DE1433",
        #         "MH12DE1433",
        #         ...
        #     ]
        # }
        # ----------------------------------------------------

        self.observations = {}

        print("IBVAP ANPR Engine ready.")


    # ========================================================
    # TEXT CLEANING
    # ========================================================

    def clean_text(self, text):

        text = text.upper()

        text = re.sub(
            r"[^A-Z0-9]",
            "",
            text
        )

        return text


    # ========================================================
    # PLATE FORMAT VALIDATION
    # ========================================================

    def validate_plate(self, text):

        cleaned = self.clean_text(text)

        # Broad prototype format:
        #
        # AA 0-99 A-AAA 0-9999

        pattern = re.compile(
            r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}$"
        )

        # Already valid
        if pattern.fullmatch(cleaned):

            return cleaned


        # OCR confusion correction
        #
        # Only applied to the expected
        # district-number section.

        confusion_map = {
            "O": "0",
            "I": "1",
            "L": "1",
            "Z": "2",
            "S": "5",
            "B": "8",
            "G": "6"
        }


        for district_length in [1, 2]:

            district_start = 2
            district_end = (
                2 + district_length
            )

            if district_end > len(cleaned):
                continue

            candidate = list(cleaned)

            changed = False

            for i in range(
                district_start,
                district_end
            ):

                character = candidate[i]

                if character in confusion_map:

                    candidate[i] = (
                        confusion_map[character]
                    )

                    changed = True


            candidate = "".join(candidate)

            if (
                changed
                and pattern.fullmatch(candidate)
            ):

                return candidate


        return None


    # ========================================================
    # PLATE DETECTION
    # ========================================================

    def detect_plates(self, frame):

        results = self.plate_model.predict(
            source=frame,
            conf=self.detection_confidence,
            device=0,
            verbose=False
        )

        result = results[0]

        plates = []

        if (
            result.boxes is None
            or len(result.boxes) == 0
        ):

            return plates


        for box in result.boxes:

            confidence = float(
                box.conf[0]
            )

            x1, y1, x2, y2 = (
                box.xyxy[0].tolist()
            )

            plates.append({
                "bbox": (
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2)
                ),
                "confidence": confidence
            })


        return plates


    # ========================================================
    # FIND VEHICLE FOR PLATE
    # ========================================================

    def find_vehicle_for_plate(
        self,
        plate_bbox,
        vehicles
    ):

        px1, py1, px2, py2 = plate_bbox

        # Center of the detected plate

        plate_center_x = (
            px1 + px2
        ) / 2

        plate_center_y = (
            py1 + py2
        ) / 2


        best_vehicle = None

        for vehicle in vehicles:

            if vehicle["class_name"] not in [
                "car",
                "motorcycle",
                "bus",
                "truck"
            ]:
                continue


            vx1, vy1, vx2, vy2 = (
                vehicle["bbox"]
            )


            # Check whether the plate center
            # lies inside the vehicle bbox.

            if (
                vx1 <= plate_center_x <= vx2
                and
                vy1 <= plate_center_y <= vy2
            ):

                best_vehicle = vehicle

                break


        return best_vehicle


    # ========================================================
    # OCR
    # ========================================================

    def read_plate(self, plate_crop):

        if plate_crop is None:
            return None


        if plate_crop.size == 0:
            return None


        results = self.ocr_reader.readtext(
            plate_crop,
            allowlist=(
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "0123456789"
            )
        )


        if not results:
            return None


        best = max(
            results,
            key=lambda result: result[2]
        )


        raw_text = best[1]

        ocr_confidence = float(
            best[2]
        )


        validated_text = (
            self.validate_plate(raw_text)
        )


        return {
            "raw_text": raw_text,
            "validated_text": validated_text,
            "ocr_confidence": ocr_confidence
        }


    # ========================================================
    # TEMPORAL AGGREGATION
    # ========================================================

    def add_observation(
        self,
        track_id,
        plate_text
    ):

        if plate_text is None:
            return None


        if track_id not in self.observations:

            self.observations[
                track_id
            ] = []


        self.observations[
            track_id
        ].append(plate_text)


        observations = self.observations[
            track_id
        ]


        if len(observations) < (
            self.min_observations
        ):

            return None


        counts = Counter(
            observations
        )


        stable_plate, count = (
            counts.most_common(1)[0]
        )


        total = len(observations)

        ratio = count / total


        if ratio >= self.minimum_ratio:

            return {
                "plate": stable_plate,
                "count": count,
                "total": total,
                "ratio": ratio
            }


        return None


    # ========================================================
    # PROCESS ONE FRAME
    # ========================================================

    def process_frame(
        self,
        frame,
        vehicles
    ):

        plates = self.detect_plates(
            frame
        )

        anpr_results = []


        for plate in plates:

            plate_bbox = plate["bbox"]

            vehicle = (
                self.find_vehicle_for_plate(
                    plate_bbox,
                    vehicles
                )
            )


            # We only want plates associated
            # with a tracked vehicle.

            if vehicle is None:
                continue


            x1, y1, x2, y2 = plate_bbox

            height, width = frame.shape[:2]


            # Keep bbox inside image.

            x1 = max(0, x1)
            y1 = max(0, y1)

            x2 = min(width, x2)
            y2 = min(height, y2)


            plate_crop = frame[
                y1:y2,
                x1:x2
            ]


            ocr_result = self.read_plate(
                plate_crop
            )


            if ocr_result is None:
                continue


            track_id = vehicle[
                "track_id"
            ]


            stable_result = (
                self.add_observation(
                    track_id,
                    ocr_result[
                        "validated_text"
                    ]
                )
            )


            anpr_result = {

                "track_id": track_id,

                "vehicle_type":
                    vehicle["class_name"],

                "plate_bbox":
                    plate_bbox,

                "plate_confidence":
                    plate["confidence"],

                "raw_ocr":
                    ocr_result["raw_text"],

                "validated_plate":
                    ocr_result[
                        "validated_text"
                    ],

                "ocr_confidence":
                    ocr_result[
                        "ocr_confidence"
                    ],

                "stable_plate":
                    (
                        stable_result["plate"]
                        if stable_result
                        else None
                    )
            }


            anpr_results.append(
                anpr_result
            )


        return anpr_results