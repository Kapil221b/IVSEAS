from collections import Counter
from datetime import datetime
import json
import os
import re
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np


def normalize_plate_number(text: Optional[str]) -> str:
    """Normalize a plate number: uppercase, remove non-alphanumeric characters."""
    if not text:
        return ""
    cleaned = re.sub(r"[^A-Z0-9]", "", text.strip().upper())
    return cleaned


def is_valid_plate_syntax(text: str) -> bool:
    """Check whether a cleaned plate string matches valid registration plate syntax."""
    cleaned = normalize_plate_number(text)
    if not cleaned or len(cleaned) < 5 or len(cleaned) > 12:
        return False
    # Standard format: 2 letters, 1-2 digits, 1-3 letters, 1-4 digits
    pattern = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}$")
    if pattern.fullmatch(cleaned):
        return True
    # General alphanumeric fallback for other state or military vehicles: 5-11 chars starting with letter
    general_pattern = re.compile(r"^[A-Z0-9]{5,11}$")
    return bool(general_pattern.fullmatch(cleaned))


class VehicleOwnerRegistry:
    """In-memory and database-backed registry mapping plates to registered owners."""

    def __init__(self, db_fallback: bool = True):
        self.db_fallback = db_fallback
        # In-memory store: normalized_plate -> {"owner_name": str, "owner_id": str, "vehicle_model": str, "notes": str}
        self._registry: Dict[str, Dict[str, Any]] = {}

    def register(
        self,
        plate_number: str,
        owner_name: str,
        owner_id: Optional[str] = None,
        vehicle_model: Optional[str] = None,
        notes: Optional[str] = None,
        persist_to_db: bool = False,
    ) -> bool:
        """Register or update a vehicle plate with its registered owner."""
        norm_plate = normalize_plate_number(plate_number)
        if not norm_plate:
            raise ValueError("Registration plate number cannot be empty.")
        if not owner_name or not owner_name.strip():
            raise ValueError("Registered owner name cannot be empty.")

        entry = {
            "plate_number": norm_plate,
            "owner_name": owner_name.strip(),
            "owner_id": (owner_id or "").strip(),
            "vehicle_model": (vehicle_model or "").strip(),
            "notes": (notes or "").strip(),
        }
        self._registry[norm_plate] = entry

        if persist_to_db:
            try:
                from scripts.database import add_vehicle_registration, update_vehicle_registration, get_vehicle_by_plate
                existing = get_vehicle_by_plate(norm_plate)
                if existing:
                    update_vehicle_registration(
                        existing["id"],
                        plate_number=norm_plate,
                        owner_name=owner_name.strip(),
                        owner_id=owner_id,
                        vehicle_model=vehicle_model,
                        notes=notes,
                    )
                else:
                    add_vehicle_registration(
                        plate_number=norm_plate,
                        owner_name=owner_name.strip(),
                        owner_id=owner_id,
                        vehicle_model=vehicle_model,
                        notes=notes,
                    )
            except Exception as e:
                print(f"Warning: Failed to persist vehicle registration to DB: {e}")

        return True

    def get_owner(self, plate_number: Optional[str]) -> Optional[Dict[str, Any]]:
        """Lookup registered owner by plate number."""
        norm_plate = normalize_plate_number(plate_number)
        if not norm_plate:
            return None

        # Check in-memory first
        if norm_plate in self._registry:
            return self._registry[norm_plate]

        # Check database fallback
        if self.db_fallback:
            try:
                from scripts.database import get_vehicle_by_plate
                record = get_vehicle_by_plate(norm_plate)
                if record:
                    self._registry[norm_plate] = record
                    return record
            except Exception:
                pass

        return None

    def load_from_db(self):
        """Load all vehicle registrations from the database into memory."""
        try:
            from scripts.database import get_vehicle_registrations
            records = get_vehicle_registrations()
            for rec in records:
                norm_plate = normalize_plate_number(rec["plate_number"])
                if norm_plate:
                    self._registry[norm_plate] = rec
        except Exception as e:
            print(f"Warning: Failed to load vehicle registry from DB: {e}")


class VehicleMismatchDetector:
    """
    Modular detector for vehicle-owner mismatch.
    Associates vehicles with recognized number plates and driver candidates,
    evaluating driver identity against the vehicle registry with temporal confirmation.
    """

    def __init__(
        self,
        registry: Optional[VehicleOwnerRegistry] = None,
        driver_overlap_threshold: float = 0.40,
        min_driver_observations: int = 3,
        min_consistency_ratio: float = 0.60,
        similarity_threshold: float = 0.45,
        max_missing_frames: int = 45,
        event_folder: Optional[str] = None,
        camera_id: str = "CAM_01",
    ):
        self.camera_id = camera_id
        self.registry = registry or VehicleOwnerRegistry()
        self.driver_overlap_threshold = driver_overlap_threshold
        self.min_driver_observations = max(1, min_driver_observations)
        self.min_consistency_ratio = min_consistency_ratio
        self.similarity_threshold = similarity_threshold
        self.max_missing_frames = max_missing_frames

        self.event_folder = event_folder or "events"
        os.makedirs(self.event_folder, exist_ok=True)

        self.current_frame = 0

        # Vehicle tracking states
        # vehicle_track_id -> {"last_seen_frame": int, "plate": str, "raw_ocr": str, "plate_bbox": tuple, "vehicle_bbox": tuple, "vehicle_type": str}
        self.vehicles: Dict[int, Dict[str, Any]] = {}

        # Driver observations per vehicle
        # vehicle_track_id -> list of {"driver_track_id": int, "name": str, "similarity": float, "frame": int, "bbox": tuple}
        self.driver_observations: Dict[int, List[Dict[str, Any]]] = {}

        # Episode alert suppression: vehicle_track_id -> bool
        self.alerted_episodes: Dict[int, bool] = {}

    def reset_state(self):
        """Reset internal tracking state for new video session."""
        self.vehicles.clear()
        self.driver_observations.clear()
        self.alerted_episodes.clear()
        self.current_frame = 0

    @staticmethod
    def compute_person_vehicle_overlap(
        person_bbox: Tuple[int, int, int, int],
        vehicle_bbox: Tuple[int, int, int, int],
    ) -> float:
        """
        Calculate intersection-over-person (IoP) ratio.
        Returns float between 0.0 and 1.0 indicating what fraction of the person is inside the vehicle bbox.
        """
        px1, py1, px2, py2 = person_bbox
        vx1, vy1, vx2, vy2 = vehicle_bbox

        ix1 = max(px1, vx1)
        iy1 = max(py1, vy1)
        ix2 = min(px2, vx2)
        iy2 = min(py2, vy2)

        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        inter_area = (ix2 - ix1) * (iy2 - iy1)
        person_area = max(1, (px2 - px1) * (py2 - py1))
        return float(inter_area) / float(person_area)

    def find_driver_candidate(
        self,
        vehicle_bbox: Tuple[int, int, int, int],
        person_objects: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """
        Identify a person track that qualifies as a driver candidate inside the vehicle.
        A person must have substantial bounding-box containment or overlap in the vehicle.
        People merely standing nearby or walking beside the car are rejected.
        """
        vx1, vy1, vx2, vy2 = vehicle_bbox
        v_center_x = (vx1 + vx2) / 2.0
        v_width = vx2 - vx1
        v_height = vy2 - vy1

        best_candidate = None
        best_overlap = 0.0

        for person in person_objects:
            if person.get("class_name") != "person" or person.get("track_id") is None:
                continue

            px1, py1, px2, py2 = person["bbox"]
            overlap = self.compute_person_vehicle_overlap((px1, py1, px2, py2), vehicle_bbox)

            # Person must overlap significantly with the vehicle
            if overlap >= self.driver_overlap_threshold:
                # Also verify person is in upper/cabin area of the vehicle, not under the wheels
                person_center_y = (py1 + py2) / 2.0
                if person_center_y < (vy1 + 0.85 * v_height):
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_candidate = person

        return best_candidate

    def process(
        self,
        vehicle_objects: List[Dict[str, Any]],
        person_objects: List[Dict[str, Any]],
        anpr_results: List[Dict[str, Any]],
        frame: np.ndarray,
        current_frame: Optional[int] = None,
        identities: Optional[Dict[int, Dict[str, Any]]] = None,
        video_time: Optional[float] = None,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Process vehicle and person tracks, ANPR detections, and face identities.
        Returns generated mismatch events.
        """
        if current_frame is not None:
            self.current_frame = current_frame
        else:
            self.current_frame += 1

        events = []
        currently_detected_vehicles = set()
        identities = identities or {}

        # 1. Update vehicle records from ANPR detections
        anpr_map_by_track = {}
        for anpr in anpr_results:
            v_track = anpr.get("track_id")
            if v_track is not None:
                anpr_map_by_track[v_track] = anpr

        for v_obj in vehicle_objects:
            v_track_id = v_obj.get("track_id")
            if v_track_id is None:
                continue

            currently_detected_vehicles.add(v_track_id)
            v_bbox = v_obj["bbox"]
            v_type = v_obj.get("class_name", "vehicle")

            if v_track_id not in self.vehicles:
                self.vehicles[v_track_id] = {
                    "last_seen_frame": self.current_frame,
                    "plate": None,
                    "raw_ocr": None,
                    "plate_bbox": None,
                    "vehicle_bbox": v_bbox,
                    "vehicle_type": v_type,
                }

            v_rec = self.vehicles[v_track_id]
            v_rec["last_seen_frame"] = self.current_frame
            v_rec["vehicle_bbox"] = v_bbox
            v_rec["vehicle_type"] = v_type

            # Check if ANPR has new plate info for this vehicle
            anpr = anpr_map_by_track.get(v_track_id)
            if anpr:
                chosen_plate = anpr.get("stable_plate") or anpr.get("validated_plate")
                if chosen_plate:
                    v_rec["plate"] = normalize_plate_number(chosen_plate)
                    v_rec["raw_ocr"] = anpr.get("raw_ocr")
                    v_rec["plate_bbox"] = anpr.get("plate_bbox")

        # 2. For each tracked vehicle, check for driver candidate and evaluate identity
        for v_track_id in currently_detected_vehicles:
            v_rec = self.vehicles.get(v_track_id)
            if not v_rec:
                continue

            plate = v_rec.get("plate")
            if not plate:
                # Plate not yet read or unreadable -> insufficient evidence for mismatch
                continue

            # Look up vehicle in registry
            reg_entry = self.registry.get_owner(plate)
            if not reg_entry:
                # Unregistered vehicle -> handled separately, not a driver-owner mismatch
                continue

            expected_owner = reg_entry.get("owner_name")
            if not expected_owner:
                continue

            # Find driver candidate
            driver_candidate = self.find_driver_candidate(v_rec["vehicle_bbox"], person_objects)
            if not driver_candidate:
                # No person associated inside the vehicle
                continue

            d_track_id = driver_candidate["track_id"]
            d_bbox = driver_candidate["bbox"]

            # Check face recognition result for driver track
            driver_identity_info = identities.get(d_track_id, {})
            d_name = driver_identity_info.get("name") or driver_identity_info.get("person_name") or "Unknown"
            d_sim = driver_identity_info.get("similarity") or driver_identity_info.get("face_similarity")

            # Record observation if driver candidate has a recognized or tested face
            if v_track_id not in self.driver_observations:
                self.driver_observations[v_track_id] = []

            obs_list = self.driver_observations[v_track_id]
            obs_list.append({
                "driver_track_id": d_track_id,
                "name": d_name,
                "similarity": float(d_sim) if d_sim is not None else None,
                "frame": self.current_frame,
                "driver_bbox": d_bbox,
            })

            # 3. Temporal evaluation of driver observations
            decision = self.evaluate_vehicle_driver_observations(v_track_id, expected_owner)

            outcome = decision["outcome"]
            if outcome == "MISMATCH":
                # Confirmed mismatch! Generate event if not already alerted for this observation episode
                if not self.alerted_episodes.get(v_track_id, False):
                    event = self.create_mismatch_event(
                        vehicle_track_id=v_track_id,
                        vehicle_record=v_rec,
                        reg_entry=reg_entry,
                        decision=decision,
                        frame=frame,
                        video_time=video_time,
                        session_id=session_id,
                    )
                    events.append(event)
                    self.alerted_episodes[v_track_id] = True

        # 4. Cleanup vehicles missing for longer than max_missing_frames
        for v_track_id in list(self.vehicles.keys()):
            if v_track_id not in currently_detected_vehicles:
                missing_frames = self.current_frame - self.vehicles[v_track_id]["last_seen_frame"]
                if missing_frames > self.max_missing_frames:
                    # Vehicle has exited the scene; episode ends
                    self.vehicles.pop(v_track_id, None)
                    self.driver_observations.pop(v_track_id, None)
                    self.alerted_episodes.pop(v_track_id, None)

        return events

    def evaluate_vehicle_driver_observations(
        self,
        vehicle_track_id: int,
        expected_owner: str,
    ) -> Dict[str, Any]:
        """
        Evaluate temporal driver observations for a vehicle.
        Outcomes:
          - OWNER_MATCH
          - MISMATCH
          - UNKNOWN_DRIVER
          - INSUFFICIENT_EVIDENCE
        """
        observations = self.driver_observations.get(vehicle_track_id, [])
        if not observations:
            return {"outcome": "INSUFFICIENT_EVIDENCE", "reason": "No driver observations"}

        # Filter observations that have face recognition results
        valid_face_obs = [
            obs for obs in observations
            if obs["similarity"] is not None and obs["similarity"] >= self.similarity_threshold
        ]

        if len(valid_face_obs) < self.min_driver_observations:
            # Not enough high-confidence observations yet
            # Check if all observations so far are Unknown
            unknown_obs = [obs for obs in observations if obs["name"] == "Unknown"]
            if len(unknown_obs) >= self.min_driver_observations:
                return {
                    "outcome": "UNKNOWN_DRIVER",
                    "reason": "Driver observed but face not recognized in enrolled database",
                    "driver_track_id": observations[-1]["driver_track_id"],
                    "driver_name": "Unknown",
                    "similarity": None,
                    "driver_bbox": observations[-1].get("driver_bbox"),
                }
            return {
                "outcome": "INSUFFICIENT_EVIDENCE",
                "reason": f"Accumulated {len(valid_face_obs)}/{self.min_driver_observations} confirmed driver frames",
            }

        # Count frequencies of recognized names among confirmed observations
        names = [obs["name"] for obs in valid_face_obs]
        counts = Counter(names)
        most_common_name, count = counts.most_common(1)[0]
        ratio = count / len(valid_face_obs)

        if ratio < self.min_consistency_ratio:
            return {
                "outcome": "INSUFFICIENT_EVIDENCE",
                "reason": f"Driver identity inconsistent across observations (top ratio {ratio:.2f})",
            }

        # Highest confidence observation for the dominant identity
        best_obs = max(
            [obs for obs in valid_face_obs if obs["name"] == most_common_name],
            key=lambda o: o["similarity"] or 0.0,
        )

        norm_expected = expected_owner.strip().lower()
        norm_detected = most_common_name.strip().lower()

        if norm_detected == norm_expected:
            return {
                "outcome": "OWNER_MATCH",
                "reason": f"Driver confirmed as registered owner ({expected_owner})",
                "driver_name": most_common_name,
                "similarity": best_obs["similarity"],
                "driver_track_id": best_obs["driver_track_id"],
                "driver_bbox": best_obs["driver_bbox"],
            }
        else:
            return {
                "outcome": "MISMATCH",
                "reason": f"Driver confirmed as '{most_common_name}' (expected registered owner: '{expected_owner}')",
                "driver_name": most_common_name,
                "similarity": best_obs["similarity"],
                "driver_track_id": best_obs["driver_track_id"],
                "driver_bbox": best_obs["driver_bbox"],
                "observation_count": count,
                "total_observations": len(valid_face_obs),
                "consistency_ratio": ratio,
            }

    def create_mismatch_event(
        self,
        vehicle_track_id: int,
        vehicle_record: Dict[str, Any],
        reg_entry: Dict[str, Any],
        decision: Dict[str, Any],
        frame: np.ndarray,
        video_time: Optional[float] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate structured VEHICLE_OWNER_MISMATCH event and evidence image."""
        now = datetime.now()
        timestamp = now.isoformat()
        event_id = f"MISMATCH_{now.strftime('%Y%m%d%H%M%S%f')[:17]}"

        plate_num = vehicle_record.get("plate", "UNKNOWN")
        expected_owner = reg_entry.get("owner_name", "Unknown")
        detected_driver = decision.get("driver_name", "Unknown")
        similarity = decision.get("similarity")

        evidence_frame = self.prepare_evidence_frame(
            frame=frame,
            vehicle_bbox=vehicle_record["vehicle_bbox"],
            driver_bbox=decision.get("driver_bbox"),
            plate_bbox=vehicle_record.get("plate_bbox"),
            vehicle_track_id=vehicle_track_id,
            plate_number=plate_num,
            expected_owner=expected_owner,
            detected_driver=detected_driver,
            similarity=similarity,
            event_id=event_id,
        )

        filename = f"{event_id}.jpg"
        evidence_path = os.path.join(self.event_folder, filename)
        saved = cv2.imwrite(evidence_path, evidence_frame)
        if not saved:
            evidence_path = None

        return {
            "event_id": event_id,
            "event_type": "VEHICLE_OWNER_MISMATCH",
            "track_id": vehicle_track_id,
            "object": vehicle_record.get("vehicle_type", "VEHICLE").upper(),
            "plate_number": plate_num,
            "person_name": detected_driver,
            "face_similarity": similarity,
            "authorization_status": "MISMATCH",
            "camera_id": self.camera_id,
            "frame": self.current_frame,
            "timestamp": timestamp,
            "duration_seconds": video_time,
            "response": "SECURITY ALERT - DRIVER MISMATCH",
            "evidence": evidence_path,
            "review_status": "UNREVIEWED",
            "session_id": session_id or "LEGACY",
            "metadata": {
                "plate_number": plate_num,
                "expected_owner": expected_owner,
                "detected_driver": detected_driver,
                "face_similarity": similarity,
                "driver_track_id": decision.get("driver_track_id"),
                "raw_ocr": vehicle_record.get("raw_ocr"),
                "reason": decision.get("reason"),
                "observation_count": decision.get("observation_count"),
                "consistency_ratio": decision.get("consistency_ratio"),
            },
        }

    def prepare_evidence_frame(
        self,
        frame: np.ndarray,
        vehicle_bbox: Tuple[int, int, int, int],
        driver_bbox: Optional[Tuple[int, int, int, int]],
        plate_bbox: Optional[Tuple[int, int, int, int]],
        vehicle_track_id: int,
        plate_number: str,
        expected_owner: str,
        detected_driver: str,
        similarity: Optional[float],
        event_id: str,
    ) -> np.ndarray:
        """Render annotated evidence frame for vehicle-owner mismatch."""
        evidence = frame.copy()
        h, w = evidence.shape[:2]

        mismatch_color = (0, 0, 255)  # Red
        plate_color = (0, 255, 0)     # Green
        driver_color = (0, 165, 255)  # Orange

        # 1. Vehicle Bounding Box
        vx1, vy1, vx2, vy2 = vehicle_bbox
        cv2.rectangle(evidence, (vx1, vy1), (vx2, vy2), mismatch_color, 3)
        cv2.putText(
            evidence,
            f"VEHICLE ID:{vehicle_track_id}",
            (vx1, max(vy1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            mismatch_color,
            2,
            cv2.LINE_AA,
        )

        # 2. Driver Bounding Box
        if driver_bbox:
            dx1, dy1, dx2, dy2 = driver_bbox
            cv2.rectangle(evidence, (dx1, dy1), (dx2, dy2), driver_color, 2)
            sim_str = f" ({similarity:.2f})" if similarity is not None else ""
            cv2.putText(
                evidence,
                f"DRIVER: {detected_driver}{sim_str}",
                (dx1, max(dy1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                driver_color,
                2,
                cv2.LINE_AA,
            )

        # 3. Plate Bounding Box
        if plate_bbox:
            px1, py1, px2, py2 = plate_bbox
            cv2.rectangle(evidence, (px1, py1), (px2, py2), plate_color, 2)
            cv2.putText(
                evidence,
                f"PLATE: {plate_number}",
                (px1, max(py1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                plate_color,
                2,
                cv2.LINE_AA,
            )

        # 4. Top Header Banner
        cv2.rectangle(evidence, (10, 10), (620, 80), (20, 20, 20), -1)
        cv2.putText(
            evidence,
            "VEHICLE-OWNER MISMATCH DETECTED",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            mismatch_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            evidence,
            f"Event: {event_id} | Camera: {self.camera_id} | Frame: {self.current_frame}",
            (20, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        # 5. Details Card
        cv2.rectangle(evidence, (10, 90), (450, 195), (30, 30, 30), -1)
        cv2.putText(
            evidence,
            f"Registration Plate: {plate_number}",
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            evidence,
            f"Registered Owner:  {expected_owner}",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        sim_val = f" (Confidence {similarity:.2f})" if similarity is not None else ""
        cv2.putText(
            evidence,
            f"Detected Driver:   {detected_driver}{sim_val}",
            (20, 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            mismatch_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            evidence,
            "Decision: POTENTIAL MISMATCH CONFIRMED",
            (20, 187),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        return evidence
