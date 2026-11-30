from datetime import datetime
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np


class RestrictedZone:
    """Represents a validated polygonal restricted zone with normalized coordinates."""

    def __init__(
        self,
        zone_id: str,
        name: str,
        polygon: List[Tuple[float, float]],
        authorized_identities: Optional[List[str]] = None,
        camera_id: str = "CAM_01",
        alert_on_unknown: bool = True,
        is_enabled: bool = True,
    ):
        self.zone_id = str(zone_id).strip()
        self.name = str(name).strip()
        self.camera_id = camera_id
        self.alert_on_unknown = alert_on_unknown
        self.is_enabled = is_enabled
        self.authorized_identities = set(
            ident.strip() for ident in (authorized_identities or []) if ident and ident.strip()
        )
        self.polygon = self._validate_and_normalize_polygon(polygon)

    @staticmethod
    def _validate_and_normalize_polygon(points: Any) -> List[Tuple[float, float]]:
        """Validate that polygon has >=3 vertices and coordinates in [0.0, 1.0]."""
        if not points or len(points) < 3:
            raise ValueError("Polygon must contain at least 3 vertices.")

        normalized_points = []
        for pt in points:
            if not (isinstance(pt, (list, tuple)) and len(pt) >= 2):
                raise ValueError(f"Invalid polygon vertex: {pt}")
            x = float(pt[0])
            y = float(pt[1])
            # Clamp or validate range [0.0, 1.0]
            if x < -0.01 or x > 1.01 or y < -0.01 or y > 1.01:
                raise ValueError(f"Polygon coordinates must be normalized in [0.0, 1.0]. Got ({x}, {y})")
            clamped_x = max(0.0, min(1.0, x))
            clamped_y = max(0.0, min(1.0, y))
            normalized_points.append((clamped_x, clamped_y))

        # Check non-zero area using Shoelace formula
        pts = np.array(normalized_points, dtype=np.float32)
        x = pts[:, 0]
        y = pts[:, 1]
        area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        if area < 1e-6:
            raise ValueError("Polygon area is too small or vertices are collinear.")

        return normalized_points

    def get_pixel_polygon(self, width: int, height: int) -> np.ndarray:
        """Convert normalized points to pixel coordinates for given frame resolution."""
        pixel_pts = [
            [int(x * width), int(y * height)]
            for (x, y) in self.polygon
        ]
        return np.array(pixel_pts, dtype=np.int32)

    def contains_point(self, norm_x: float, norm_y: float) -> bool:
        """Determine if normalized (x, y) point is inside or on the polygon boundary."""
        pts = np.array(self.polygon, dtype=np.float32)
        # cv2.pointPolygonTest: returns >= 0 if inside or on edge
        res = cv2.pointPolygonTest(pts, (float(norm_x), float(norm_y)), measureDist=False)
        return res >= 0

    def is_authorized(self, person_name: Optional[str]) -> bool:
        """Check if person_name is in the authorized identities set."""
        if not person_name or person_name == "Unknown":
            return False
        return person_name in self.authorized_identities


class RestrictedZoneMonitor:
    """Modular engine for person-specific restricted zone monitoring."""

    def __init__(
        self,
        zones: Optional[List[RestrictedZone]] = None,
        confirm_frames: int = 3,
        grace_period_frames: int = 15,
        max_missing_frames: int = 30,
        similarity_threshold: float = 0.45,
        event_folder: Optional[str] = None,
        camera_id: str = "CAM_01",
    ):
        self.camera_id = camera_id
        self.confirm_frames = max(1, confirm_frames)
        self.grace_period_frames = max(1, grace_period_frames)
        self.max_missing_frames = max_missing_frames
        self.similarity_threshold = similarity_threshold

        self.event_folder = event_folder or "events"
        os.makedirs(self.event_folder, exist_ok=True)

        self.zones: Dict[str, RestrictedZone] = {}
        if zones:
            for zone in zones:
                self.zones[zone.zone_id] = zone

        self.current_frame = 0

        # State tracking per (track_id, zone_id)
        # States: "OUTSIDE", "ENTERING", "INSIDE"
        self.occupancy_state: Dict[Tuple[int, str], str] = {}
        self.entry_counters: Dict[Tuple[int, str], int] = {}
        self.alerted_entries: Dict[Tuple[int, str], bool] = {}

        # Person track identity tracking
        # track_id -> {"best_name": str, "best_similarity": float, "last_observed_frame": int, "frames_tracked": int}
        self.track_identities: Dict[int, Dict[str, Any]] = {}
        self.track_last_seen: Dict[int, int] = {}

    def add_zone(self, zone: RestrictedZone):
        """Register or update a restricted zone."""
        self.zones[zone.zone_id] = zone

    def remove_zone(self, zone_id: str):
        """Remove a restricted zone by its ID."""
        self.zones.pop(zone_id, None)
        # Clean up zone specific tracking states
        keys_to_remove = [k for k in self.occupancy_state if k[1] == zone_id]
        for k in keys_to_remove:
            self.occupancy_state.pop(k, None)
            self.entry_counters.pop(k, None)
            self.alerted_entries.pop(k, None)

    def load_zones_from_db(self, camera_id: Optional[str] = None):
        """Load enabled zones from SQLite database."""
        from scripts.database import get_restricted_zones
        zone_records = get_restricted_zones(camera_id=camera_id or self.camera_id, enabled_only=True)
        self.zones.clear()
        for rec in zone_records:
            try:
                zone = RestrictedZone(
                    zone_id=rec["zone_id"],
                    name=rec["name"],
                    polygon=rec["polygon"],
                    authorized_identities=rec["authorized_identities"],
                    camera_id=rec.get("camera_id", self.camera_id),
                    alert_on_unknown=rec.get("alert_on_unknown", True),
                    is_enabled=rec.get("is_enabled", True),
                )
                self.zones[zone.zone_id] = zone
            except Exception as e:
                print(f"Warning: Failed to load zone {rec.get('zone_id')}: {e}")

    def reset_state(self):
        """Reset all active tracking and occupancy states (e.g. for new session)."""
        self.occupancy_state.clear()
        self.entry_counters.clear()
        self.alerted_entries.clear()
        self.track_identities.clear()
        self.track_last_seen.clear()
        self.current_frame = 0

    def update_track_identities(
        self,
        identities: Dict[int, Dict[str, Any]],
        current_frame: int,
    ):
        """Update and smooth face identities across frames to tolerate brief occlusions."""
        for track_id, info in identities.items():
            name = info.get("name") or info.get("person_name") or "Unknown"
            sim = info.get("similarity") or info.get("face_similarity")

            if track_id not in self.track_identities:
                self.track_identities[track_id] = {
                    "best_name": "Unknown",
                    "best_similarity": 0.0,
                    "first_frame": current_frame,
                    "last_seen_frame": current_frame,
                    "recognition_history": [],
                }

            rec = self.track_identities[track_id]
            rec["last_seen_frame"] = current_frame

            if name != "Unknown" and sim is not None and sim >= self.similarity_threshold:
                if sim >= rec["best_similarity"]:
                    rec["best_name"] = name
                    rec["best_similarity"] = float(sim)
                rec["recognition_history"].append((name, sim))

    def evaluate_authorization(
        self,
        track_id: int,
        zone: RestrictedZone,
    ) -> Tuple[str, Optional[str], Optional[float]]:
        """
        Evaluate authorization for a track in a zone.
        Returns: (outcome, person_name, similarity)
        outcome is one of: 'AUTHORIZED', 'UNAUTHORIZED', 'UNKNOWN', 'INSUFFICIENT_EVIDENCE'
        """
        track_info = self.track_identities.get(track_id)
        if not track_info:
            return "INSUFFICIENT_EVIDENCE", "Unknown", None

        best_name = track_info.get("best_name", "Unknown")
        best_sim = track_info.get("best_similarity", 0.0)

        # Check if recognized with sufficient confidence
        if best_name != "Unknown" and best_sim >= self.similarity_threshold:
            if zone.is_authorized(best_name):
                return "AUTHORIZED", best_name, best_sim
            else:
                return "UNAUTHORIZED", best_name, best_sim

        # If not recognized, check if still within grace period (identity may be occluded)
        frames_tracked = self.current_frame - track_info.get("first_frame", self.current_frame)
        if frames_tracked < self.grace_period_frames:
            return "INSUFFICIENT_EVIDENCE", "Unknown", None

        # After grace period without face match, outcome is UNKNOWN
        return "UNKNOWN", "Unknown", None

    def process(
        self,
        objects: List[Dict[str, Any]],
        frame: np.ndarray,
        current_frame: Optional[int] = None,
        identities: Optional[Dict[int, Dict[str, Any]]] = None,
        video_time: Optional[float] = None,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Process frame objects against configured restricted zones.
        Returns generated events.
        """
        if current_frame is not None:
            self.current_frame = current_frame
        else:
            self.current_frame += 1

        height, width = frame.shape[:2]
        events = []
        currently_detected_tracks = set()

        if identities:
            self.update_track_identities(identities, self.current_frame)

        # Process each person track
        for obj in objects:
            if obj.get("class_name") != "person":
                continue

            track_id = obj.get("track_id")
            if track_id is None:
                continue

            currently_detected_tracks.add(track_id)
            self.track_last_seen[track_id] = self.current_frame

            if track_id not in self.track_identities:
                self.track_identities[track_id] = {
                    "best_name": "Unknown",
                    "best_similarity": 0.0,
                    "first_frame": self.current_frame,
                    "last_seen_frame": self.current_frame,
                    "recognition_history": [],
                }

            x1, y1, x2, y2 = obj["bbox"]
            # Bottom-center point
            bottom_center_x = (x1 + x2) / 2.0
            bottom_center_y = float(y2)

            norm_x = max(0.0, min(1.0, bottom_center_x / width))
            norm_y = max(0.0, min(1.0, bottom_center_y / height))

            bbox = (int(x1), int(y1), int(x2), int(y2))

            # Test point against each enabled zone
            for zone_id, zone in self.zones.items():
                if not zone.is_enabled:
                    continue

                state_key = (track_id, zone_id)
                current_state = self.occupancy_state.get(state_key, "OUTSIDE")
                is_inside = zone.contains_point(norm_x, norm_y)

                if is_inside:
                    if current_state == "OUTSIDE":
                        # Begin entry confirmation
                        self.occupancy_state[state_key] = "ENTERING"
                        self.entry_counters[state_key] = 1

                    elif current_state == "ENTERING":
                        self.entry_counters[state_key] = self.entry_counters.get(state_key, 0) + 1

                        if self.entry_counters[state_key] >= self.confirm_frames:
                            # Confirmed zone entry!
                            self.occupancy_state[state_key] = "INSIDE"

                            outcome, person_name, similarity = self.evaluate_authorization(track_id, zone)

                            # Determine whether this entry should trigger a security event
                            should_alert = False
                            if outcome == "UNAUTHORIZED":
                                should_alert = True
                            elif outcome == "UNKNOWN" and zone.alert_on_unknown:
                                should_alert = True

                            # Alert only once per continuous occupancy episode
                            if should_alert and not self.alerted_entries.get(state_key, False):
                                event = self.create_zone_entry_event(
                                    zone=zone,
                                    track_id=track_id,
                                    outcome=outcome,
                                    person_name=person_name,
                                    similarity=similarity,
                                    frame=frame,
                                    bbox=bbox,
                                    video_time=video_time,
                                    session_id=session_id,
                                )
                                events.append(event)
                                self.alerted_entries[state_key] = True

                    elif current_state == "INSIDE":
                        # Person is still inside zone
                        # If previously outcome was UNKNOWN/INSUFFICIENT and person was not alerted,
                        # but now face recognition confirms UNAUTHORIZED, emit alert
                        if not self.alerted_entries.get(state_key, False):
                            outcome, person_name, similarity = self.evaluate_authorization(track_id, zone)
                            if outcome == "UNAUTHORIZED" or (outcome == "UNKNOWN" and zone.alert_on_unknown):
                                event = self.create_zone_entry_event(
                                    zone=zone,
                                    track_id=track_id,
                                    outcome=outcome,
                                    person_name=person_name,
                                    similarity=similarity,
                                    frame=frame,
                                    bbox=bbox,
                                    video_time=video_time,
                                    session_id=session_id,
                                )
                                events.append(event)
                                self.alerted_entries[state_key] = True

                else:
                    # Outside zone
                    if current_state in ("INSIDE", "ENTERING"):
                        # Person exited or aborted entry
                        self.occupancy_state[state_key] = "OUTSIDE"
                        self.entry_counters.pop(state_key, None)
                        # Reset alerted status so future re-entry triggers a fresh event
                        self.alerted_entries.pop(state_key, None)

        # Cleanup tracks that disappeared for longer than max_missing_frames
        for track_id in list(self.track_last_seen.keys()):
            if track_id not in currently_detected_tracks:
                if (self.current_frame - self.track_last_seen[track_id]) > self.max_missing_frames:
                    self.track_last_seen.pop(track_id, None)
                    self.track_identities.pop(track_id, None)
                    keys_to_pop = [k for k in self.occupancy_state if k[0] == track_id]
                    for k in keys_to_pop:
                        self.occupancy_state.pop(k, None)
                        self.entry_counters.pop(k, None)
                        self.alerted_entries.pop(k, None)

        return events

    def create_zone_entry_event(
        self,
        zone: RestrictedZone,
        track_id: int,
        outcome: str,
        person_name: str,
        similarity: Optional[float],
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        video_time: Optional[float] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate structured RESTRICTED_ZONE_ENTRY event and evidence image."""
        now = datetime.now()
        timestamp = now.isoformat()
        event_id = f"ZONE_{now.strftime('%Y%m%d%H%M%S%f')[:17]}"

        # Prepare evidence image
        evidence_frame = self.prepare_evidence_frame(
            frame=frame,
            zone=zone,
            bbox=bbox,
            track_id=track_id,
            outcome=outcome,
            person_name=person_name,
            similarity=similarity,
            event_id=event_id,
        )

        filename = f"{event_id}.jpg"
        evidence_path = os.path.join(self.event_folder, filename)
        saved = cv2.imwrite(evidence_path, evidence_frame)
        if not saved:
            evidence_path = None

        if outcome == "UNAUTHORIZED":
            response = "SECURITY ALERT - UNAUTHORIZED PERSON ENTRY"
        elif outcome == "UNKNOWN":
            response = "VERIFY IDENTITY - UNRECOGNIZED PERSON ENTRY"
        else:
            response = "ZONE ENTRY LOG"

        return {
            "event_id": event_id,
            "event_type": "RESTRICTED_ZONE_ENTRY",
            "track_id": track_id,
            "zone_id": zone.zone_id,
            "zone_name": zone.name,
            "person_name": person_name,
            "face_similarity": similarity,
            "authorization_status": outcome,
            "object": "PERSON",
            "direction": "ENTRY",
            "camera_id": zone.camera_id,
            "frame": self.current_frame,
            "timestamp": timestamp,
            "duration_seconds": video_time,
            "response": response,
            "evidence": evidence_path,
            "review_status": "UNREVIEWED",
            "session_id": session_id or "LEGACY",
            "metadata": {
                "zone_id": zone.zone_id,
                "zone_name": zone.name,
                "authorized_identities": list(zone.authorized_identities),
                "outcome": outcome,
                "video_time": video_time,
            },
        }

    def prepare_evidence_frame(
        self,
        frame: np.ndarray,
        zone: RestrictedZone,
        bbox: Tuple[int, int, int, int],
        track_id: int,
        outcome: str,
        person_name: str,
        similarity: Optional[float],
        event_id: str,
    ) -> np.ndarray:
        """Draw annotated evidence frame with zone polygon, person box, and header info."""
        evidence = frame.copy()
        h, w = evidence.shape[:2]

        # Determine color scheme: Unauthorized = Red (0,0,255), Unknown = Amber (0,165,255), Authorized = Green (0,255,0)
        if outcome == "UNAUTHORIZED":
            color = (0, 0, 255)
            status_text = "UNAUTHORIZED PERSON IN RESTRICTED ZONE"
        elif outcome == "UNKNOWN":
            color = (0, 165, 255)
            status_text = "UNRECOGNIZED IDENTITY IN RESTRICTED ZONE"
        else:
            color = (0, 255, 0)
            status_text = "AUTHORIZED ZONE ENTRY"

        # 1. Draw polygon overlay with semi-transparent tint
        overlay = evidence.copy()
        poly_pts = zone.get_pixel_polygon(w, h)
        cv2.fillPoly(overlay, [poly_pts], color)
        cv2.addWeighted(overlay, 0.25, evidence, 0.75, 0, evidence)
        cv2.polylines(evidence, [poly_pts], isClosed=True, color=color, thickness=3)

        # Draw zone name tag
        centroid = np.mean(poly_pts, axis=0).astype(int)
        cv2.putText(
            evidence,
            f"ZONE: {zone.name}",
            (centroid[0] - 40, centroid[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # 2. Draw person bounding box
        x1, y1, x2, y2 = bbox
        cv2.rectangle(evidence, (x1, y1), (x2, y2), color, 3)

        # Label above person
        label_text = f"ID:{track_id} | {person_name}"
        if similarity is not None:
            label_text += f" ({similarity:.2f})"
        cv2.putText(
            evidence,
            label_text,
            (x1, max(y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

        # 3. Banner Header
        cv2.rectangle(evidence, (10, 10), (550, 75), (20, 20, 20), -1)
        cv2.putText(
            evidence,
            status_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            evidence,
            f"Event: {event_id} | Camera: {zone.camera_id} | Frame: {self.current_frame}",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        # 4. Details box
        cv2.rectangle(evidence, (10, 85), (420, 175), (30, 30, 30), -1)
        cv2.putText(
            evidence,
            f"Restricted Zone: {zone.name} ({zone.zone_id})",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        auth_list_str = ", ".join(zone.authorized_identities) if zone.authorized_identities else "None (Strict)"
        if len(auth_list_str) > 35:
            auth_list_str = auth_list_str[:32] + "..."
        cv2.putText(
            evidence,
            f"Authorized list: {auth_list_str}",
            (20, 132),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            evidence,
            f"Entrant: {person_name} | Outcome: {outcome}",
            (20, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

        return evidence

    def draw_zones_on_frame(
        self,
        frame: np.ndarray,
        active_track_outcomes: Optional[Dict[str, str]] = None,
    ) -> np.ndarray:
        """
        Draw all active configured zones on video preview frame.
        active_track_outcomes: map of zone_id -> outcome ('UNAUTHORIZED', 'UNKNOWN', 'AUTHORIZED')
        """
        if not self.zones:
            return frame

        h, w = frame.shape[:2]
        overlay = frame.copy()

        for zone_id, zone in self.zones.items():
            if not zone.is_enabled:
                continue

            # Determine color: default is Cyan/Teal (255, 200, 0), or match active breach
            status = (active_track_outcomes or {}).get(zone_id)
            if status == "UNAUTHORIZED":
                color = (0, 0, 255)
            elif status == "UNKNOWN":
                color = (0, 165, 255)
            elif status == "AUTHORIZED":
                color = (0, 255, 0)
            else:
                color = (255, 180, 0)

            poly_pts = zone.get_pixel_polygon(w, h)
            cv2.fillPoly(overlay, [poly_pts], color)
            cv2.polylines(frame, [poly_pts], isClosed=True, color=color, thickness=2)

            # Draw zone label
            pts_array = np.array(poly_pts)
            min_y = int(np.min(pts_array[:, 1]))
            center_x = int(np.mean(pts_array[:, 0]))

            label = f"ZONE: {zone.name}"
            cv2.putText(
                frame,
                label,
                (max(10, center_x - 50), max(25, min_y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
        return frame
