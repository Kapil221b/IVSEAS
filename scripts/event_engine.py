import cv2
import os
from datetime import datetime


class IBVAPEventEngine:

    def __init__(
        self,
        line_y=500,
        confirm_frames=3,
        loitering_seconds=10,
        camera_id="CAM_01",
        event_folder=None
    ):

        self.line_y = line_y
        self.confirm_frames = confirm_frames
        self.loitering_seconds = loitering_seconds
        self.camera_id = camera_id

        if event_folder is None:
            event_folder = "events"

        self.event_folder = event_folder

        os.makedirs(
            self.event_folder,
            exist_ok=True
        )

        # -------------------------------
        # Track state
        # -------------------------------

        self.track_history = {}
        self.track_state = {}
        self.crossing_counter = {}
        self.last_seen = {}
        self.track_status = {}

        # Latest face-recognition result for each ByteTrack ID.
        self.track_identity = {}

        # -------------------------------
        # Loitering state
        # -------------------------------

        self.observed_since = {}
        self.loitering_alerted = set()

        # -------------------------------
        # Frame counter
        # -------------------------------

        self.current_frame = 0

        # -------------------------------
        # Extended monitors
        # -------------------------------
        try:
            from scripts.restricted_zone_monitor import RestrictedZoneMonitor
            self.zone_monitor = RestrictedZoneMonitor(
                camera_id=self.camera_id,
                event_folder=self.event_folder
            )
            self.zone_monitor.load_zones_from_db(camera_id=self.camera_id)
        except Exception as e:
            print(f"Warning: could not initialize zone monitor: {e}")
            self.zone_monitor = None

        try:
            from scripts.vehicle_mismatch_detector import VehicleMismatchDetector
            self.mismatch_detector = VehicleMismatchDetector(
                camera_id=self.camera_id,
                event_folder=self.event_folder
            )
            self.mismatch_detector.registry.load_from_db()
        except Exception as e:
            print(f"Warning: could not initialize vehicle mismatch detector: {e}")
            self.mismatch_detector = None


    def reset_state(self):
        """Reset tracking and event states for a new video session."""
        self.track_history.clear()
        self.track_state.clear()
        self.crossing_counter.clear()
        self.last_seen.clear()
        self.track_status.clear()
        self.track_identity.clear()
        self.observed_since.clear()
        self.loitering_alerted.clear()
        self.current_frame = 0
        if self.zone_monitor:
            self.zone_monitor.reset_state()
            self.zone_monitor.load_zones_from_db(camera_id=self.camera_id)
        if self.mismatch_detector:
            self.mismatch_detector.reset_state()
            self.mismatch_detector.registry.load_from_db()


    # ==========================================
    # MAIN EVENT PROCESSOR
    # ==========================================

    def process(
        self,
        objects,
        frame,
        video_time,
        is_night=True,
        identities=None,
        anpr_results=None,
        session_id=None,
    ):

        self.current_frame += 1

        events = []

        currently_detected = set()
        identities = identities or {}


        for obj in objects:

            # Only persons participate in our
            # current intrusion/loitering rules.

            if obj["class_name"] != "person":
                continue


            track_id = obj["track_id"]

            if track_id is None:
                continue


            x1, y1, x2, y2 = obj["bbox"]

            bbox = (
                int(x1),
                int(y1),
                int(x2),
                int(y2)
            )


            # Bottom-center point
            current_point = (
                int((x1 + x2) / 2),
                int(y2)
            )

            current_y = current_point[1]

            currently_detected.add(track_id)

            # Preserve the last successful identity when a later frame
            # has no usable face-recognition result.
            identity_info = identities.get(track_id)
            if identity_info:
                name = identity_info.get("name", "Unknown")
                similarity = identity_info.get("similarity")
                if name != "Unknown" and similarity is not None:
                    self.track_identity[track_id] = {
                        "person_name": name,
                        "face_similarity": similarity
                    }
                elif track_id not in self.track_identity:
                    self.track_identity[track_id] = {
                        "person_name": "Unknown",
                        "face_similarity": None
                    }
            elif track_id not in self.track_identity:
                self.track_identity[track_id] = {
                    "person_name": "Unknown",
                    "face_similarity": None
                }


            # ==================================
            # TRACK LIFECYCLE
            # ==================================

            self.last_seen[track_id] = (
                self.current_frame
            )

            self.track_status[track_id] = "ACTIVE"


            # ==================================
            # LOITERING
            # ==================================

            if is_night:

                if track_id not in self.observed_since:

                    self.observed_since[
                        track_id
                    ] = video_time


                duration = (
                    video_time
                    -
                    self.observed_since[track_id]
                )


                if (
                    duration >= self.loitering_seconds
                    and
                    track_id
                    not in self.loitering_alerted
                ):

                    event = (
                        self.create_loitering_event(
                            track_id=track_id,
                            duration=duration,
                            frame=frame,
                            bbox=bbox,
                            identity=self.track_identity.get(track_id)
                        )
                    )

                    events.append(event)

                    self.loitering_alerted.add(
                        track_id
                    )


            # ==================================
            # PREVIOUS POSITION
            # ==================================

            previous_point = (
                self.track_history.get(
                    track_id
                )
            )


            if previous_point is None:

                self.track_history[
                    track_id
                ] = current_point

                self.track_state[
                    track_id
                ] = "UNKNOWN"

                continue


            previous_y = previous_point[1]


            # ==================================
            # CROSSING DETECTION
            # ==================================

            crossed_downward = (
                previous_y < self.line_y
                and
                current_y >= self.line_y
            )


            crossed_upward = (
                previous_y > self.line_y
                and
                current_y <= self.line_y
            )


            # ==================================
            # POSSIBLE ENTRY
            # ==================================

            if crossed_downward:

                if (
                    self.track_state.get(track_id)
                    == "OUTSIDE"
                ):

                    self.crossing_counter[
                        track_id
                    ] = 1


            # ==================================
            # CONFIRM ENTRY
            # ==================================

            if track_id in self.crossing_counter:

                if current_y >= self.line_y:

                    if not crossed_downward:

                        self.crossing_counter[
                            track_id
                        ] += 1


                    count = (
                        self.crossing_counter[
                            track_id
                        ]
                    )


                    if count >= self.confirm_frames:

                        event = (
                            self.create_intrusion_event(
                                track_id=track_id,
                                frame=frame,
                                bbox=bbox,
                                identity=self.track_identity.get(track_id)
                            )
                        )

                        events.append(event)


                        self.track_state[
                            track_id
                        ] = "INSIDE"


                        del self.crossing_counter[
                            track_id
                        ]

                else:

                    self.crossing_counter.pop(
                        track_id,
                        None
                    )


            # ==================================
            # EXIT EVENT
            # ==================================

            if crossed_upward and self.track_state.get(track_id) == "INSIDE":
                event = self.create_exit_event(
                    track_id=track_id,
                    frame=frame,
                    bbox=bbox,
                    identity=self.track_identity.get(track_id)
                )
                events.append(event)

                self.track_state[track_id] = "OUTSIDE"


            # ==================================
            # INITIAL STATE
            # ==================================

            if (
                self.track_state.get(track_id)
                == "UNKNOWN"
            ):

                if current_y < self.line_y:

                    self.track_state[
                        track_id
                    ] = "OUTSIDE"

                elif current_y > self.line_y:

                    self.track_state[
                        track_id
                    ] = "INSIDE"


            # ==================================
            # UPDATE TRACK HISTORY
            # ==================================

            self.track_history[
                track_id
            ] = current_point


        # ==========================================
        # TRACK CLEANUP
        # ==========================================

        for track_id in list(
            self.last_seen.keys()
        ):

            if track_id not in currently_detected:

                missing_frames = (
                    self.current_frame
                    -
                    self.last_seen[track_id]
                )


                if missing_frames > 30:

                    self.track_history.pop(
                        track_id,
                        None
                    )

                    self.track_state.pop(
                        track_id,
                        None
                    )

                    self.crossing_counter.pop(
                        track_id,
                        None
                    )

                    self.last_seen.pop(
                        track_id,
                        None
                    )

                    self.track_status.pop(
                        track_id,
                        None
                    )

                    self.track_identity.pop(track_id, None)

                    self.observed_since.pop(
                        track_id,
                        None
                    )

                    self.loitering_alerted.discard(
                        track_id
                    )


        # --------------------------------------
        # RESTRICTED ZONE MONITORING
        # --------------------------------------
        if self.zone_monitor is not None and getattr(self.zone_monitor, "zones", None):
            zone_events = self.zone_monitor.process(
                objects=objects,
                frame=frame,
                current_frame=self.current_frame,
                identities=identities,
                video_time=video_time,
                session_id=session_id,
            )
            events.extend(zone_events)


        # --------------------------------------
        # VEHICLE-OWNER MISMATCH DETECTION
        # --------------------------------------
        if self.mismatch_detector is not None:
            vehicle_objects = [
                obj for obj in objects
                if obj.get("class_name") in ["car", "motorcycle", "bus", "truck"]
            ]
            person_objects = [
                obj for obj in objects
                if obj.get("class_name") == "person"
            ]
            if vehicle_objects:
                mismatch_events = self.mismatch_detector.process(
                    vehicle_objects=vehicle_objects,
                    person_objects=person_objects,
                    anpr_results=anpr_results or [],
                    frame=frame,
                    current_frame=self.current_frame,
                    identities=identities,
                    video_time=video_time,
                    session_id=session_id,
                )
                events.extend(mismatch_events)


        return events


    # ==========================================
    # EVIDENCE BASE
    # ==========================================

    def prepare_evidence_frame(
        self,
        frame,
        bbox,
        track_id,
        title,
        title_color,
        identity=None
    ):

        evidence = frame.copy()

        x1, y1, x2, y2 = bbox


        # --------------------------------------
        # Bounding box
        # --------------------------------------

        cv2.rectangle(
            evidence,
            (x1, y1),
            (x2, y2),
            title_color,
            3
        )


        # --------------------------------------
        # Track label
        # --------------------------------------

        cv2.putText(
            evidence,
            f"PERSON | ID: {track_id}",
            (x1, max(y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            title_color,
            2
        )


        # --------------------------------------
        # Event title
        # --------------------------------------

        cv2.rectangle(
            evidence,
            (10, 10),
            (430, 60),
            (20, 20, 20),
            -1
        )


        cv2.putText(
            evidence,
            title,
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            title_color,
            2
        )


        # --------------------------------------
        # Camera
        # --------------------------------------

        cv2.putText(
            evidence,
            f"Camera: {self.camera_id}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )


        # --------------------------------------
        # Frame
        # --------------------------------------

        cv2.putText(
            evidence,
            f"Frame: {self.current_frame}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )


        if identity:
            person_name = identity.get("person_name", "Unknown")
            similarity = identity.get("face_similarity")
            identity_text = (
                f"Identity: {person_name} | Face: {similarity:.2f}"
                if similarity is not None
                else f"Identity: {person_name}"
            )
            cv2.putText(
                evidence,
                identity_text,
                (20, 210),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

        return evidence


    # ==========================================
    # LOITERING EVENT
    # ==========================================

    def create_loitering_event(
        self,
        track_id,
        duration,
        frame,
        bbox,
        identity=None
    ):

        event_id = (
            "LOITER_"
            +
            datetime.now().strftime(
                "%Y%m%d%H%M%S%f"
            )
        )


        timestamp = datetime.now().isoformat()


        evidence = (
            self.prepare_evidence_frame(
                frame=frame,
                bbox=bbox,
                track_id=track_id,
                title="LOITERING DETECTED",
                title_color=(0, 255, 255),
                identity=identity
            )
        )


        cv2.putText(
            evidence,
            f"Duration: {duration:.1f} seconds",
            (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )


        cv2.putText(
            evidence,
            "Response: LOG ONLY",
            (20, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )


        filename = (
            f"{event_id}.jpg"
        )


        evidence_path = os.path.join(
            self.event_folder,
            filename
        )


        cv2.imwrite(
            evidence_path,
            evidence
        )


        return {

            "event_id": event_id,

            "event_type": "LOITERING",

            "track_id": track_id,

            "person_name": (identity or {}).get("person_name", "Unknown"),

            "face_similarity": (identity or {}).get("face_similarity"),

            "object": "PERSON",

            "duration_seconds": duration,

            "camera_id": self.camera_id,

            "frame": self.current_frame,

            "timestamp": timestamp,

            "response": "LOG ONLY",

            "evidence": evidence_path
        }


    # ==========================================
    # EXIT EVENT
    # ==========================================

    def create_exit_event(self, track_id, frame, bbox, identity=None):
        event_id = "EXIT_" + datetime.now().strftime("%Y%m%d%H%M%S%f")
        timestamp = datetime.now().isoformat()

        evidence = self.prepare_evidence_frame(
            frame=frame,
            bbox=bbox,
            track_id=track_id,
            title="EXIT DETECTED",
            title_color=(255, 180, 0),
            identity=identity
        )

        # Draw the virtual fence on the saved evidence.
        cv2.line(
            evidence,
            (0, self.line_y),
            (evidence.shape[1], self.line_y),
            (0, 255, 255),
            3
        )
        cv2.putText(
            evidence,
            "Direction: EXIT",
            (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )
        cv2.putText(
            evidence,
            "Response: LOG ONLY",
            (20, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 180, 0),
            2
        )

        evidence_path = os.path.join(self.event_folder, f"{event_id}.jpg")
        saved = cv2.imwrite(evidence_path, evidence)
        if not saved:
            evidence_path = None

        return {
            "event_id": event_id,
            "event_type": "EXIT",
            "track_id": track_id,
            "person_name": (identity or {}).get("person_name", "Unknown"),
            "face_similarity": (identity or {}).get("face_similarity"),
            "object": "PERSON",
            "direction": "EXIT",
            "camera_id": self.camera_id,
            "frame": self.current_frame,
            "timestamp": timestamp,
            "response": "LOG ONLY",
            "evidence": evidence_path
        }


    # ==========================================
    # INTRUSION EVENT
    # ==========================================

    def create_intrusion_event(
        self,
        track_id,
        frame,
        bbox,
        identity=None
    ):

        event_id = (
            "INTRUSION_"
            +
            datetime.now().strftime(
                "%Y%m%d%H%M%S%f"
            )
        )


        timestamp = datetime.now().isoformat()


        evidence = (
            self.prepare_evidence_frame(
                frame=frame,
                bbox=bbox,
                track_id=track_id,
                title="INTRUSION CONFIRMED",
                title_color=(0, 0, 255),
                identity=identity
            )
        )


        # --------------------------------------
        # Virtual fence
        # --------------------------------------

        cv2.line(
            evidence,
            (0, self.line_y),
            (
                evidence.shape[1],
                self.line_y
            ),
            (0, 255, 255),
            3
        )


        cv2.putText(
            evidence,
            "Direction: ENTRY",
            (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )


        cv2.putText(
            evidence,
            "Response: STRONG ALERT",
            (20, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2
        )


        filename = (
            f"{event_id}.jpg"
        )


        evidence_path = os.path.join(
            self.event_folder,
            filename
        )


        cv2.imwrite(
            evidence_path,
            evidence
        )


        return {

            "event_id": event_id,

            "event_type": "INTRUSION",

            "track_id": track_id,

            "person_name": (identity or {}).get("person_name", "Unknown"),

            "face_similarity": (identity or {}).get("face_similarity"),

            "object": "PERSON",

            "direction": "ENTRY",

            "camera_id": self.camera_id,

            "frame": self.current_frame,

            "timestamp": timestamp,

            "response": "STRONG ALERT",

            "evidence": evidence_path
        }