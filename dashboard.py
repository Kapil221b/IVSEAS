import streamlit as st
import sqlite3
import uuid
import time
import cv2
import numpy as np
from pathlib import Path

import json

from scripts.ai_engine import IBVAPAIEngine
from scripts.event_engine import IBVAPEventEngine
from scripts.database import (
    save_event_to_database,
    get_vehicle_registrations,
    get_vehicle_by_plate,
    add_vehicle_registration,
    update_vehicle_registration,
    delete_vehicle_registration,
    get_restricted_zones,
    get_restricted_zone,
    add_restricted_zone,
    update_restricted_zone,
    delete_restricted_zone,
    update_event_review_status,
    get_filtered_events,
)
from scripts.alert_engine import IBVAPAlertEngine
from anpr.anpr_engine import IBVAPANPREngine
from scripts.face_recognition_engine import IBVAPFaceRecognitionEngine
from scripts.vehicle_mismatch_detector import normalize_plate_number, is_valid_plate_syntax
from scripts.restricted_zone_monitor import RestrictedZone


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATABASE = PROJECT_ROOT / "ibvap.db"

VIDEO_PATH = (
    PROJECT_ROOT
    / "videos"
    / "test_video2.mp4"
)

EVENT_FOLDER = PROJECT_ROOT / "events"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="IBVAP",
    page_icon="🛡️",
    layout="wide"
)


# ============================================================
# LOAD AI ENGINE
# ============================================================

@st.cache_resource
def load_ai_engine():

    return IBVAPAIEngine()


@st.cache_resource
def load_anpr_engine():

    return IBVAPANPREngine()


@st.cache_resource
def load_face_engine():

    return IBVAPFaceRecognitionEngine(
        database_path=str(PROJECT_ROOT / "models" / "face_database.npz"),
        similarity_threshold=0.45
    )


ai_engine = load_ai_engine()

anpr_engine = load_anpr_engine()

face_engine = load_face_engine()

alert_engine = IBVAPAlertEngine()


# ============================================================
# DATABASE FUNCTIONS
# ============================================================

def get_connection():

    return sqlite3.connect(DATABASE)


def get_event_count(event_type=None):

    connection = get_connection()

    cursor = connection.cursor()

    if event_type is None:

        cursor.execute("""
            SELECT COUNT(*)
            FROM events
        """)

    else:

        cursor.execute("""
            SELECT COUNT(*)
            FROM events
            WHERE event_type = ?
        """, (event_type,))

    count = cursor.fetchone()[0]

    connection.close()

    return count


def get_recent_events(limit=10):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            event_id,
            event_type,
            track_id,
            object_type,
            camera_id,
            timestamp,
            response,
            person_name,
            face_similarity
        FROM events
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))

    events = cursor.fetchall()

    connection.close()

    return events


def get_event_details(event_id):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            event_id,
            event_type,
            track_id,
            object_type,
            direction,
            duration_seconds,
            camera_id,
            frame,
            timestamp,
            response,
            evidence_path,
            person_name,
            face_similarity,
            zone_id,
            zone_name,
            plate_number,
            authorization_status,
            review_status,
            metadata
        FROM events
        WHERE event_id = ?
    """, (event_id,))

    event = cursor.fetchone()

    connection.close()

    return event


def get_incident_timeline():
    """Retrieve all events, including session IDs, for the timeline."""
    connection = get_connection()
    cursor = connection.cursor()
    cursor.execute("""
        SELECT
            event_id, event_type, track_id, object_type, direction,
            timestamp, camera_id, person_name, face_similarity,
            response, session_id
        FROM events
        ORDER BY timestamp ASC, id ASC
    """)
    rows = cursor.fetchall()
    connection.close()
    return rows


# ============================================================
# HEADER
# ============================================================

st.title("🛡️ IBVAP")

st.subheader(
    "Intelligent Border Video Analytics Platform"
)

st.caption(
    "AI-powered video surveillance with detection, tracking, "
    "event analysis and ANPR"
)

st.divider()


# ============================================================
# TOP METRICS
# ============================================================

col1, col2, col3, col4, col5, col6 = st.columns(6)

person_metric = col1.empty()

vehicle_metric = col2.empty()

intrusion_count = get_event_count("INTRUSION")

loitering_count = get_event_count("LOITERING")

zone_breach_count = get_event_count("RESTRICTED_ZONE_ENTRY")

mismatch_count = get_event_count("VEHICLE_OWNER_MISMATCH")

col3.metric(
    "🚨 Intrusions",
    intrusion_count
)

col4.metric(
    "◉ Loitering",
    loitering_count
)

col5.metric(
    "⛔ Zone Breaches",
    zone_breach_count
)

col6.metric(
    "🚗⚠️ Mismatches",
    mismatch_count
)


# ============================================================
# MAIN LAYOUT
# ============================================================

video_column, event_column = st.columns(
    [2, 1]
)


# ============================================================
# CAMERA FEED
# ============================================================

with video_column:

    st.subheader("📹 Camera Feed")

    video_placeholder = st.empty()

    fps_placeholder = st.empty()

    status_placeholder = st.empty()

    input_source = st.radio(
        "Video source",
        options=["Prerecorded video", "Live camera"],
        horizontal=True,
        key="ibvap_input_source",
    )

    camera_index = 0
    live_duration_seconds = 120
    if input_source == "Live camera":
        camera_index = st.number_input(
            "Camera index (usually 0 for the built-in webcam)",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
            key="ibvap_camera_index",
        )
        live_duration_seconds = st.number_input(
            "Live test duration (seconds)",
            min_value=10,
            max_value=600,
            value=120,
            step=10,
            key="ibvap_live_duration",
            help="The live analysis stops automatically after this duration.",
        )

    start_button = st.button(
        "▶ Start Analysis",
        type="primary"
    )


# ============================================================
# EVENT / ANPR PANEL
# ============================================================

with event_column:

    st.subheader("📋 Surveillance Events")

    event_placeholder = st.empty()

    st.divider()

    st.subheader("🔎 ANPR")

    anpr_placeholder = st.empty()


# ============================================================
# DISPLAY EVENTS
# ============================================================

def display_events():

    events = get_recent_events(10)

    with event_placeholder.container():

        if not events:

            st.info(
                "No events recorded."
            )

            return

        for event in events:

            event_id = event[0]

            event_type = event[1]

            track_id = event[2]

            camera_id = event[4]

            timestamp = event[5]
            person_name = event[7] or "Unknown"
            face_similarity = event[8]

            identity_text = (
                f" | {person_name}"
                + (f" (face {face_similarity:.2f})" if face_similarity is not None else "")
            )

            if event_type == "INTRUSION":

                st.error(
                    f"🚨 **{event_type}**\n\n"
                    f"{event_id} | Track {track_id}{identity_text}"
                )

            elif event_type == "RESTRICTED_ZONE_ENTRY":

                st.error(
                    f"⛔ **RESTRICTED ZONE ENTRY**\n\n"
                    f"{event_id} | Track {track_id}{identity_text}"
                )

            elif event_type == "VEHICLE_OWNER_MISMATCH":

                st.error(
                    f"🚗⚠️ **DRIVER-OWNER MISMATCH**\n\n"
                    f"{event_id} | Track {track_id}{identity_text}"
                )

            elif event_type == "LOITERING":

                st.warning(
                    f"◉ **{event_type}**\n\n"
                    f"{event_id} | Track {track_id}{identity_text}"
                )

            else:

                st.info(
                    f"{event_type}\n\n"
                    f"{event_id} | Track {track_id}{identity_text}"
                )

            st.caption(
                f"{camera_id} • {timestamp}"
            )


display_events()


# ============================================================
# INCIDENT TIMELINE (SESSION-AWARE)
# ============================================================

st.divider()
st.header("🕒 Incident Timeline")
st.caption(
    "Events are grouped by analysis session, camera, and ByteTrack ID. "
    "ByteTrack IDs are temporary and do not identify a person permanently."
)

timeline_events = get_incident_timeline()
if not timeline_events:
    st.info("No events available for the incident timeline.")
else:
    incidents = {}
    for row in timeline_events:
        (event_id, event_type, track_id, object_type, direction,
         timestamp, camera_id, person_name, face_similarity,
         response, session_id) = row

        if track_id is None:
            continue

        # Legacy rows cannot be split into their original sessions.
        session_label = session_id or "LEGACY"
        incident_key = (session_label, camera_id or "CAM_UNKNOWN", track_id)
        incidents.setdefault(incident_key, []).append({
            "event_id": event_id,
            "event_type": event_type,
            "timestamp": timestamp or "",
            "person_name": person_name or "Unknown",
            "face_similarity": face_similarity,
            "direction": direction,
            "response": response,
        })

    sorted_incidents = sorted(
        incidents.items(),
        key=lambda item: max(e["timestamp"] for e in item[1]),
        reverse=True,
    )

    for (session_label, camera_id, track_id), events_for_track in sorted_incidents:
        events_for_track.sort(key=lambda e: e["timestamp"])
        latest_identity = next(
            (e["person_name"] for e in reversed(events_for_track)
             if e["person_name"] != "Unknown"),
            "Unknown",
        )
        with st.expander(
            f"📹 {camera_id} | {session_label} | Track {track_id} | "
            f"{latest_identity} | {len(events_for_track)} event(s)",
            expanded=False,
        ):
            for event in events_for_track:
                event_type = event["event_type"]
                label = {
                    "INTRUSION": "🚨 INTRUSION",
                    "LOITERING": "◉ LOITERING",
                    "EXIT": "↗ EXIT",
                    "RESTRICTED_ZONE_ENTRY": "⛔ RESTRICTED ZONE ENTRY",
                    "VEHICLE_OWNER_MISMATCH": "🚗⚠️ DRIVER-OWNER MISMATCH",
                }.get(event_type, event_type)
                if event_type in ("INTRUSION", "RESTRICTED_ZONE_ENTRY", "VEHICLE_OWNER_MISMATCH"):
                    st.error(f"{label} — {event['timestamp']}")
                elif event_type == "LOITERING":
                    st.warning(f"{label} — {event['timestamp']}")
                elif event_type == "EXIT":
                    st.info(f"{label} — {event['timestamp']}")
                else:
                    st.write(f"{label} — {event['timestamp']}")

                identity_text = event["person_name"]
                if event["face_similarity"] is not None:
                    identity_text += f" (face {event['face_similarity']:.2f})"
                st.caption(
                    f"Event: {event['event_id']} | Identity: {identity_text} | "
                    f"Direction: {event['direction'] or 'N/A'} | "
                    f"Response: {event['response'] or 'N/A'}"
                )


# ============================================================
# DISPLAY ANPR
# ============================================================

def display_anpr_results(anpr_results):

    with anpr_placeholder.container():

        if not anpr_results:

            st.info(
                "No plate observations in current frame."
            )

            return

        for result in anpr_results:

            track_id = result["track_id"]

            vehicle_type = result["vehicle_type"]

            raw_ocr = result["raw_ocr"]

            validated_plate = result["validated_plate"]

            stable_plate = result["stable_plate"]

            plate_confidence = result["plate_confidence"]

            ocr_confidence = result["ocr_confidence"]

            # ------------------------------------------------
            # Determine display state
            # ------------------------------------------------

            if stable_plate:

                displayed_plate = stable_plate

                st.success(
                    f"🚗 **Vehicle {track_id} — "
                    f"{vehicle_type}**\n\n"
                    f"**Plate:** {displayed_plate}\n\n"
                    f"Status: **STABLE**"
                )

            elif validated_plate:

                displayed_plate = validated_plate

                st.info(
                    f"🚗 **Vehicle {track_id} — "
                    f"{vehicle_type}**\n\n"
                    f"**Plate:** {displayed_plate}\n\n"
                    f"Status: Validation passed"
                )

            else:

                displayed_plate = "UNREAD"

                st.warning(
                    f"🚗 **Vehicle {track_id} — "
                    f"{vehicle_type}**\n\n"
                    f"**Plate:** {displayed_plate}\n\n"
                    f"OCR observation: `{raw_ocr}`"
                )

            st.caption(
                f"Plate detection: "
                f"{plate_confidence:.2f} | "
                f"OCR confidence: "
                f"{ocr_confidence:.2f}"
            )


# ============================================================
# START AI ANALYSIS
# ============================================================

if start_button:

    # A unique ID separates this run from all previous analysis sessions.
    session_id = f"SESSION_{uuid.uuid4().hex[:12].upper()}"
    st.caption(f"Analysis session: {session_id}")

    status_placeholder.success(
        "IBVAP AI analysis is running..."
    )

    # --------------------------------------------------------
    # EVENT ENGINE
    # --------------------------------------------------------

    event_engine = IBVAPEventEngine(

        line_y=350,

        confirm_frames=3,

        loitering_seconds=10,

        camera_id="CAM_01",

        event_folder=EVENT_FOLDER
    )


    # --------------------------------------------------------
    # OPEN SELECTED VIDEO SOURCE
    # --------------------------------------------------------

    is_live_camera = input_source == "Live camera"

    if is_live_camera:
        cap = cv2.VideoCapture(int(camera_index))
        source_label = f"Live camera (index {int(camera_index)})"
    else:
        cap = cv2.VideoCapture(str(VIDEO_PATH))
        source_label = VIDEO_PATH.name

    if not cap.isOpened():
        cap.release()
        if is_live_camera:
            st.error(
                f"Could not open camera index {int(camera_index)}. "
                "Check camera permissions, close other apps using the camera, "
                "or try camera index 1."
            )
        else:
            st.error(f"Could not open video:\n{VIDEO_PATH}")
        st.stop()

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    if is_live_camera:
        # A live camera has no known final frame count. This FPS value is
        # only a timing estimate; it may not equal actual processing speed.
        total_frames = 0
        st.info(
            f"Processing {source_label}. The feed runs until the camera "
            "stops returning frames or the analysis is interrupted."
        )
    else:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        st.info(
            f"Processing `{source_label}` | {fps:.0f} FPS | "
            f"{total_frames} frames"
        )


    # --------------------------------------------------------
    # ANPR FRAME INTERVAL
    # --------------------------------------------------------
    #
    # YOLO runs every frame.
    #
    # ANPR runs every 3rd frame.
    #
    # This reduces the computational load while still
    # providing many observations for temporal aggregation.
    # --------------------------------------------------------

    ANPR_FRAME_INTERVAL = 10

    # Face recognition runs periodically to reduce CPU load.
    FACE_RECOGNITION_INTERVAL = 10
    MIN_FACE_SIZE = 30
    identity_cache = {}
    recognized_people = set()
    face_detections = 0

    frame_number = 0
    fps_start_time = time.perf_counter()
    fps_frame_count = 0
    actual_fps = 0.0
    live_start_time = time.monotonic()

    latest_anpr_results = []


    # ========================================================
    # PROCESS VIDEO
    # ========================================================

    while True:

        if (
            is_live_camera
            and time.monotonic() - live_start_time >= live_duration_seconds
        ):
            break

        success, frame = cap.read()

        if not success:

            break
        height, width = frame.shape[:2]

        frame_number += 1
        fps_frame_count += 1
        elapsed = time.perf_counter() - fps_start_time

        if elapsed >= 2.0:
            actual_fps = fps_frame_count / elapsed
            fps_frame_count = 0
            fps_start_time = time.perf_counter()

        # ----------------------------------------------------
        # VIDEO TIME
        # ----------------------------------------------------

        video_time = (
            frame_number / fps
        )


        # ----------------------------------------------------
        # AI ENGINE
        # YOLO + BYTE TRACK
        # ----------------------------------------------------

        ai_output = (
            ai_engine.process_frame(
                frame
            )
        )

        # ----------------------------------------------------
        # FACE RECOGNITION
        # Reuse YOLO person boxes and ByteTrack IDs.
        # ----------------------------------------------------

        face_labels = {}

        for obj in ai_output["objects"]:
            if obj.get("class_name") != "person":
                continue

            track_id = obj.get("track_id")
            if track_id is None:
                continue

            cached = identity_cache.get(track_id)
            needs_check = (
                cached is None
                or frame_number - cached["frame"] >= FACE_RECOGNITION_INTERVAL
            )

            if needs_check:
                x1, y1, x2, y2 = obj["bbox"]
                height, width = frame.shape[:2]
                x1 = max(0, min(int(x1), width))
                x2 = max(0, min(int(x2), width))
                y1 = max(0, min(int(y1), height))
                y2 = max(0, min(int(y2), height))

                person_crop = frame[y1:y2, x1:x2]
                name = "Unknown"
                similarity = None

                if person_crop.size > 0:
                    faces = face_engine.app.get(person_crop)

                    if faces:
                        face = max(
                            faces,
                            key=lambda item: (
                                (item.bbox[2] - item.bbox[0])
                                * (item.bbox[3] - item.bbox[1])
                            )
                        )
                        face_width = face.bbox[2] - face.bbox[0]
                        face_height = face.bbox[3] - face.bbox[1]

                        if face_width >= MIN_FACE_SIZE and face_height >= MIN_FACE_SIZE:
                            face_detections += 1
                            embedding = np.asarray(face.embedding, dtype=np.float32)
                            norm = np.linalg.norm(embedding)

                            if norm > 0 and face_engine.known_faces:
                                embedding = embedding / norm
                                scores = {
                                    person_name: max(
                                        float(np.dot(embedding, reference))
                                        for reference in references
                                    )
                                    for person_name, references in face_engine.known_faces.items()
                                    if references
                                }

                                if scores:
                                    best_name = max(scores, key=scores.get)
                                    best_score = scores[best_name]
                                    similarity = best_score

                                    if best_score >= face_engine.similarity_threshold:
                                        name = best_name

                identity_cache[track_id] = {
                    "name": name,
                    "similarity": similarity,
                    "frame": frame_number
                }

            cached = identity_cache[track_id]
            face_labels[track_id] = cached

            if cached["name"] != "Unknown":
                recognized_people.add(track_id)

        # ----------------------------------------------------
        # ANPR
        # ----------------------------------------------------

        if (
            frame_number % ANPR_FRAME_INTERVAL
            == 0
        ):

            latest_anpr_results = (
                anpr_engine.process_frame(

                    frame,

                    ai_output["objects"]
                )
            )

            display_anpr_results(
                latest_anpr_results
            )


        # ----------------------------------------------------
        # EVENT ENGINE (Includes Zone & Mismatch Monitoring)
        # ----------------------------------------------------

        # Pass the latest face-recognition results into the event engine.
        current_identities = {
            track_id: {
                "name": details.get("name", "Unknown"),
                "similarity": details.get("similarity")
            }
            for track_id, details in identity_cache.items()
        }

        events = event_engine.process(

            objects=ai_output["objects"],

            frame=frame,

            video_time=video_time,

            is_night=True,

            identities=current_identities,

            anpr_results=latest_anpr_results,

            session_id=session_id,
        )


        # ----------------------------------------------------
        # SAVE EVENTS
        # ----------------------------------------------------

        if events:

            for event in events:

                event_id = (
                    save_event_to_database(
                        event,
                        session_id=session_id
                    )
                )


                # Generate response

                alert_result = (
                    alert_engine.handle_event(
                        event,
                        event_id
                    )
                )


                # --------------------------------------------
                # SECURITY ALERT
                # --------------------------------------------

                if alert_result["alert"]:

                    event_name = event.get("person_name", "Unknown")
                    st.error(
                        f"🚨 SECURITY ALERT\n\n"
                        f"**{alert_result['message']}**\n\n"
                        f"Person: **{event_name}** | Track: **{event.get('track_id')}**"
                    )


                # --------------------------------------------
                # LOITERING
                # --------------------------------------------

                elif (
                    event["event_type"]
                    == "LOITERING"
                ):

                    st.warning(
                        f"◉ LOITERING EVENT\n\n"
                        f"**{event_id}** | "
                        f"LOG ONLY"
                    )


                print(
                    f"IBVAP EVENT: "
                    f"{event_id} | "
                    f"{event['event_type']}"
                )


        # ----------------------------------------------------
        # OBJECT COUNTS
        # ----------------------------------------------------

        person_count = (
            ai_output["person_count"]
        )

        vehicle_count = (
            ai_output["vehicle_count"]
        )


        person_metric.metric(
            "👤 Persons",
            person_count
        )

        vehicle_metric.metric(
            "🚗 Vehicles",
            vehicle_count
        )


        # ----------------------------------------------------
        # DRAW VIRTUAL FENCE
        # ----------------------------------------------------

        # Draw detection boxes without Ultralytics' default text labels.
        # This prevents duplicate/overlapping labels when adding face identity.
        annotated_frame = frame.copy()

        # Draw configured restricted zones
        if hasattr(event_engine, "zone_monitor") and event_engine.zone_monitor:
            annotated_frame = event_engine.zone_monitor.draw_zones_on_frame(annotated_frame)

        for obj in ai_output["objects"]:
            x1, y1, x2, y2 = obj["bbox"]
            class_name = obj.get("class_name", "object")
            track_id = obj.get("track_id")

            if class_name == "person" and track_id in face_labels:
                identity = face_labels[track_id]
                name = identity["name"]
                similarity = identity["similarity"]

                if similarity is not None:
                    label = f"ID {track_id} | {name} | Face {similarity:.2f}"
                else:
                    label = f"ID {track_id} | {name}"
            elif track_id is not None:
                label = f"ID {track_id} | {class_name}"
            else:
                label = class_name

            # Use distinct colors for recognized people, unknown people, and other objects.
            if class_name == "person":
                identity = face_labels.get(track_id, {})
                box_color = (255, 255, 0) if identity.get("name") not in (None, "Unknown") else (0, 165, 255)
            else:
                box_color = (255, 0, 0)

            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 2)

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.62
            thickness = 2
            (text_width, text_height), baseline = cv2.getTextSize(
                label, font, font_scale, thickness
            )

            # Prefer placing the label just above its box; otherwise put it inside.
            label_top = y1 - text_height - baseline - 8
            if label_top >= 0:
                text_y = y1 - 6
                background_top = label_top
            else:
                background_top = min(y1 + 2, max(0, annotated_frame.shape[0] - text_height - baseline - 8))
                text_y = background_top + text_height + 4

            background_bottom = min(
                annotated_frame.shape[0],
                max(background_top + text_height + baseline + 8, text_y + baseline + 4)
            )
            background_right = min(
                annotated_frame.shape[1],
                max(0, x1) + text_width + 10
            )

            cv2.rectangle(
                annotated_frame,
                (max(0, x1), max(0, background_top)),
                (background_right, background_bottom),
                box_color,
                -1
            )
            cv2.putText(
                annotated_frame,
                label,
                (max(0, x1) + 5, text_y),
                font,
                font_scale,
                (0, 0, 0),
                thickness,
                cv2.LINE_AA
            )


        cv2.line(

            annotated_frame,

            (0, 350),

            (
                annotated_frame.shape[1],
                350
            ),

            (0, 255, 255),

            3
        )

        # ----------------------------------------------------
        # DRAW ANPR
        # ----------------------------------------------------

        for result in latest_anpr_results:

            x1, y1, x2, y2 = (
                result["plate_bbox"]
            )


            # Plate bounding box

            cv2.rectangle(

                annotated_frame,

                (x1, y1),

                (x2, y2),

                (0, 255, 0),

                3
            )


            track_id = (
                result["track_id"]
            )


            # -----------------------------------------------
            # Choose displayed plate
            # -----------------------------------------------

            if result["stable_plate"]:

                plate_text = (
                    result["stable_plate"]
                )

            elif result["validated_plate"]:

                plate_text = (
                    result["validated_plate"]
                )

            else:

                plate_text = "UNREAD"


            # -----------------------------------------------
            # Draw label
            # -----------------------------------------------

            label = (
                f"ID {track_id} | "
                f"PLATE: {plate_text}"
            )


            cv2.putText(

                annotated_frame,

                label,

                (
                    x1,
                    max(y1 - 10, 30)
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (0, 255, 0),

                2
            )


        # ----------------------------------------------------
        # DISPLAY VIDEO
        # ----------------------------------------------------
        cv2.putText(
            annotated_frame,
            f"Resolution: {width}x{height}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )
        video_placeholder.image(

            annotated_frame,

            channels="BGR",

            use_container_width=True
        )
        # ----------------------------------------------------
        # FPS INFORMATION
        # ----------------------------------------------------

        if is_live_camera:
            fps_placeholder.caption(
                f"Processing FPS: {actual_fps:.1f} | "
                f"Frame: {frame_number}"
            )
        else:
            fps_placeholder.caption(
                f"Source FPS: {fps:.1f} | "
                f"Frame: {frame_number}/{total_frames}"
            )

    # ========================================================
    # CLEANUP
    # ========================================================

    cap.release()


    if is_live_camera:
        status_placeholder.info(
            f"Live camera analysis stopped after {frame_number} frames."
        )
    else:
        status_placeholder.success("✅ Video analysis completed.")

    st.caption(
        f"Face recognition: {len(recognized_people)} recognized track(s) | "
        f"{face_detections} usable face detection(s) | "
        f"Threshold: {face_engine.similarity_threshold:.2f}"
    )

    display_events()


# ============================================================
# EXTENDED MANAGEMENT & EVENT REVIEW TABS
# ============================================================

st.divider()

dash_tab1, dash_tab2, dash_tab3, dash_tab4 = st.tabs([
    "📸 Event Evidence & Investigation Review",
    "🚧 Restricted Zones Manager",
    "🚗 Vehicle-Owner Registry",
    "📊 Event Summary & System Status",
])


# ============================================================
# TAB 1: EVENT EVIDENCE & INVESTIGATION REVIEW
# ============================================================

with dash_tab1:
    st.subheader("📸 Surveillance Events & Evidence Review")
    st.caption(
        "Search, filter, and inspect evidence records. Review and verify detections, "
        "including restricted zone breaches and vehicle-owner mismatches."
    )

    # ---------------- Filter Controls ----------------
    f_col1, f_col2, f_col3, f_col4 = st.columns(4)

    with f_col1:
        selected_event_type = st.selectbox(
            "Filter by Event Type",
            options=[
                "ALL",
                "RESTRICTED_ZONE_ENTRY",
                "VEHICLE_OWNER_MISMATCH",
                "INTRUSION",
                "LOITERING",
                "EXIT",
            ],
            index=0,
            key="filter_event_type",
        )

    with f_col2:
        selected_review_status = st.selectbox(
            "Filter by Review Status",
            options=["ALL", "UNREVIEWED", "VERIFIED", "FALSE_ALARM", "RESOLVED"],
            index=0,
            key="filter_review_status",
        )

    with f_col3:
        plate_search = st.text_input(
            "Filter by Registration Plate",
            value="",
            placeholder="e.g. MH12DE1433",
            key="filter_plate_search",
        )

    with f_col4:
        all_zones = get_restricted_zones()
        zone_options = ["ALL"] + [z["zone_id"] for z in all_zones]
        selected_zone_filter = st.selectbox(
            "Filter by Restricted Zone",
            options=zone_options,
            index=0,
            key="filter_zone_select",
        )

    f_sub1, f_sub2, f_sub3 = st.columns([2, 2, 2])
    with f_sub1:
        date_from = st.text_input("From Timestamp / Date", value="", placeholder="YYYY-MM-DD", key="filter_date_from")
    with f_sub2:
        date_to = st.text_input("To Timestamp / Date", value="", placeholder="YYYY-MM-DD", key="filter_date_to")
    with f_sub3:
        event_limit = st.slider("Record Limit", min_value=10, max_value=200, value=50, step=10, key="filter_event_limit")

    # Fetch filtered events from database
    filtered_events = get_filtered_events(
        event_type=selected_event_type if selected_event_type != "ALL" else None,
        date_from=date_from if date_from.strip() else None,
        date_to=date_to if date_to.strip() else None,
        plate_number=plate_search.strip() if plate_search.strip() else None,
        zone_id=selected_zone_filter if selected_zone_filter != "ALL" else None,
        review_status=selected_review_status if selected_review_status != "ALL" else None,
        limit=event_limit,
    )

    if not filtered_events:
        st.info("No surveillance events match the selected filter criteria.")
    else:
        st.write(f"Displaying **{len(filtered_events)}** matching event record(s):")

        # Format selectbox options
        def format_event_option(ev):
            eid = ev["event_id"]
            etype = ev["event_type"]
            etime = (ev["timestamp"] or "")[:19]
            ename = ev.get("person_name") or "Unknown"
            estat = ev.get("review_status") or "UNREVIEWED"
            eplate = f" | {ev['plate_number']}" if ev.get("plate_number") else ""
            ezone = f" | Zone: {ev['zone_name']}" if ev.get("zone_name") else ""
            return f"{eid} — {etype}{eplate}{ezone} — {ename} — {etime} [{estat}]"

        event_map = {ev["event_id"]: ev for ev in filtered_events}
        selected_event_id = st.selectbox(
            "Select an event for detailed inspection:",
            options=list(event_map.keys()),
            format_func=lambda eid: format_event_option(event_map[eid]),
            key="inspection_selected_event",
        )

        event_details = get_event_details(selected_event_id)

        if event_details:
            (
                ev_id, ev_type, ev_track, ev_obj, ev_dir, ev_dur,
                ev_cam, ev_frame, ev_time, ev_resp, ev_evidence,
                ev_pname, ev_fsim, ev_zid, ev_zname, ev_plate,
                ev_auth, ev_rstatus, ev_meta
            ) = event_details

            col_evidence, col_info = st.columns([1.2, 1])

            with col_evidence:
                st.markdown("#### 🖼️ Evidence Frame")
                if ev_evidence and Path(ev_evidence).exists():
                    st.image(
                        str(Path(ev_evidence)),
                        caption=f"Evidence Capture: {ev_id} ({ev_type})",
                        use_container_width=True,
                    )
                else:
                    st.warning("Evidence image file not found or not yet generated.")

            with col_info:
                st.markdown("#### 📋 Event Details")

                # Review Status Banner
                status_color = {
                    "UNREVIEWED": "🟡 UNREVIEWED",
                    "VERIFIED": "🟢 VERIFIED INCIDENT",
                    "FALSE_ALARM": "⚪ FALSE ALARM",
                    "RESOLVED": "🔵 RESOLVED",
                }.get(ev_rstatus or "UNREVIEWED", ev_rstatus)

                st.markdown(f"**Review Status:** `{status_color}`")

                st.write(f"**Event ID:** `{ev_id}`")
                st.write(f"**Event Type:** `{ev_type}`")
                st.write(f"**Camera ID:** `{ev_cam}` | **Frame:** `{ev_frame}`")
                st.write(f"**Timestamp:** `{ev_time}`")
                st.write(f"**Object Type:** `{ev_obj}` | **Track ID:** `{ev_track}`")

                # Type-Specific Fields
                if ev_type == "RESTRICTED_ZONE_ENTRY":
                    st.divider()
                    st.markdown("##### 🚧 Zone Breach Information")
                    st.write(f"**Zone Name:** {ev_zname or 'N/A'} (`{ev_zid or 'N/A'}`)")
                    st.write(f"**Entrant Person:** {ev_pname or 'Unknown'}")
                    if ev_fsim is not None:
                        st.write(f"**Face Similarity:** {ev_fsim:.2f}")
                    if ev_auth == "UNAUTHORIZED":
                        st.error(f"**Authorization Outcome:** UNAUTHORIZED (Identified person is NOT authorized for this zone)")
                    elif ev_auth == "UNKNOWN":
                        st.warning(f"**Authorization Outcome:** UNKNOWN (Face unrecognized or unverified identity)")
                    else:
                        st.info(f"**Authorization Outcome:** {ev_auth}")

                elif ev_type == "VEHICLE_OWNER_MISMATCH":
                    st.divider()
                    st.markdown("##### 🚗 Driver-Owner Mismatch Information")
                    st.write(f"**Registration Plate:** `{ev_plate or 'UNKNOWN'}`")
                    meta_dict = {}
                    if ev_meta:
                        try:
                            meta_dict = json.loads(ev_meta) if isinstance(ev_meta, str) else ev_meta
                        except Exception:
                            meta_dict = {}
                    expected_owner = meta_dict.get("expected_owner", "Registered Owner")
                    st.success(f"**Registered Owner (Expected):** {expected_owner}")
                    st.error(f"**Detected Driver:** {ev_pname or 'Unknown'}")
                    if ev_fsim is not None:
                        st.write(f"**Driver Face Confidence:** {ev_fsim:.2f}")
                    if meta_dict.get("reason"):
                        st.caption(f"Reason: {meta_dict['reason']}")

                elif ev_type == "LOITERING" and ev_dur:
                    st.write(f"**Duration:** {ev_dur:.1f} seconds")

                elif ev_type in ("INTRUSION", "EXIT") and ev_dir:
                    st.write(f"**Direction:** {ev_dir}")

                st.write(f"**System Response:** `{ev_resp}`")

                # Interactive Review Status Updater
                st.divider()
                st.markdown("##### ✍️ Update Investigation Status")
                status_options = ["UNREVIEWED", "VERIFIED", "FALSE_ALARM", "RESOLVED"]
                curr_idx = status_options.index(ev_rstatus) if ev_rstatus in status_options else 0

                new_rev_status = st.selectbox(
                    "Set New Status:",
                    options=status_options,
                    index=curr_idx,
                    key=f"status_select_{ev_id}",
                )

                if st.button("💾 Save Review Status", key=f"btn_save_status_{ev_id}"):
                    update_event_review_status(ev_id, new_rev_status)
                    st.success(f"Status for event {ev_id} updated to {new_rev_status}.")
                    st.rerun()


# ============================================================
# TAB 2: RESTRICTED ZONES MANAGER
# ============================================================

with dash_tab2:
    st.subheader("🚧 Restricted Polygonal Zones Configuration")
    st.caption(
        "Define multi-point polygonal restricted areas using normalized coordinates ([0.0, 1.0]). "
        "Assign authorized enrolled personnel to each zone. Unauthorized and unknown entrants trigger security events."
    )

    z_col_left, z_col_right = st.columns([1.1, 1])

    # Left: List Existing Zones
    with z_col_left:
        st.markdown("#### 📑 Active Configured Zones")
        existing_zones = get_restricted_zones()

        if not existing_zones:
            st.info("No restricted zones defined yet. Use the form on the right to create your first zone.")
        else:
            for z in existing_zones:
                status_icon = "🟢" if z["is_enabled"] else "⚪"
                with st.expander(f"{status_icon} **{z['name']}** (`{z['zone_id']}`)", expanded=True):
                    st.write(f"**Camera:** `{z['camera_id']}`")
                    st.write(f"**Enabled:** `{'Yes' if z['is_enabled'] else 'No'}`")
                    st.write(f"**Alert on Unknown Identity:** `{'Yes' if z['alert_on_unknown'] else 'No'}`")

                    auth_names = z["authorized_identities"]
                    if auth_names:
                        st.write(f"**Authorized Personnel ({len(auth_names)}):** {', '.join(auth_names)}")
                    else:
                        st.warning("**Authorized Personnel:** Strictly None (All entrants trigger alerts)")

                    st.caption(f"Polygon Vertices ({len(z['polygon'])} points): {z['polygon']}")

                    btn_c1, btn_c2 = st.columns(2)
                    with btn_c1:
                        new_toggle = not z["is_enabled"]
                        toggle_lbl = "Disable Zone" if z["is_enabled"] else "Enable Zone"
                        if st.button(toggle_lbl, key=f"toggle_{z['zone_id']}"):
                            update_restricted_zone(z["zone_id"], is_enabled=new_toggle)
                            st.success(f"Zone '{z['name']}' {'enabled' if new_toggle else 'disabled'}.")
                            st.rerun()

                    with btn_c2:
                        if st.button(f"🗑️ Delete Zone", key=f"del_{z['zone_id']}"):
                            delete_restricted_zone(z["zone_id"])
                            st.success(f"Zone '{z['name']}' deleted.")
                            st.rerun()

    # Right: Add New Zone
    with z_col_right:
        st.markdown("#### ➕ Create New Restricted Zone")

        # Preset Templates for quick setup
        preset_choice = st.selectbox(
            "Quick-Start Preset Template:",
            options=[
                "Custom Coordinates",
                "Center Secure Zone (0.3 - 0.7)",
                "Entrance / Gate Area (Bottom)",
                "Left Boundary Zone",
                "Right Boundary Zone",
            ],
            key="preset_zone_template",
        )

        preset_coords_map = {
            "Custom Coordinates": "[[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]",
            "Center Secure Zone (0.3 - 0.7)": "[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]]",
            "Entrance / Gate Area (Bottom)": "[[0.1, 0.6], [0.9, 0.6], [0.9, 0.95], [0.1, 0.95]]",
            "Left Boundary Zone": "[[0.05, 0.2], [0.4, 0.2], [0.4, 0.8], [0.05, 0.8]]",
            "Right Boundary Zone": "[[0.6, 0.2], [0.95, 0.2], [0.95, 0.8], [0.6, 0.8]]",
        }

        default_coords = preset_coords_map.get(preset_choice, "[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]]")

        new_zid = st.text_input("Zone ID (Unique alphanumeric)", value="ZONE_01", key="new_zone_id")
        new_zname = st.text_input("Zone Name", value="Restricted Perimeter Zone", key="new_zone_name")

        poly_text = st.text_area(
            "Normalized Polygon Coordinates JSON (x, y in [0.0, 1.0])",
            value=default_coords,
            help="JSON array of at least 3 points [x, y] with coordinates normalized from 0.0 to 1.0",
            key="new_zone_poly",
        )

        # Enrolled identities list from face engine
        enrolled_faces = list(face_engine.list_enrolled().keys())
        assigned_auth = st.multiselect(
            "Authorized Person Identities:",
            options=enrolled_faces,
            default=[enrolled_faces[0]] if enrolled_faces else [],
            help="Select one or more enrolled identities permitted to access this zone.",
            key="new_zone_auth",
        )

        extra_auth = st.text_input(
            "Additional Authorized Name (Optional):",
            value="",
            placeholder="Type extra name if not yet enrolled",
            key="new_zone_extra_auth",
        )

        alert_unknown = st.checkbox("Alert on Unknown / Unverified Entrants", value=True, key="new_zone_alert_unknown")
        zone_enabled = st.checkbox("Enable Zone Immediately", value=True, key="new_zone_is_enabled")

        if st.button("💾 Save Restricted Zone", type="primary", key="btn_save_new_zone"):
            # Parse and validate polygon
            try:
                raw_pts = json.loads(poly_text)
                validated_poly = RestrictedZone._validate_and_normalize_polygon(raw_pts)
            except Exception as e:
                st.error(f"Invalid polygon geometry: {e}")
                validated_poly = None

            if validated_poly and new_zid.strip() and new_zname.strip():
                final_auth = list(assigned_auth)
                if extra_auth.strip() and extra_auth.strip() not in final_auth:
                    final_auth.append(extra_auth.strip())

                res = add_restricted_zone(
                    zone_id=new_zid.strip(),
                    name=new_zname.strip(),
                    polygon=validated_poly,
                    authorized_identities=final_auth,
                    camera_id="CAM_01",
                    alert_on_unknown=alert_unknown,
                    is_enabled=zone_enabled,
                )
                if res["success"]:
                    st.success(f"Restricted zone '{new_zname}' created successfully!")
                    st.rerun()
                else:
                    st.error(res["error"])


# ============================================================
# TAB 3: VEHICLE-OWNER REGISTRY
# ============================================================

with dash_tab3:
    st.subheader("🚗 Registered Vehicle & Owner Registry")
    st.caption(
        "Map recognized license plates to registered owner identities enrolled in the face database. "
        "The system evaluates driver candidates and generates security alerts when a mismatch is detected."
    )

    reg_col_left, reg_col_right = st.columns([1.1, 1])

    # Left: List Registered Vehicles
    with reg_col_left:
        st.markdown("#### 📑 Registered Vehicles")
        reg_vehicles = get_vehicle_registrations()

        if not reg_vehicles:
            st.info("No vehicles registered yet. Register a vehicle using the form on the right.")
        else:
            for v in reg_vehicles:
                with st.expander(f"🚗 **{v['plate_number']}** — Owner: **{v['owner_name']}**", expanded=True):
                    st.write(f"**Vehicle Model:** {v['vehicle_model'] or 'Not specified'}")
                    st.write(f"**Owner ID:** `{v['owner_id'] or 'N/A'}`")
                    if v.get("notes"):
                        st.caption(f"Notes: {v['notes']}")
                    st.caption(f"Registered on: {v['created_at'][:19]}")

                    if st.button("🗑️ Delete Registration", key=f"del_veh_{v['id']}"):
                        delete_vehicle_registration(v["id"])
                        st.success(f"Vehicle {v['plate_number']} removed from registry.")
                        st.rerun()

    # Right: Add / Update Vehicle Registration
    with reg_col_right:
        st.markdown("#### ➕ Register Vehicle")

        input_plate = st.text_input(
            "Registration Plate Number:",
            value="MH12DE1433",
            placeholder="e.g. MH12DE1433 or DL01AB1234",
            key="input_reg_plate",
        )

        norm_preview = normalize_plate_number(input_plate)
        if norm_preview:
            is_valid_fmt = is_valid_plate_syntax(norm_preview)
            if is_valid_fmt:
                st.caption(f"Normalized plate: `{norm_preview}` (Format Valid ✅)")
            else:
                st.caption(f"Normalized plate: `{norm_preview}` (⚠️ Non-standard format)")

        # Owner selection from enrolled faces
        enrolled_faces = list(face_engine.list_enrolled().keys())
        owner_options = enrolled_faces + ["Custom / Enter manually"]

        owner_choice = st.selectbox(
            "Expected Registered Owner:",
            options=owner_options,
            index=0 if enrolled_faces else len(owner_options) - 1,
            key="input_reg_owner_choice",
        )

        if owner_choice == "Custom / Enter manually":
            final_owner_name = st.text_input("Enter Owner Name:", value="", key="input_reg_custom_owner")
        else:
            final_owner_name = owner_choice

        owner_emp_id = st.text_input("Owner Identifier / Employee ID (Optional):", value="EMP_001", key="input_reg_owner_id")
        veh_model = st.text_input("Vehicle Model / Make (Optional):", value="Sedan", key="input_reg_model")
        veh_notes = st.text_area("Registration Notes (Optional):", value="Authorized for secure parking access", key="input_reg_notes")

        if st.button("💾 Register Vehicle", type="primary", key="btn_save_vehicle"):
            if not norm_preview:
                st.error("Please enter a valid registration plate number.")
            elif not final_owner_name.strip():
                st.error("Please select or enter the registered owner's name.")
            else:
                res = add_vehicle_registration(
                    plate_number=norm_preview,
                    owner_name=final_owner_name.strip(),
                    owner_id=owner_emp_id.strip() if owner_emp_id.strip() else None,
                    vehicle_model=veh_model.strip() if veh_model.strip() else None,
                    notes=veh_notes.strip() if veh_notes.strip() else None,
                )
                if res["success"]:
                    st.success(f"Vehicle '{norm_preview}' registered to owner '{final_owner_name}' successfully!")
                    st.rerun()
                else:
                    st.error(res["error"])


# ============================================================
# TAB 4: EVENT SUMMARY & SYSTEM STATUS
# ============================================================

with dash_tab4:
    st.subheader("📊 Surveillance Metrics Summary")

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Total Events", get_event_count())
    s2.metric("Intrusions", get_event_count("INTRUSION"))
    s3.metric("Loitering", get_event_count("LOITERING"))
    s4.metric("Zone Breaches", get_event_count("RESTRICTED_ZONE_ENTRY"))
    s5.metric("Driver Mismatches", get_event_count("VEHICLE_OWNER_MISMATCH"))

    st.divider()
    st.subheader("⚙️ System Engine Status")

    stat1, stat2, stat3, stat4, stat5, stat6, stat7 = st.columns(7)

    stat1.success("YOLO: Ready")
    stat2.success("ByteTrack: Ready")
    stat3.success("ANPR: Ready")
    stat4.success("Face Engine: Ready")

    if DATABASE.exists():
        stat5.success("Database: Online")
    else:
        stat5.error("Database: Offline")

    stat6.success("Zone Monitor: Ready")
    stat7.success("Mismatch Engine: Ready")