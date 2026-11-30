import sqlite3
from pathlib import Path

# ==========================================
# DATABASE PATH
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE = PROJECT_ROOT / "ibvap.db"


# ==========================================
# CONNECTION
# ==========================================

def get_connection():
    return sqlite3.connect(DATABASE)


# ==========================================
# INITIALIZE / MIGRATE DATABASE
# ==========================================

def initialize_database():
    """Create the events table, add new feature tables, and safely migrate existing databases."""
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT UNIQUE NOT NULL,
            event_type TEXT NOT NULL,
            track_id INTEGER,
            object_type TEXT,
            direction TEXT,
            duration_seconds REAL,
            camera_id TEXT,
            frame INTEGER,
            timestamp TEXT,
            response TEXT,
            evidence_path TEXT,
            person_name TEXT DEFAULT 'Unknown',
            face_similarity REAL,
            session_id TEXT DEFAULT 'LEGACY',
            zone_id TEXT,
            zone_name TEXT,
            plate_number TEXT,
            authorization_status TEXT,
            review_status TEXT DEFAULT 'UNREVIEWED',
            metadata TEXT
        )
    """)

    # Existing ibvap.db files won't gain new columns from CREATE TABLE IF NOT EXISTS,
    # so inspect and migrate them in place without deleting existing records.
    cursor.execute("PRAGMA table_info(events)")
    existing_columns = {row[1] for row in cursor.fetchall()}

    columns_to_add = [
        ("person_name", "TEXT DEFAULT 'Unknown'"),
        ("face_similarity", "REAL"),
        ("session_id", "TEXT DEFAULT 'LEGACY'"),
        ("zone_id", "TEXT"),
        ("zone_name", "TEXT"),
        ("plate_number", "TEXT"),
        ("authorization_status", "TEXT"),
        ("review_status", "TEXT DEFAULT 'UNREVIEWED'"),
        ("metadata", "TEXT"),
    ]

    for col_name, col_def in columns_to_add:
        if col_name not in existing_columns:
            cursor.execute(f"ALTER TABLE events ADD COLUMN {col_name} {col_def}")

    # Vehicle-Owner Registry table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS vehicle_registry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plate_number TEXT UNIQUE NOT NULL,
            owner_name TEXT NOT NULL,
            owner_id TEXT,
            vehicle_model TEXT,
            notes TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    # Restricted Zones table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS restricted_zones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            zone_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            camera_id TEXT DEFAULT 'CAM_01',
            polygon_json TEXT NOT NULL,
            authorized_identities_json TEXT NOT NULL,
            alert_on_unknown INTEGER DEFAULT 1,
            is_enabled INTEGER DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


# ==========================================
# GENERATE NEXT IBVAP EVENT ID
# ==========================================

def get_next_event_id():
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT event_id
        FROM events
        WHERE event_id LIKE 'EVT_%'
        ORDER BY id DESC
    """)

    rows = cursor.fetchall()
    connection.close()

    highest_number = 0

    for row in rows:
        event_id = row[0]
        try:
            number = int(event_id.replace("EVT_", ""))
            highest_number = max(highest_number, number)
        except (ValueError, AttributeError):
            continue

    return f"EVT_{highest_number + 1:04d}"


# ==========================================
# SAVE EVENT
# ==========================================

def save_event_to_database(event, session_id=None):
    """Save an event and associate it with its analysis session."""
    import json
    connection = get_connection()
    cursor = connection.cursor()

    event_id = get_next_event_id()
    session_id = session_id or event.get("session_id") or "LEGACY"
    metadata_val = event.get("metadata")
    if isinstance(metadata_val, (dict, list)):
        metadata_val = json.dumps(metadata_val)

    cursor.execute("""
        INSERT INTO events (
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
            session_id,
            zone_id,
            zone_name,
            plate_number,
            authorization_status,
            review_status,
            metadata
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        event_id,
        event.get("event_type"),
        event.get("track_id"),
        event.get("object"),
        event.get("direction"),
        event.get("duration_seconds"),
        event.get("camera_id"),
        event.get("frame"),
        event.get("timestamp"),
        event.get("response"),
        event.get("evidence"),
        event.get("person_name", "Unknown"),
        event.get("face_similarity"),
        session_id,
        event.get("zone_id"),
        event.get("zone_name"),
        event.get("plate_number"),
        event.get("authorization_status"),
        event.get("review_status", "UNREVIEWED"),
        metadata_val
    ))

    connection.commit()
    connection.close()
    return event_id


# ==========================================
# VEHICLE REGISTRY CRUD
# ==========================================

def get_vehicle_registrations():
    """Retrieve all registered vehicles ordered by plate number."""
    connection = get_connection()
    cursor = connection.cursor()
    cursor.execute("""
        SELECT id, plate_number, owner_name, owner_id, vehicle_model, notes, created_at, updated_at
        FROM vehicle_registry
        ORDER BY plate_number ASC
    """)
    rows = cursor.fetchall()
    connection.close()
    return [
        {
            "id": r[0],
            "plate_number": r[1],
            "owner_name": r[2],
            "owner_id": r[3],
            "vehicle_model": r[4],
            "notes": r[5],
            "created_at": r[6],
            "updated_at": r[7],
        }
        for r in rows
    ]


def get_vehicle_by_plate(plate_number):
    """Retrieve registration details for a normalized plate number."""
    if not plate_number:
        return None
    connection = get_connection()
    cursor = connection.cursor()
    cursor.execute("""
        SELECT id, plate_number, owner_name, owner_id, vehicle_model, notes, created_at, updated_at
        FROM vehicle_registry
        WHERE plate_number = ?
    """, (plate_number.strip().upper(),))
    row = cursor.fetchone()
    connection.close()
    if not row:
        return None
    return {
        "id": row[0],
        "plate_number": row[1],
        "owner_name": row[2],
        "owner_id": row[3],
        "vehicle_model": row[4],
        "notes": row[5],
        "created_at": row[6],
        "updated_at": row[7],
    }


def add_vehicle_registration(plate_number, owner_name, owner_id=None, vehicle_model=None, notes=None):
    """Add a new vehicle registration. Plate must be unique."""
    from datetime import datetime
    plate_norm = plate_number.strip().upper()
    now = datetime.now().isoformat()
    connection = get_connection()
    cursor = connection.cursor()
    try:
        cursor.execute("""
            INSERT INTO vehicle_registry (
                plate_number, owner_name, owner_id, vehicle_model, notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (plate_norm, owner_name.strip(), owner_id, vehicle_model, notes, now, now))
        connection.commit()
        reg_id = cursor.lastrowid
        return {"success": True, "id": reg_id}
    except sqlite3.IntegrityError as e:
        return {"success": False, "error": f"Plate number '{plate_norm}' is already registered."}
    finally:
        connection.close()


def update_vehicle_registration(registration_id, plate_number, owner_name, owner_id=None, vehicle_model=None, notes=None):
    """Update an existing vehicle registration."""
    from datetime import datetime
    plate_norm = plate_number.strip().upper()
    now = datetime.now().isoformat()
    connection = get_connection()
    cursor = connection.cursor()
    try:
        cursor.execute("""
            UPDATE vehicle_registry
            SET plate_number = ?, owner_name = ?, owner_id = ?, vehicle_model = ?, notes = ?, updated_at = ?
            WHERE id = ?
        """, (plate_norm, owner_name.strip(), owner_id, vehicle_model, notes, now, registration_id))
        connection.commit()
        return {"success": True}
    except sqlite3.IntegrityError:
        return {"success": False, "error": f"Plate number '{plate_norm}' already in use by another entry."}
    finally:
        connection.close()


def delete_vehicle_registration(registration_id):
    """Delete a vehicle registration by its ID."""
    connection = get_connection()
    cursor = connection.cursor()
    cursor.execute("DELETE FROM vehicle_registry WHERE id = ?", (registration_id,))
    connection.commit()
    connection.close()
    return True


# ==========================================
# RESTRICTED ZONES CRUD
# ==========================================

def get_restricted_zones(camera_id=None, enabled_only=False):
    """Retrieve restricted zones optionally filtered by camera and enabled state."""
    import json
    connection = get_connection()
    cursor = connection.cursor()

    query = "SELECT id, zone_id, name, camera_id, polygon_json, authorized_identities_json, alert_on_unknown, is_enabled, created_at, updated_at FROM restricted_zones WHERE 1=1"
    params = []
    if camera_id:
        query += " AND camera_id = ?"
        params.append(camera_id)
    if enabled_only:
        query += " AND is_enabled = 1"
    query += " ORDER BY name ASC"

    cursor.execute(query, params)
    rows = cursor.fetchall()
    connection.close()

    zones = []
    for r in rows:
        try:
            poly = json.loads(r[4])
        except Exception:
            poly = []
        try:
            auth = json.loads(r[5])
        except Exception:
            auth = []
        zones.append({
            "id": r[0],
            "zone_id": r[1],
            "name": r[2],
            "camera_id": r[3],
            "polygon": poly,
            "authorized_identities": auth,
            "alert_on_unknown": bool(r[6]),
            "is_enabled": bool(r[7]),
            "created_at": r[8],
            "updated_at": r[9],
        })
    return zones


def get_restricted_zone(zone_id):
    """Retrieve a single restricted zone by zone_id."""
    import json
    connection = get_connection()
    cursor = connection.cursor()
    cursor.execute("""
        SELECT id, zone_id, name, camera_id, polygon_json, authorized_identities_json, alert_on_unknown, is_enabled, created_at, updated_at
        FROM restricted_zones
        WHERE zone_id = ?
    """, (zone_id,))
    r = cursor.fetchone()
    connection.close()
    if not r:
        return None
    try:
        poly = json.loads(r[4])
    except Exception:
        poly = []
    try:
        auth = json.loads(r[5])
    except Exception:
        auth = []
    return {
        "id": r[0],
        "zone_id": r[1],
        "name": r[2],
        "camera_id": r[3],
        "polygon": poly,
        "authorized_identities": auth,
        "alert_on_unknown": bool(r[6]),
        "is_enabled": bool(r[7]),
        "created_at": r[8],
        "updated_at": r[9],
    }


def add_restricted_zone(zone_id, name, polygon, authorized_identities, camera_id="CAM_01", alert_on_unknown=True, is_enabled=True):
    """Add a new restricted zone with normalized coordinates."""
    import json
    from datetime import datetime
    now = datetime.now().isoformat()
    poly_json = json.dumps(polygon)
    auth_json = json.dumps(authorized_identities)

    connection = get_connection()
    cursor = connection.cursor()
    try:
        cursor.execute("""
            INSERT INTO restricted_zones (
                zone_id, name, camera_id, polygon_json, authorized_identities_json, alert_on_unknown, is_enabled, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (zone_id.strip(), name.strip(), camera_id, poly_json, auth_json, 1 if alert_on_unknown else 0, 1 if is_enabled else 0, now, now))
        connection.commit()
        return {"success": True, "id": cursor.lastrowid}
    except sqlite3.IntegrityError:
        return {"success": False, "error": f"Zone ID '{zone_id}' already exists."}
    finally:
        connection.close()


def update_restricted_zone(zone_id, name=None, polygon=None, authorized_identities=None, alert_on_unknown=None, is_enabled=None):
    """Update an existing restricted zone."""
    import json
    from datetime import datetime
    zone = get_restricted_zone(zone_id)
    if not zone:
        return {"success": False, "error": f"Zone '{zone_id}' not found."}

    now = datetime.now().isoformat()
    new_name = name.strip() if name is not None else zone["name"]
    new_poly = json.dumps(polygon) if polygon is not None else json.dumps(zone["polygon"])
    new_auth = json.dumps(authorized_identities) if authorized_identities is not None else json.dumps(zone["authorized_identities"])
    new_alert = (1 if alert_on_unknown else 0) if alert_on_unknown is not None else (1 if zone["alert_on_unknown"] else 0)
    new_enabled = (1 if is_enabled else 0) if is_enabled is not None else (1 if zone["is_enabled"] else 0)

    connection = get_connection()
    cursor = connection.cursor()
    cursor.execute("""
        UPDATE restricted_zones
        SET name = ?, polygon_json = ?, authorized_identities_json = ?, alert_on_unknown = ?, is_enabled = ?, updated_at = ?
        WHERE zone_id = ?
    """, (new_name, new_poly, new_auth, new_alert, new_enabled, now, zone_id))
    connection.commit()
    connection.close()
    return {"success": True}


def delete_restricted_zone(zone_id):
    """Delete a restricted zone by its zone_id."""
    connection = get_connection()
    cursor = connection.cursor()
    cursor.execute("DELETE FROM restricted_zones WHERE zone_id = ?", (zone_id,))
    connection.commit()
    connection.close()
    return True


# ==========================================
# EVENT REVIEW & FILTERING
# ==========================================

def update_event_review_status(event_id, review_status):
    """Update the review status of an event ('UNREVIEWED', 'VERIFIED', 'FALSE_ALARM', 'RESOLVED')."""
    valid_statuses = {"UNREVIEWED", "VERIFIED", "FALSE_ALARM", "RESOLVED"}
    status = review_status.strip().upper()
    if status not in valid_statuses:
        raise ValueError(f"Invalid review status: {review_status}. Must be one of {valid_statuses}")

    connection = get_connection()
    cursor = connection.cursor()
    cursor.execute("UPDATE events SET review_status = ? WHERE event_id = ?", (status, event_id))
    connection.commit()
    connection.close()
    return True


def get_filtered_events(event_type=None, date_from=None, date_to=None, plate_number=None, zone_id=None, review_status=None, limit=100):
    """Retrieve events matching multiple optional filter criteria."""
    connection = get_connection()
    cursor = connection.cursor()

    query = """
        SELECT
            event_id, event_type, track_id, object_type, direction,
            duration_seconds, camera_id, frame, timestamp, response,
            evidence_path, person_name, face_similarity, session_id,
            zone_id, zone_name, plate_number, authorization_status,
            review_status, metadata, id
        FROM events
        WHERE 1=1
    """
    params = []

    if event_type and event_type != "ALL":
        query += " AND event_type = ?"
        params.append(event_type)

    if date_from:
        query += " AND timestamp >= ?"
        params.append(str(date_from))

    if date_to:
        query += " AND timestamp <= ?"
        params.append(str(date_to))

    if plate_number:
        query += " AND plate_number LIKE ?"
        params.append(f"%{plate_number.strip().upper()}%")

    if zone_id and zone_id != "ALL":
        query += " AND zone_id = ?"
        params.append(zone_id)

    if review_status and review_status != "ALL":
        query += " AND review_status = ?"
        params.append(review_status.strip().upper())

    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    cursor.execute(query, params)
    rows = cursor.fetchall()
    connection.close()

    events = []
    for r in rows:
        events.append({
            "event_id": r[0],
            "event_type": r[1],
            "track_id": r[2],
            "object_type": r[3],
            "direction": r[4],
            "duration_seconds": r[5],
            "camera_id": r[6],
            "frame": r[7],
            "timestamp": r[8],
            "response": r[9],
            "evidence_path": r[10],
            "person_name": r[11],
            "face_similarity": r[12],
            "session_id": r[13],
            "zone_id": r[14],
            "zone_name": r[15],
            "plate_number": r[16],
            "authorization_status": r[17],
            "review_status": r[18],
            "metadata": r[19],
            "id": r[20],
        })
    return events


# ==========================================
# INITIALIZE
# ==========================================

initialize_database()

