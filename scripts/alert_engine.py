from datetime import datetime


class IBVAPAlertEngine:

    def __init__(self):

        self.alert_count = 0


    # ==========================================
    # HANDLE EVENT
    # ==========================================

    def handle_event(
        self,
        event,
        official_event_id
    ):

        event_type = event["event_type"]


        # --------------------------------------
        # LOITERING
        # --------------------------------------

        if event_type == "LOITERING":

            return {
                "alert": False,
                "severity": "LOW",
                "message": (
                    f"Loitering detected | "
                    f"{official_event_id}"
                )
            }


        # --------------------------------------
        # INTRUSION
        # --------------------------------------

        if event_type == "INTRUSION":

            self.alert_count += 1

            timestamp = (
                datetime.now().strftime(
                    "%H:%M:%S"
                )
            )


            message = (
                f"INTRUSION DETECTED | "
                f"{official_event_id} | "
                f"Track {event['track_id']} | "
                f"Camera {event['camera_id']}"
            )


            print()
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print("       [ALERT] SECURITY ALERT")
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print(f"Time:      {timestamp}")
            print(f"Event:     {official_event_id}")
            print(f"Track ID:  {event['track_id']}")
            print(f"Camera:    {event['camera_id']}")
            print("Severity:  HIGH")
            print("Action:    STRONG ALERT")
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print()


            return {
                "alert": True,
                "severity": "HIGH",
                "message": message,
                "timestamp": timestamp
            }


        # --------------------------------------
        # RESTRICTED ZONE ENTRY
        # --------------------------------------

        if event_type == "RESTRICTED_ZONE_ENTRY":
            self.alert_count += 1
            timestamp = datetime.now().strftime("%H:%M:%S")
            auth_status = event.get("authorization_status", "UNAUTHORIZED")
            zone_name = event.get("zone_name", "Restricted Area")
            person_name = event.get("person_name", "Unknown")

            if auth_status == "UNAUTHORIZED":
                severity = "HIGH"
                message = (
                    f"UNAUTHORIZED ENTRY: Zone '{zone_name}' | "
                    f"Person: {person_name} | Track {event.get('track_id')}"
                )
            else:
                severity = "MEDIUM"
                message = (
                    f"UNVERIFIED IDENTITY: Zone '{zone_name}' | "
                    f"Track {event.get('track_id')}"
                )

            print()
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print("  [ALERT] RESTRICTED ZONE ALERT")
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print(f"Time:      {timestamp}")
            print(f"Event:     {official_event_id}")
            print(f"Zone:      {zone_name}")
            print(f"Status:    {auth_status}")
            print(f"Person:    {person_name}")
            print(f"Severity:  {severity}")
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print()

            return {
                "alert": True,
                "severity": severity,
                "message": message,
                "timestamp": timestamp,
            }

        # --------------------------------------
        # VEHICLE OWNER MISMATCH
        # --------------------------------------

        if event_type == "VEHICLE_OWNER_MISMATCH":
            self.alert_count += 1
            timestamp = datetime.now().strftime("%H:%M:%S")
            plate = event.get("plate_number", "UNKNOWN")
            driver = event.get("person_name", "Unknown")
            meta = event.get("metadata") or {}
            expected = meta.get("expected_owner") or "Registered Owner"

            message = (
                f"VEHICLE-OWNER MISMATCH | Plate: {plate} | "
                f"Driver: {driver} (Expected: {expected}) | Track {event.get('track_id')}"
            )

            print()
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print("  [ALERT] VEHICLE-OWNER MISMATCH")
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print(f"Time:      {timestamp}")
            print(f"Event:     {official_event_id}")
            print(f"Plate:     {plate}")
            print(f"Expected:  {expected}")
            print(f"Driver:    {driver}")
            print("Severity:  HIGH")
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print()

            return {
                "alert": True,
                "severity": "HIGH",
                "message": message,
                "timestamp": timestamp,
            }

        # --------------------------------------
        # UNKNOWN EVENT
        # --------------------------------------

        return {
            "alert": False,
            "severity": "UNKNOWN",
            "message": (
                f"Unknown event type: "
                f"{event_type}"
            )
        }