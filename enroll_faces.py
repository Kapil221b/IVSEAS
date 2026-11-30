from pathlib import Path
import argparse
import sys

from scripts.face_recognition_engine import IBVAPFaceRecognitionEngine


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGE_ROOT = PROJECT_ROOT / "face_enrollment"
DEFAULT_DATABASE = PROJECT_ROOT / "models" / "face_database.npz"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Enroll consented people into IBVAP's local face database. "
            "Use one clear face per image."
        )
    )
    parser.add_argument(
        "--name",
        help="Display name or agreed pseudonym for the person being enrolled."
    )
    parser.add_argument(
        "--images",
        nargs="+",
        help="Image file path(s). First image enrolls; remaining images add references."
    )
    parser.add_argument(
        "--add",
        action="store_true",
        help="Add these images to an existing enrolled name instead of replacing references."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List enrolled names and reference counts, then exit."
    )
    parser.add_argument(
        "--database",
        default=str(DEFAULT_DATABASE),
        help=f"Face database path (default: {DEFAULT_DATABASE})"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    engine = IBVAPFaceRecognitionEngine(database_path=args.database)

    if args.list:
        enrolled = engine.list_enrolled()
        if not enrolled:
            print("No enrolled people found.")
        else:
            print("Enrolled people:")
            for name, count in enrolled.items():
                print(f"  {name}: {count} reference image(s)")
        return

    if not args.name or not args.images:
        print("ERROR: supply --name and one or more --images, or use --list.")
        print("Example:")
        print(
            '  python enroll_faces.py --name "Teammate_01" '
            '--images "face_enrollment/Teammate_01/1.jpg" '
            '"face_enrollment/Teammate_01/2.jpg"'
        )
        sys.exit(2)

    image_paths = [Path(item) for item in args.images]
    for image_path in image_paths:
        if not image_path.is_absolute():
            image_path = PROJECT_ROOT / image_path
        if not image_path.is_file():
            raise FileNotFoundError(f"Image file not found: {image_path}")

    # Existing enroll() replaces that person's references, so --add is required
    # to preserve existing references when the name already exists.
    if args.name in engine.known_faces and not args.add:
        print(
            f"ERROR: {args.name!r} is already enrolled. "
            "Use --add to append references, or choose a different name. "
            "This avoids accidentally replacing existing references."
        )
        sys.exit(2)

    if args.add:
        if args.name not in engine.known_faces:
            print(
                f"ERROR: {args.name!r} is not enrolled yet. "
                "Run without --add to enroll them first."
            )
            sys.exit(2)

        for image_path in image_paths:
            if not image_path.is_absolute():
                image_path = PROJECT_ROOT / image_path
            result = engine.add_reference(args.name, image_path)
            print(
                f"Added reference for {result['name']}: "
                f"{result['reference_images']} total"
            )
    else:
        first_path = image_paths[0]
        result = engine.enroll(args.name, first_path)
        print(f"Enrolled {result['name']} using {first_path.name}")

        for image_path in image_paths[1:]:
            result = engine.add_reference(args.name, image_path)
            print(
                f"Added reference for {result['name']}: "
                f"{result['reference_images']} total"
            )

    print("\nEnrollment complete.")
    print("Current enrolled database:")
    for name, count in engine.list_enrolled().items():
        print(f"  {name}: {count} reference image(s)")
    print(
        "\nReminder: face matches can be wrong. Use only consented images, "
        "limit access to the database, and honor deletion/withdrawal requests."
    )


if __name__ == "__main__":
    main()
