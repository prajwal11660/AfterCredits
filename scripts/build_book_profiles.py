import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aftercredits.book_profiles import PROFILE_FILE, build_book_profiles


def main():
    parser = argparse.ArgumentParser(
        description="Build the shared AfterCredits book-profile cache."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "books.json",
        help="Path to the source book catalog JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROFILE_FILE,
        help="Path for the generated profile artifact.",
    )
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as file:
        books = json.load(file)
    print(f"Building profiles for {len(books)} books...")
    build_book_profiles(books, output_path=args.output)
    print(f"Book profiles saved to {args.output}.")


if __name__ == "__main__":
    main()