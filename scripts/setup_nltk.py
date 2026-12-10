#!/usr/bin/env python
"""
Setup script — downloads required NLTK data files.

Run once after installing dependencies:
    python scripts/setup_nltk.py
"""
import nltk

REQUIRED_RESOURCES = [
    ("punkt", "tokenizers"),
    ("punkt_tab", "tokenizers"),
    ("averaged_perceptron_tagger_eng", "taggers"),
    ("stopwords", "corpora"),
    ("wordnet", "corpora"),
]


def main():
    print("Downloading required NLTK data...")
    for resource, subdir in REQUIRED_RESOURCES:
        try:
            nltk.data.find(f"{subdir}/{resource}")
            print(f"  ✓ {resource} — already available")
        except LookupError:
            print(f"  Downloading {resource}...")
            nltk.download(resource, quiet=True)
            print(f"  ✓ {resource} — downloaded")

    print("\nNLTK setup complete!")


if __name__ == "__main__":
    main()
