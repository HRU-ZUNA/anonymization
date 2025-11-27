# -*- coding: utf-8 -*-

import re
import spacy
import pandas as pd
import argparse
import uuid
import os

# ------------------------------------------------------------
# # Change to 'en_core_web_trf' if using Python 3.11 + transformer model installed
# ------------------------------------------------------------
nlp = spacy.load("en_core_web_sm")

# ------------------------------------------------------------
# Custom designation list + regex
# ------------------------------------------------------------
DESIGNATIONS = [
    "CEO", "CFO", "CTO", "COO",
    "Manager", "Director", "Vice President",
    "Analyst", "Officer", "Engineer"
]

designation_pattern = re.compile(
    r"\b(" + "|".join(map(re.escape, DESIGNATIONS)) + r")\b",
    flags=re.IGNORECASE
)

# ------------------------------------------------------------
# Regex patterns for sensitive information
# ------------------------------------------------------------
PATTERNS = {
    "EMAIL": re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]*?){13,16}\b")
}


# ------------------------------------------------------------
# Generate safe unique placeholder
# ------------------------------------------------------------
def make_token(label):
    return f"__{label}_{uuid.uuid4().hex[:12]}__"


# ------------------------------------------------------------
# Anonymization Core
# ------------------------------------------------------------
def anonymize_text(df: pd.DataFrame):
    reverse_mapping = {}
    df_out = df.copy().astype(str).fillna("")

    all_texts = df_out.values.flatten().tolist()

    # Batch process (major speed improvement)
    docs = list(nlp.pipe(all_texts))

    pointer = 0
    for col in df_out.columns:
        for row in df_out.index:
            original_text = df_out.at[row, col]
            doc = docs[pointer]
            pointer += 1

            text = original_text
            replacements = []

            # ------------------------------------------------------------
            # 1. Regex-based replacements (email, credit card)
            # ------------------------------------------------------------
            for label, pattern in PATTERNS.items():
                matches = pattern.findall(text)
                for match in matches:
                    token = make_token(label)
                    replacements.append((match, token))
                    reverse_mapping[token] = match

            # ------------------------------------------------------------
            # 2. Designation replacement
            # ------------------------------------------------------------
            des_matches = designation_pattern.findall(text)
            for match in des_matches:
                token = make_token("DESIGNATION")
                replacements.append((match, token))
                reverse_mapping[token] = match

            # ------------------------------------------------------------
            # 3. spaCy NER replacements (PERSON, ORG, GPE)
            # ------------------------------------------------------------
            for ent in doc.ents:
                if ent.label_ in {"PERSON", "ORG", "GPE"}:
                    token = make_token(ent.label_)
                    replacements.append((ent.text, token))
                    reverse_mapping[token] = ent.text

            # ------------------------------------------------------------
            # Sort replacements longest first (avoid partial collisions)
            # ------------------------------------------------------------
            replacements.sort(key=lambda x: len(x[0]), reverse=True)

            # ------------------------------------------------------------
            # Apply replacements
            # ------------------------------------------------------------
            for original, token in replacements:
                text = text.replace(original, token)

            df_out.at[row, col] = text

    return df_out, reverse_mapping


# ------------------------------------------------------------
# Save anonymized file (Excel with mapping sheet)
# ------------------------------------------------------------
def save_anonymized(file_path, anonymized_df, mapping):
    out_file = file_path.replace(".xlsx", "_anonymized.xlsx")
    out_file = out_file.replace(".csv", "_anonymized.xlsx")

    with pd.ExcelWriter(out_file) as writer:
        anonymized_df.to_excel(writer, sheet_name="Anonymized", index=False, header=False)
        pd.DataFrame(mapping.items(), columns=["Token", "Original"]).to_excel(
            writer, sheet_name="Mapping", index=False
        )

    print(f"\n✅ Anonymized file saved: {out_file}")


# ------------------------------------------------------------
# Reverse Anonymization
# ------------------------------------------------------------
def reverse_anonymization(file_path):
    try:
        df_data = pd.read_excel(file_path, sheet_name="Anonymized", header=None).astype(str)
        df_map = pd.read_excel(file_path, sheet_name="Mapping").astype(str)

        mapping = dict(zip(df_map["Token"], df_map["Original"]))

        df_out = df_data.copy()
        for col in df_data.columns:
            for row in df_data.index:
                text = df_out.at[row, col]
                for token, original in mapping.items():
                    text = text.replace(token, original)
                df_out.at[row, col] = text

        out_file = file_path.replace("_anonymized.xlsx", "_deanonymized.xlsx")
        df_out.to_excel(out_file, index=False, header=False)

        print(f"\n✅ De-anonymized file saved: {out_file}")

    except Exception as e:
        print(f"❌ Error reversing anonymization: {e}")


# ------------------------------------------------------------
# File Loader
# ------------------------------------------------------------
def load_file(path):
    if path.endswith(".xlsx"):
        return pd.read_excel(path, header=None, dtype=str)
    elif path.endswith(".csv"):
        return pd.read_csv(path, header=None, dtype=str)
    else:
        raise ValueError("Only .xlsx or .csv files are supported.")


# ------------------------------------------------------------
# CLI Interface (argparse)
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Text Anonymization Tool")
    parser.add_argument("--anonymize", help="Path to Excel/CSV file to anonymize")
    parser.add_argument("--reverse", help="Path to anonymized Excel file to reverse")

    args = parser.parse_args()

    # ANONYMIZE
    if args.anonymize:
        if not os.path.exists(args.anonymize):
            print("❌ File not found.")
            return

        df = load_file(args.anonymize)
        anonymized_df, mapping = anonymize_text(df)
        save_anonymized(args.anonymize, anonymized_df, mapping)
        return

    # REVERSE
    if args.reverse:
        if not os.path.exists(args.reverse):
            print("❌ File not found.")
            return

        reverse_anonymization(args.reverse)
        return

    print("Usage:")
    print("  python text_anonymization.py --anonymize input.xlsx")
    print("  python text_anonymization.py --reverse input_anonymized.xlsx")


if __name__ == "__main__":
    main()
