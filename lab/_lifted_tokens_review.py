"""One-off: dump, per concept, its lifted tokens (positive and negative) decoded to strings, so
their semantic coherence can be eyeballed before deciding how to handle the stale-checkpoint
situation. Reads straight off lab/data/ -- no model/checkpoint involved. Deleted after use.
"""
import csv
import json

from tokenizers import Tokenizer

DATA_DIR = "data"


def load(path):
    with open(path) as f:
        return json.load(f)


def decode_list(tok, ids):
    return [tok.decode([i]).strip() for i in ids]


def main():
    tok = Tokenizer.from_file(f"{DATA_DIR}/tokenizer.json")
    concepts = {c["concept_id"]: c["label"] for c in load(f"{DATA_DIR}/concepts.json")}
    positive = load(f"{DATA_DIR}/lifted_tokens.json")
    negative = load(f"{DATA_DIR}/lifted_tokens_negative.json")

    rows = []
    for concept_id in sorted(concepts, key=int):
        pos_ids = positive.get(str(concept_id), [])
        neg_ids = negative.get(str(concept_id), [])
        rows.append(
            {
                "concept_id": concept_id,
                "concept_label": concepts[concept_id],
                "n_positive": len(pos_ids),
                "positive_tokens": ", ".join(decode_list(tok, pos_ids)),
                "n_negative": len(neg_ids),
                "negative_tokens": ", ".join(decode_list(tok, neg_ids)),
            }
        )

    out_path = "reports/lifted_tokens_review.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} concepts -> {out_path}")


if __name__ == "__main__":
    main()
