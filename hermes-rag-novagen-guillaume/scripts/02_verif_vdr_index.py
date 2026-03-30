# check_vdr_resume_status.py
from __future__ import annotations

from qdrant_client import QdrantClient
from datasets import load_dataset


QDRANT_URL = "http://localhost:6333"
COLLECTION = "vidore_vdr"

DATASET_NAME = "vidore/vidore_v3_pharmaceuticals"
DATASET_SPLIT = "corpus"


def normalize_id(x) -> int:
    return int(x)


def get_qdrant_ids(client: QdrantClient, collection: str) -> set[int]:
    ids = set()
    offset = None

    while True:
        points, next_offset = client.scroll(
            collection_name=collection,
            limit=256,
            with_payload=False,
            with_vectors=False,
            offset=offset,
        )

        if not points:
            break

        for p in points:
            try:
                ids.add(int(p.id))
            except Exception:
                pass

        if next_offset is None:
            break
        offset = next_offset

    return ids


def get_dataset_corpus_ids(dataset_name: str, split: str) -> list[int]:
    ds = load_dataset(dataset_name, split, split="test")
    ids = []

    for row in ds:
        if "corpus_id" not in row:
            raise KeyError("Le dataset n'a pas de champ 'corpus_id'.")
        ids.append(int(row["corpus_id"]))

    return ids


def main():
    client = QdrantClient(url=QDRANT_URL)

    info = client.get_collection(COLLECTION)
    print("=== Qdrant collection info ===")
    print(f"collection={COLLECTION}")
    print(f"points_count={info.points_count}")
    print(f"indexed_vectors_count={info.indexed_vectors_count}")
    print()

    qdrant_ids = get_qdrant_ids(client, COLLECTION)
    dataset_ids = get_dataset_corpus_ids(DATASET_NAME, DATASET_SPLIT)

    dataset_ids_set = set(dataset_ids)

    already_done = len(dataset_ids_set & qdrant_ids)
    remaining_ids = sorted(dataset_ids_set - qdrant_ids)
    extra_ids = sorted(qdrant_ids - dataset_ids_set)

    print("=== Resume status ===")
    print(f"already_done={already_done}")
    print(f"remaining={len(remaining_ids)}")
    print(f"total={len(dataset_ids_set)}")
    print()

    print("=== Sanity checks ===")
    print(f"qdrant_unique_ids={len(qdrant_ids)}")
    print(f"dataset_unique_ids={len(dataset_ids_set)}")
    print(f"extra_ids_in_qdrant_not_in_dataset={len(extra_ids)}")
    print()

    if remaining_ids:
        print("Exemples d'IDs manquants (max 20) :")
        print(remaining_ids[:20])
        print()
    else:
        print("Aucun ID manquant : la collection contient déjà tous les corpus_id du dataset.")
        print()

    if extra_ids:
        print("Exemples d'IDs présents dans Qdrant mais absents du dataset (max 20) :")
        print(extra_ids[:20])
        print()


if __name__ == "__main__":
    main()