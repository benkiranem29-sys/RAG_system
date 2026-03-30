from __future__ import annotations

import argparse
from typing import Any, Iterable, Set

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from hermes_rag.config import load_config
from hermes_rag.data_vidore import ViDoReDataset
from hermes_rag.qdrant_store import QdrantConfig, QdrantStore
from hermes_rag.retrieval_vdr import VDRIndexConfig, VDRRetriever
from hermes_rag.vdr_colpali import VDRColVisionEncoder, VDRConfig


def _normalize_id(value: Any) -> str:
    return str(value)


def _load_existing_point_ids(
    client: QdrantClient,
    collection_name: str,
    page_size: int = 256,
) -> Set[str]:
    existing_ids: Set[str] = set()

    try:
        if not client.collection_exists(collection_name):
            return existing_ids
    except Exception:
        # Compat/safety: if collection_exists is not supported or fails,
        # try reading collection info directly.
        try:
            client.get_collection(collection_name)
        except Exception:
            return existing_ids

    offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=page_size,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )

        if not points:
            break

        for point in points:
            existing_ids.add(_normalize_id(point.id))

        if next_offset is None:
            break
        offset = next_offset

    return existing_ids


def _filter_missing_pages(
    pages: Iterable[Any],
    payloads: Iterable[dict],
    existing_ids: Set[str],
):
    pages = list(pages)
    payloads = list(payloads)

    if len(pages) != len(payloads):
        raise ValueError(
            f"Mismatch between pages ({len(pages)}) and payloads ({len(payloads)})"
        )

    missing_pages = []
    missing_payloads = []

    for page, payload in zip(pages, payloads):
        corpus_id = _normalize_id(page.corpus_id)
        if corpus_id not in existing_ids:
            missing_pages.append(page)
            missing_payloads.append(payload)

    return missing_pages, missing_payloads


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--force-full-reindex",
        action="store_true",
        help="Ignore existing Qdrant points and re-index everything from scratch into the same collection.",
    )
    parser.add_argument(
        "--scroll-page-size",
        type=int,
        default=256,
        help="How many point ids to fetch per Qdrant scroll request when resuming.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    ds = ViDoReDataset(split="test")
    pages = ds.corpus_pages()
    payloads = ds.corpus_payloads()

    store_cfg = QdrantConfig(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key)
    store = QdrantStore(store_cfg)

    qdrant_client = QdrantClient(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key)
    collection_name = cfg.qdrant.vdr_collection

    total_pages = len(pages)
    print(f"[resume-check] target collection={collection_name} total_pages={total_pages}")

    existing_ids: Set[str] = set()
    if not args.force_full_reindex:
        try:
            existing_ids = _load_existing_point_ids(
                qdrant_client,
                collection_name=collection_name,
                page_size=args.scroll_page_size,
            )
            print(f"[resume-check] existing_points_in_qdrant={len(existing_ids)}")
        except UnexpectedResponse as e:
            print(f"[resume-check] could not inspect collection cleanly: {e}")
        except Exception as e:
            print(f"[resume-check] unexpected error while loading existing ids: {e}")

    if args.force_full_reindex:
        missing_pages = pages
        missing_payloads = payloads
        print("[resume-check] force-full-reindex enabled -> all pages will be reprocessed")
    else:
        missing_pages, missing_payloads = _filter_missing_pages(
            pages,
            payloads,
            existing_ids,
        )

        if missing_pages:
            print(
                f"[resume-check] first_missing_corpus_id={missing_pages[0].corpus_id} "
                f"last_missing_corpus_id={missing_pages[-1].corpus_id}"
            )
        else:
            print("[resume-check] no missing pages detected")

    missing_count = len(missing_pages)
    done_count = total_pages - missing_count

    print(
        f"[resume-check] already_done={done_count} remaining={missing_count} total={total_pages}"
    )

    if missing_count == 0:
        print(
            f"[resume-check] nothing to do; collection={collection_name} already contains all pages."
        )
        return

    images = [p.image for p in missing_pages]

    encoder = VDRColVisionEncoder(
        VDRConfig(
            backend=cfg.vdr.backend,
            model_name=cfg.vdr.model_name,
            device_map=cfg.vdr.device_map,
            torch_dtype=cfg.vdr.torch_dtype,
            mock=cfg.vdr.mock,
        )
    )

    retriever = VDRRetriever(
        store,
        encoder,
        VDRIndexConfig(collection=collection_name),
    )

    print(
        f"[index] starting VDR indexing for remaining pages only: {missing_count} page(s), "
        f"batch_size={getattr(cfg.vdr, 'batch_size', 1)}"
    )

    retriever.index_pages(
        [_normalize_id(p.corpus_id) for p in missing_pages],
        images,
        missing_payloads,
        batch_size=getattr(cfg.vdr, "batch_size", 1),
    )

    try:
        collection_info = qdrant_client.get_collection(collection_name)
        print(
            f"[done] indexed collection={collection_name} "
            f"points_count={collection_info.points_count} "
            f"indexed_vectors_count={collection_info.indexed_vectors_count}"
        )
    except Exception:
        print(f"[done] indexed collection={collection_name} (could not fetch final collection stats)")

    print(
        f"[done] vdr resume indexing completed: processed_now={missing_count} "
        f"already_present_before={done_count} total_target={total_pages}"
    )


if __name__ == "__main__":
    main()