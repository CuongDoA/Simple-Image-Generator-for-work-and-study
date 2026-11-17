"""history.py: GET /api/history, GET/DELETE /api/history/{id}, to_item."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, Mock, patch

import pytest
from fastapi.testclient import TestClient

from imagegen.api.history import to_item
from imagegen.domain import GenerationMode, ModelFamily
from imagegen.storage.history import HistoryQuery
from tests.api.conftest import make_record

# =====================================================================
# to_item
# =====================================================================


def test_to_item_builds_urls_matching_static_mounts_and_copies_every_field() -> None:
    record = make_record(7, mode=GenerationMode.IMG2IMG, strength=0.45, family=ModelFamily.SDXL)

    item = to_item(record).model_dump(mode="json")

    assert item == {
        "id": 7, "created_at": "2026-11-17T10:15:00Z", "mode": "img2img", "prompt": "a cat",
        "negative_prompt": "blurry", "checkpoint": "dreamshaper_8.safetensors", "family": "sdxl",
        "width": 512, "height": 768, "steps": 25, "cfg_scale": 7.0, "seed": 1234, "strength": 0.45,
        "loras": [{"name": "pixel", "weight": 0.8}],
        "image_url": "/outputs/2026-11-17/101500_abcd1234.png",
        "thumb_url": "/thumbs/101500_abcd1234.webp",
        "elapsed_seconds": 8.5,
    }


def test_to_item_keeps_unicode_and_special_characters_in_prompt() -> None:
    prompt = 'Cô gái áo dài 🎨, (masterpiece:1.2) "quoted"; DROP TABLE generations;--'

    assert to_item(make_record(prompt=prompt)).prompt == prompt


# =====================================================================
# GET /api/history
# =====================================================================


class TestSearchHistory:
    def test_happy_path_builds_query_and_returns_page(self, client: TestClient, history_repo: MagicMock) -> None:
        history_repo.search.return_value = ([make_record(9), make_record(8)], 57)

        resp = client.get("/api/history", params={"q": "cat", "checkpoint": "dreamshaper_8.safetensors",
                                                  "family": "sdxl", "mode": "txt2img", "page": 2, "page_size": 10})

        assert resp.status_code == 200
        body = resp.json()
        assert (body["total"], body["page"], body["page_size"]) == (57, 2, 10)
        assert [i["id"] for i in body["items"]] == [9, 8]
        assert body["items"][0]["image_url"] == "/outputs/2026-11-17/101500_abcd1234.png"
        history_repo.search.assert_called_once_with(HistoryQuery(
            text="cat", checkpoint="dreamshaper_8.safetensors", family=ModelFamily.SDXL,
            mode=GenerationMode.TXT2IMG, page=2, page_size=10))

    def test_no_filters_uses_defaults(self, client: TestClient, history_repo: MagicMock) -> None:
        history_repo.search.return_value = ([], 0)

        resp = client.get("/api/history")

        assert resp.status_code == 200
        assert resp.json() == {"items": [], "total": 0, "page": 1, "page_size": 40}
        history_repo.search.assert_called_once_with(HistoryQuery())

    def test_search_text_with_quotes_and_sql_is_passed_through_verbatim(self, client: TestClient,
                                                                        history_repo: MagicMock) -> None:
        # Edge: escaping FTS/SQL is the repository's job; the API must not mangle or drop the text.
        history_repo.search.return_value = ([], 0)
        text = '"cat" OR 1=1; -- áo dài'

        client.get("/api/history", params={"q": text})

        assert history_repo.search.call_args.args[0].text == text

    @pytest.mark.parametrize(
        "params",
        [{"page": 0}, {"page_size": 0}, {"page_size": 201}, {"q": "x" * 201}, {"family": "flux"}, {"mode": "inpaint"}],
        ids=["page-0", "page_size-0", "page_size-201", "q-too-long", "unknown-family", "unknown-mode"],
    )
    def test_invalid_query_params_are_422_and_db_untouched(self, client: TestClient, history_repo: MagicMock,
                                                           params: dict[str, object]) -> None:
        resp = client.get("/api/history", params=params)

        assert resp.status_code == 422
        history_repo.search.assert_not_called()


# =====================================================================
# GET /api/history/{id}
# =====================================================================


class TestGetHistoryItem:
    def test_existing_record_is_returned(self, client: TestClient, history_repo: MagicMock) -> None:
        history_repo.get.return_value = make_record(7)

        resp = client.get("/api/history/7")

        assert resp.status_code == 200
        assert resp.json()["id"] == 7
        assert resp.json()["thumb_url"] == "/thumbs/101500_abcd1234.webp"
        history_repo.get.assert_called_once_with(7)

    def test_unknown_id_returns_404(self, client: TestClient, history_repo: MagicMock) -> None:
        history_repo.get.return_value = None

        assert client.get("/api/history/999").status_code == 404

    def test_non_integer_id_is_422(self, client: TestClient, history_repo: MagicMock) -> None:
        assert client.get("/api/history/abc").status_code == 422
        history_repo.get.assert_not_called()


# =====================================================================
# DELETE /api/history/{id}
# =====================================================================


class TestDeleteHistoryItem:
    def test_deletes_db_row_then_files_and_returns_204(self, client: TestClient, history_repo: MagicMock,
                                                       outputs: MagicMock) -> None:
        order = Mock()
        order.attach_mock(history_repo.delete, "db_delete")
        order.attach_mock(outputs.delete_image, "file_delete")
        history_repo.delete.return_value = make_record(7)

        resp = client.delete("/api/history/7")

        assert resp.status_code == 204
        assert resp.content == b""
        assert [c[0] for c in order.mock_calls] == ["db_delete", "file_delete"]
        outputs.delete_image.assert_called_once_with("2026-11-17/101500_abcd1234.png", "101500_abcd1234.webp")

    def test_unknown_id_is_404_and_no_file_is_touched(self, client: TestClient, history_repo: MagicMock,
                                                      outputs: MagicMock) -> None:
        # "missing file" case: nothing in DB -> never reach the filesystem
        history_repo.delete.return_value = None

        resp = client.delete("/api/history/999")

        assert resp.status_code == 404
        outputs.delete_image.assert_not_called()


# =====================================================================
# VRAM boundary
# =====================================================================


def test_history_endpoints_never_touch_torch(client: TestClient, history_repo: MagicMock) -> None:
    # History is pure SQLite/file I/O; touching torch.cuda here would compete with the running job for VRAM.
    history_repo.search.return_value = ([make_record()], 1)
    history_repo.get.return_value = make_record()
    fake_torch = MagicMock(name="torch")

    with patch.dict(sys.modules, {"torch": fake_torch}):
        statuses = [client.get("/api/history").status_code, client.get("/api/history/7").status_code]

    assert statuses == [200, 200]
    assert fake_torch.mock_calls == []
