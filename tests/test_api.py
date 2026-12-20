def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ingest_query_list_delete(client):
    text = "Bikes can be returned within 30 days of delivery."
    r = client.post("/documents", json={"title": "Returns", "text": text})
    assert r.status_code == 201
    doc_id = r.json()["document_id"]
    client.post("/documents", json={"title": "Shipping", "text": "Express shipping costs $25."})

    answer = client.post("/query", json={"question": "how many days to return a bike", "k": 2}).json()
    assert answer["sources"][0]["title"] == "Returns"
    assert answer["sources"][0]["n"] == 1
    assert "30 days" in answer["answer"]

    assert {d["title"] for d in client.get("/documents").json()} == {"Returns", "Shipping"}
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_upload_markdown(client):
    file = ("notes.md", b"# Notes\n\nThe stem bolts take 5 Nm.", "text/markdown")
    r = client.post("/documents/upload", files={"file": file})
    assert r.status_code == 201 and r.json()["title"] == "notes.md"


def test_upload_rejects_unknown_type(client):
    r = client.post("/documents/upload", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415


def test_query_validation(client):
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={"question": "hi", "k": 100}).status_code == 422
    assert client.post("/query", json={"question": "hi", "mode": "magic"}).status_code == 422


def test_query_with_no_documents(client):
    body = client.post("/query", json={"question": "anything"}).json()
    assert body["sources"] == [] and "don't know" in body["answer"]


def test_eval_scores_stay_above_floor():
    from eval.run_eval import evaluate

    results = evaluate()
    assert results["hybrid"]["hit@3"] >= 0.8
