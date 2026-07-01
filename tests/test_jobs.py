from backend.jobs import JobStatus, JobStore


def test_job_lifecycle_success():
    store = JobStore()
    job = store.create(filename="a.pdf", collection="default")
    assert job.status == JobStatus.PENDING

    store.mark_running(job.id)
    assert store.get(job.id).status == JobStatus.RUNNING

    store.mark_done(job.id, {"doc_id": "abc"})
    fetched = store.get(job.id)
    assert fetched.status == JobStatus.DONE
    assert fetched.result == {"doc_id": "abc"}
    assert fetched.error is None


def test_job_lifecycle_failure():
    store = JobStore()
    job = store.create(filename="a.pdf", collection="default")
    store.mark_failed(job.id, "boom")
    fetched = store.get(job.id)
    assert fetched.status == JobStatus.FAILED
    assert fetched.error == "boom"


def test_get_unknown_job_returns_none():
    store = JobStore()
    assert store.get("does-not-exist") is None


def test_to_dict_shape():
    store = JobStore()
    job = store.create(filename="a.pdf", collection="default")
    d = job.to_dict()
    assert d["job_id"] == job.id
    assert d["status"] == "pending"
    assert d["filename"] == "a.pdf"
