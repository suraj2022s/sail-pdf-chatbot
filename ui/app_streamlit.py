import json
import os
import time

import requests
import streamlit as st

BACKEND = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
JOB_POLL_INTERVAL_SECONDS = 1.5
JOB_POLL_TIMEOUT_SECONDS = 300
# Separate backend/UI processes (see docker-compose.yml) - a plain UI-local env var rather
# than a backend Settings field, since the backend has no need to know which endpoint the
# UI calls.
STREAM_ANSWERS = os.getenv("STREAM_ANSWERS", "1") == "1"
# Client-side cap mirrors (but is independent of) the server's HISTORY_MAX_TURNS - trimming
# here just avoids an ever-growing request payload; the server enforces the real limit.
UI_HISTORY_MAX_TURNS = int(os.getenv("UI_HISTORY_MAX_TURNS", "6"))

st.set_page_config(page_title="SAIL PDF Chatbot", layout="wide")

st.title("SAIL PDF Chatbot (Local, On-Prem)")
st.caption("Upload PDFs → Ask questions → Get grounded answers with page citations. All local.")


def auth_headers() -> dict:
    key = st.session_state.get("api_key", "").strip()
    return {"X-API-Key": key} if key else {}


def api_error_detail(response: requests.Response) -> str:
    try:
        data = response.json()
        return data.get("detail") or data.get("error") or response.text
    except ValueError:
        return response.text


def wait_for_jobs(job_ids: list) -> list:
    """Poll /jobs/{id} until each finishes, returning the final job records."""
    results = {}
    deadline = time.time() + JOB_POLL_TIMEOUT_SECONDS
    progress = st.progress(0.0)
    status_box = st.empty()
    while len(results) < len(job_ids) and time.time() < deadline:
        for jid in job_ids:
            if jid in results:
                continue
            try:
                r = requests.get(f"{BACKEND}/jobs/{jid}", headers=auth_headers(), timeout=10)
                if r.ok:
                    job = r.json()
                    if job["status"] in ("done", "failed"):
                        results[jid] = job
            except requests.RequestException:
                pass
        status_box.text(f"Indexing… {len(results)}/{len(job_ids)} file(s) complete")
        progress.progress(len(results) / max(len(job_ids), 1))
        if len(results) < len(job_ids):
            time.sleep(JOB_POLL_INTERVAL_SECONDS)
    progress.empty()
    status_box.empty()
    # Any jobs that never resolved are reported as timed out.
    return [results.get(jid, {"job_id": jid, "status": "timeout"}) for jid in job_ids]


with st.sidebar:
    st.header("Settings")
    st.text_input(
        "API Key", type="password", key="api_key", help="Required — the backend now refuses to run without auth."
    )

    try:
        r = requests.get(f"{BACKEND}/collections", headers=auth_headers(), timeout=10)
        cols = r.json().get("collections", ["default"]) if r.ok else ["default"]
        if not r.ok and r.status_code == 401:
            st.warning("Unauthorized — enter a valid API key above.")
    except requests.RequestException:
        cols = ["default"]
    collection = st.selectbox("Collection", options=cols, index=0)

    st.markdown("---")
    st.subheader("Upload PDFs")
    uploaded = st.file_uploader("Choose one or more PDFs", type=["pdf"], accept_multiple_files=True)
    if uploaded and st.button("Upload & Index"):
        files = [("files", (f.name, f.getvalue(), "application/pdf")) for f in uploaded]
        data = {"collection": collection}
        try:
            r = requests.post(f"{BACKEND}/upload", files=files, data=data, headers=auth_headers(), timeout=120)
            if not r.ok:
                st.error(f"Upload failed: {api_error_detail(r)}")
            else:
                job_ids = [j["job_id"] for j in r.json().get("jobs", [])]
                finished = wait_for_jobs(job_ids)
                for job in finished:
                    if job["status"] == "done":
                        already = (job.get("result") or {}).get("already_indexed")
                        note = " (already indexed)" if already else ""
                        st.success(f"{job.get('filename', job['job_id'])} indexed{note}.")
                    elif job["status"] == "failed":
                        st.error(f"{job.get('filename', job['job_id'])} failed: {job.get('error')}")
                    else:
                        st.warning(f"{job.get('filename', job['job_id'])} is still processing in the background.")
        except requests.RequestException as e:
            st.error(f"Error: {e}")

    st.markdown("---")
    st.subheader("Manage documents")
    try:
        r = requests.get(f"{BACKEND}/collections/{collection}/documents", headers=auth_headers(), timeout=10)
        docs = r.json().get("documents", []) if r.ok else []
    except requests.RequestException:
        docs = []
    if not docs:
        st.caption("No documents indexed in this collection yet.")
    for d in docs:
        col1, col2 = st.columns([4, 1])
        col1.markdown(f"**{d['doc_name']}** — {d['pages']} pages, {d['chunks']} chunks")
        if col2.button("Delete", key=f"del_{d['doc_id']}"):
            r = requests.delete(
                f"{BACKEND}/collections/{collection}/documents/{d['doc_id']}", headers=auth_headers(), timeout=30
            )
            if r.ok:
                st.rerun()
            else:
                st.error(f"Delete failed: {api_error_detail(r)}")

def render_sources(sources: list) -> None:
    if not sources:
        return
    st.markdown("**Sources (open in new tab):**")
    for s in sources:
        label = f"{s.get('doc_name', 'DOC')} p.{s.get('page', '?')}"
        href = s.get("href")
        snippet = s.get("snippet", "")
        if href:
            st.markdown(
                f'<a href="{href}" target="_blank">{label}</a><br/>'
                f'<span style="font-size:0.9em;color:#666;">{snippet}</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(f"- {label} — {snippet}")


def stream_tokens(response: requests.Response, sink: dict):
    """Yield answer text as it streams in; stash the final sources dict into `sink`."""
    for line in response.iter_lines():
        if not line:
            continue
        event = json.loads(line)
        if event["type"] == "token":
            yield event["content"]
        elif event["type"] == "done":
            sink["sources"] = event.get("sources", [])


st.markdown("### Chat")
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

user_q = st.chat_input("Ask a question about your PDFs...")
if user_q:
    st.session_state.messages.append({"role": "user", "content": user_q})
    with st.chat_message("user"):
        st.markdown(user_q)

    with st.chat_message("assistant"):
        # Exclude the just-appended current turn - it's sent separately as `question`.
        history = st.session_state.messages[:-1][-UI_HISTORY_MAX_TURNS:]
        payload = {"question": user_q, "collection": collection, "top_k": 6, "history": history}
        try:
            if STREAM_ANSWERS:
                with requests.post(
                    f"{BACKEND}/chat/stream", json=payload, headers=auth_headers(), timeout=180, stream=True
                ) as r:
                    if not r.ok:
                        st.error(f"Error: {api_error_detail(r)}")
                    else:
                        sink = {}
                        answer = st.write_stream(stream_tokens(r, sink))
                        render_sources(sink.get("sources", []))
                        st.session_state.messages.append({"role": "assistant", "content": answer})
            else:
                with st.spinner("Thinking..."):
                    r = requests.post(f"{BACKEND}/chat", json=payload, headers=auth_headers(), timeout=180)
                    if not r.ok:
                        st.error(f"Error: {api_error_detail(r)}")
                    else:
                        data = r.json()
                        st.markdown(data.get("answer", ""))
                        render_sources(data.get("sources", []))
                        st.session_state.messages.append({"role": "assistant", "content": data.get("answer", "")})
        except requests.RequestException as e:
            st.error(f"Error: {e}")
