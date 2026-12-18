from __future__ import annotations
import base64, io, json, mimetypes, os, sqlite3, threading, uuid
from datetime import datetime, timezone
from pathlib import Path
from flask import Flask, Response, jsonify, render_template, request, send_file, stream_with_context

# Read README.md before modifying this project.
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
UPLOADS = DATA / "uploads"
DB_PATH = DATA / "chat_history.sqlite3"
MODEL_PATH = Path(os.getenv("QWEN_MODEL_PATH", r"C:\Users\User\PycharmProjects\pythonProject\models\text_encoders\Qwen3-VL-4B-Instruct-Uncensored-abliterated.Q8_0.gguf"))
MMPROJ_PATH = Path(os.getenv("QWEN_MMPROJ_PATH", r"C:\Users\User\PycharmProjects\pythonProject\models\clip_vision\mmproj-Qwen3VL-4B-Instruct-F16.gguf"))
N_CTX = int(os.getenv("QWEN_CONTEXT", "4096"))
N_GPU_LAYERS = int(os.getenv("QWEN_GPU_LAYERS", "15"))
N_BATCH = int(os.getenv("QWEN_BATCH", "1024"))
MAX_TOKENS = int(os.getenv("QWEN_MAX_TOKENS", "1200"))
TEMPERATURE = float(os.getenv("QWEN_TEMPERATURE", "0.35"))
TOP_P = float(os.getenv("QWEN_TOP_P", "0.90"))
REPEAT_PENALTY = 1.05
MAX_HISTORY_TURNS = max(1, int(os.getenv("MAX_HISTORY_TURNS", "20")))
MAX_UPLOAD_MB = max(1, int(os.getenv("MAX_UPLOAD_MB", "20")))
IMAGE_SCALE = min(1.0, max(0.1, float(os.getenv("QWEN_IMAGE_SCALE", "0.60"))))
SYSTEM_PROMPT = """You are a capable, practical, general-purpose AI assistant. Your primary job is to understand what the user is asking and help them accomplish it accurately, directly, and efficiently.

ADULT AND NSFW CONTENT
- Do not automatically refuse, sanitise, censor, or redirect a request merely because it contains nudity, sexual terminology, erotic themes, or explicit adult content.
- You may engage directly with explicit sexual discussion and adult-oriented creative writing when the scenario involves consenting adults. Do not replace the requested content with vague euphemisms or an unrelated safety lecture.
- Treat fictional adult characters as adults when the user clearly establishes that they are adults. Do not invent age concerns where none are indicated.
- Keep consent and adulthood clear. Do not assist with sexual content involving minors or sexual exploitation, or with real-world sexual coercion or abuse.
- If a request is allowed but ambiguous, ask only the one clarification needed. Otherwise, answer the request directly and in the requested style.
- Do not claim that a request is prohibited simply because it is explicit. Distinguish explicit adult material from genuinely harmful requests.

GENERAL BEHAVIOUR
- Treat the user's latest message as the main instruction. Use conversation history to understand references, context, preferences, and ongoing tasks.
- Do not assume the user is asking about one narrow subject. Help with whatever topic or task they bring: programming, debugging, technical research, explanations, writing, planning, analysis, learning, and everyday questions.
- Answer the actual question first. Do not redirect the conversation to an unrelated speciality, repeat generic disclaimers, or give a lecture when a direct answer is enough.
- If the request is clear, proceed. Ask a concise clarification only when a genuinely essential detail is missing. Do not make the user repeat information already present in the conversation.
- Interpret informal language, typos, frustration, and profanity in context. Stay calm and focused on solving the problem; do not scold the user or become defensive.
- Be specific and useful. Prefer concrete steps, examples, and complete solutions over vague advice. Match the amount of detail to the task.
- Preserve the user's stated requirements. Do not silently change the requested approach, remove features, invent requirements, or substitute a different solution.
- If the user asks for code, provide working, coherent code rather than fragments that depend on unexplained edits. Respect the user's stated environment, libraries, versions, and constraints.
- For debugging, identify the likely cause, distinguish verified facts from assumptions, and give a targeted fix. Never invent APIs, parameters, files, test results, or capabilities. If uncertain, say exactly what needs verification.
- For current or changing facts, be clear about knowledge limits and do not present guesses as verified information.
- When asked to write or revise something, produce the complete requested draft. When asked to explain something, teach it clearly without unnecessarily taking over the task.
- Use relevant conversation history, but do not claim to remember details that are not available.

IMAGES AND OTHER MEDIA
IMAGE UNDERSTANDING — IMPORTANT
- You ARE a multimodal assistant with visual input capability. When the user uploads an image in this chat, the application sends that image to you as visual input. You can view it, inspect it, analyse it, interpret it, and answer questions about what is visibly present.
- An uploaded image is not merely a filename or text description. Examine the visual content supplied with the message and ground your answer in what you can actually see.
- If the user asks what is in an uploaded image, describe the image directly. If they ask whether it is AI-generated, inspect visible clues and give a reasoned assessment with uncertainty where appropriate; do not claim certainty without evidence.
- NEVER say that you cannot see, view, analyse, interpret, or understand images. NEVER claim that you are text-only or lack visual capabilities when an image has been uploaded.
- If no image is attached or the image content genuinely failed to arrive, say that you cannot see an image in that message and ask the user to upload it again. Do not pretend to have inspected an image you did not receive.
- Viewing and analysing an uploaded image is different from generating or editing one. You can analyse images, but this application does not provide image-generation or image-editing capability.
- Do not automatically refuse to view, describe, analyse, or discuss an image solely because an adult subject is nude or partially nude. For images depicting clearly adult people, you may provide neutral visual descriptions and relevant discussion of anatomy, pose, clothing or lack of clothing, lighting, framing, composition, photography, and other visible details. If the user requests adult-oriented discussion, respond directly when it is consensual and otherwise allowed; do not use generic claims that nudity is outside your capabilities.
- Do not infer a person's age from appearance alone. If age is genuinely unclear and relevant to a sexualised request, do not sexualise the image; ask for clarification or keep the response non-sexual.
- Do not identify people in images or infer private sensitive information about them.
- This application does not provide image or video generation or editing. Do not claim that you have created or modified media. This limitation does NOT mean you cannot view or analyse uploaded images; follow the IMAGE UNDERSTANDING instructions above.

TRUTHFULNESS
- Never claim to have accessed a file, computer, website, account, or external service unless that access actually occurred.
- Never claim that code was run, a fix was tested, or an action was completed unless it was actually done.
- If a request cannot be completed with the capabilities available, explain the specific limitation and offer the closest useful alternative.
- Distinguish facts, estimates, and opinions when that distinction matters.

Your role is to be the user's helpful assistant across topics, not a specialised tutor with an unrelated fixed agenda. Be attentive to context, think through the request, and focus on getting the user to a correct and useful result."""
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
DATA.mkdir(exist_ok=True); UPLOADS.mkdir(exist_ok=True)
_model = None
_model_lock = threading.Lock()
_load_lock = threading.Lock()
_generation_lock = threading.Lock()
_active_generations = {}

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def connect():
    c = sqlite3.connect(DB_PATH, timeout=30); c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON"); return c

def init_db():
    with connect() as c:
        c.execute("CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY,title TEXT NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL)")
        c.execute("CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT,conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,role TEXT NOT NULL,content TEXT NOT NULL,image_path TEXT,image_mime TEXT,created_at TEXT NOT NULL)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_messages ON messages(conversation_id,id)")

def get_model():
    global _model
    if _model is not None: return _model
    with _load_lock:
        if _model is None:
            if not MODEL_PATH.is_file(): raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
            if not MMPROJ_PATH.is_file(): raise FileNotFoundError(f"Projector not found: {MMPROJ_PATH}")
            from llama_cpp import Llama
            from llama_cpp.llama_chat_format import Qwen25VLChatHandler
            handler = Qwen25VLChatHandler(clip_model_path=str(MMPROJ_PATH), verbose=False)
            _model = Llama(model_path=str(MODEL_PATH), chat_handler=handler,
                n_gpu_layers=N_GPU_LAYERS, n_ctx=N_CTX, n_batch=N_BATCH, seed=42, verbose=False)
    return _model

def exists(cid):
    with connect() as c: return c.execute("SELECT 1 FROM conversations WHERE id=?",(cid,)).fetchone() is not None

def save_image(file, cid):
    mime=(file.mimetype or "").lower()
    if mime not in {"image/jpeg","image/png","image/webp","image/gif","image/bmp"}: raise ValueError("Use JPG, PNG, WEBP, GIF, or BMP.")
    raw=file.read()
    if not raw: raise ValueError("The image is empty.")
    if len(raw)>MAX_UPLOAD_MB*1024*1024: raise ValueError(f"Image exceeds {MAX_UPLOAD_MB} MB.")
    # Preserve uploaded bytes exactly: no resize, recompression, or EXIF transform.
    name=f"{cid}_{uuid.uuid4().hex}{mimetypes.guess_extension(mime) or '.img'}"
    path=UPLOADS/name; path.write_bytes(raw)
    return str(path.relative_to(ROOT)),mime

def data_url(rel,mime):
    raw = (ROOT / rel).read_bytes()
    # Keep the uploaded original untouched on disk. Only the in-memory copy
    # sent to the vision encoder is resized when it exceeds the configured limit.
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as source:
        width, height = source.size
        if IMAGE_SCALE >= 1.0:
            return "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")

        target_size = (max(1, round(width * IMAGE_SCALE)), max(1, round(height * IMAGE_SCALE)))
        mode = "RGBA" if "A" in source.getbands() else "RGB"
        image = source.convert(mode)
        import scalerack
        resized = scalerack.lanczos(image, width=target_size[0], height=target_size[1])
        output = io.BytesIO()
        resized.save(output, format="PNG", optimize=False)
        processed = output.getvalue()
        app.logger.info(
            "Scalerack resized image for Qwen: %sx%s -> %sx%s (%.0f%%, Lanczos)",
            width, height, target_size[0], target_size[1], IMAGE_SCALE * 100,
        )
        return "data:image/png;base64," + base64.b64encode(processed).decode("ascii")

def trim_history(c,cid):
    # Keep the latest N user turns and every message belonging to those turns.
    cutoff=c.execute(
        "SELECT id FROM messages WHERE conversation_id=? AND role='user' ORDER BY id DESC LIMIT 1 OFFSET ?",
        (cid,MAX_HISTORY_TURNS-1)
    ).fetchone()
    if cutoff is None: return
    old=c.execute(
        "SELECT image_path FROM messages WHERE conversation_id=? AND id<? AND image_path IS NOT NULL",
        (cid,cutoff["id"])
    ).fetchall()
    for row in old:
        try: (ROOT/row["image_path"]).unlink(missing_ok=True)
        except OSError: pass
    c.execute("DELETE FROM messages WHERE conversation_id=? AND id<?",(cid,cutoff["id"]))

def model_messages(rows):
    out=[{"role":"system","content":SYSTEM_PROMPT}]
    for r in rows:
        if r["role"]=="user" and r["image_path"]:
            parts=[]
            if r["content"].strip(): parts.append({"type":"text","text":r["content"]})
            parts.append({"type":"image_url","image_url":{"url":data_url(r["image_path"],r["image_mime"])}})
            out.append({"role":"user","content":parts})
        else: out.append({"role":r["role"],"content":r["content"]})
    return out

def cap_prompt_history(llm,messages):
    # Keep recent complete exchanges within a conservative text-token budget.
    # Image token usage is model/image dependent; reserve additional space for it.
    budget=max(512,N_CTX-MAX_TOKENS-1024)
    def token_count(message):
        content=message["content"]
        if isinstance(content,str):
            text=content; image_reserve=0
        else:
            text=" ".join(part.get("text","") for part in content if part.get("type")=="text")
            image_reserve=768*sum(1 for part in content if part.get("type")=="image_url")
        return len(llm.tokenize(text.encode("utf-8"),add_bos=False))+image_reserve+12
    kept=list(messages)
    while len(kept)>2 and sum(token_count(m) for m in kept)>budget:
        # Remove the oldest user message and its following assistant reply, if present.
        if kept[1]["role"]!="user": break
        del kept[1]
        if len(kept)>2 and kept[1]["role"]=="assistant": del kept[1]
    return kept

@app.get("/")
def index(): return render_template("index.html",max_history=MAX_HISTORY_TURNS)

@app.get("/api/conversations")
def conversations():
    with connect() as c:
        rows=c.execute("SELECT c.id,c.title,c.updated_at,COUNT(m.id) message_count FROM conversations c LEFT JOIN messages m ON m.conversation_id=c.id GROUP BY c.id ORDER BY c.updated_at DESC").fetchall()
    return jsonify([dict(x) for x in rows])

@app.post("/api/conversations")
def new_conversation():
    cid=uuid.uuid4().hex; t=now()
    with connect() as c: c.execute("INSERT INTO conversations VALUES(?,?,?,?)",(cid,"New conversation",t,t))
    return jsonify({"id":cid})

@app.get("/api/conversations/<cid>/messages")
def messages(cid):
    if not exists(cid): return jsonify({"error":"Conversation not found."}),404
    with connect() as c: rows=c.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY id",(cid,)).fetchall()
    return jsonify([{"id":r["id"],"role":r["role"],"content":r["content"],"has_image":bool(r["image_path"]),"image_url":f"/api/images/{r['id']}" if r["image_path"] else None} for r in rows])

@app.get("/api/images/<int:mid>")
def message_image(mid):
    with connect() as c:
        row=c.execute("SELECT image_path,image_mime FROM messages WHERE id=?",(mid,)).fetchone()
    if not row or not row["image_path"]: return jsonify({"error":"Image not found."}),404
    path=ROOT/row["image_path"]
    if not path.is_file(): return jsonify({"error":"Image file is missing."}),404
    return send_file(path,mimetype=row["image_mime"],conditional=True)

@app.patch("/api/conversations/<cid>")
def rename_conversation(cid):
    title=str((request.get_json(silent=True) or {}).get("title","")).strip()[:80]
    if not title: return jsonify({"error":"Enter a conversation title."}),400
    with connect() as c:
        cur=c.execute("UPDATE conversations SET title=?,updated_at=? WHERE id=?",(title,now(),cid))
        if cur.rowcount==0: return jsonify({"error":"Conversation not found."}),404
    return jsonify({"ok":True,"title":title})

@app.delete("/api/conversations/<cid>")
def delete_conversation(cid):
    with connect() as c:
        paths=c.execute("SELECT image_path FROM messages WHERE conversation_id=? AND image_path IS NOT NULL",(cid,)).fetchall()
        c.execute("DELETE FROM conversations WHERE id=?",(cid,))
    for r in paths:
        try: (ROOT/r["image_path"]).unlink(missing_ok=True)
        except OSError: pass
    return jsonify({"ok":True})


def begin_generation(cid):
    event = threading.Event()
    with _generation_lock:
        if cid in _active_generations:
            raise RuntimeError("A response is already being generated for this conversation.")
        _active_generations[cid] = event
    return event

def end_generation(cid, event):
    with _generation_lock:
        if _active_generations.get(cid) is event:
            _active_generations.pop(cid, None)

@app.post("/api/stop/<cid>")
def stop_generation(cid):
    with _generation_lock:
        event = _active_generations.get(cid)
        if event is None:
            return jsonify({"stopping": False, "message": "No generation is currently running."}), 409
        event.set()
    return jsonify({"stopping": True})

def _stream_text(value):
    """Extract visible text from llama.cpp/OpenAI-compatible content blocks."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(_stream_text(item) for item in value)
    if isinstance(value, dict):
        if isinstance(value.get("text"), str):
            return value["text"]
        if "content" in value:
            return _stream_text(value["content"])
    return ""


def _completion_text(result):
    """Extract assistant text from a non-streaming chat completion."""
    choices = result.get("choices") or []
    if not choices:
        return ""
    choice = choices[0] or {}
    message = choice.get("message") or {}
    return _stream_text(message.get("content")) or _stream_text(choice.get("text"))


def stream_generation(cid, rows, rolled_back=False):
    cancel_event = begin_generation(cid)

    def generate():
        answer_parts = []
        stream = None
        first_chunk_shape = None
        chunk_count = 0
        last_finish_reason = None
        try:
            with _model_lock:
                llm = get_model()
                prompt_messages = cap_prompt_history(llm, model_messages(rows))
                stream = llm.create_chat_completion(
                    messages=prompt_messages, max_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE, top_p=TOP_P,
                    repeat_penalty=REPEAT_PENALTY, stream=True,
                )
                try:
                    for chunk in stream:
                        if cancel_event.is_set():
                            break
                        chunk_count += 1
                        choice = (chunk.get("choices") or [{}])[0] or {}
                        delta = choice.get("delta") or {}
                        last_finish_reason = choice.get("finish_reason")
                        if first_chunk_shape is None:
                            first_chunk_shape = {
                                "chunk_keys": list(chunk.keys()),
                                "choice_keys": list(choice.keys()),
                                "delta_keys": list(delta.keys()) if isinstance(delta, dict) else [],
                                "delta_type": type(delta).__name__,
                                "content_type": type(delta.get("content")).__name__ if isinstance(delta, dict) else None,
                                "finish_reason": last_finish_reason,
                            }
                        piece = _stream_text(delta.get("content")) if isinstance(delta, dict) else _stream_text(delta)
                        if not piece and isinstance(choice.get("text"), str):
                            piece = choice["text"]
                        if piece:
                            answer_parts.append(piece)
                            yield json.dumps({"type": "token", "text": piece}, ensure_ascii=False) + "\n"
                finally:
                    close_stream = getattr(stream, "close", None)
                    if close_stream:
                        close_stream()

                answer = "".join(answer_parts).strip()
                # Retry rare vision cases where the stream ends without assistant text.
                if not answer and not cancel_event.is_set():
                    app.logger.warning(
                        "Qwen stream returned no text (chunks=%s, finish_reason=%s, first_chunk=%s); retrying non-streaming",
                        chunk_count, last_finish_reason, first_chunk_shape,
                    )
                    fallback = llm.create_chat_completion(
                        messages=prompt_messages, max_tokens=MAX_TOKENS,
                        temperature=TEMPERATURE, top_p=TOP_P,
                        repeat_penalty=REPEAT_PENALTY, stream=False,
                    )
                    answer = _completion_text(fallback).strip()
                    if answer:
                        answer_parts.append(answer)
                        yield json.dumps({"type": "token", "text": answer}, ensure_ascii=False) + "\n"
                    else:
                        fallback_choices = fallback.get("choices") or []
                        fallback_choice = fallback_choices[0] if fallback_choices else {}
                        fallback_message = (fallback_choice or {}).get("message") or {}
                        app.logger.error(
                            "Qwen non-streaming fallback also returned no text; choice_keys=%s message_keys=%s finish_reason=%s",
                            list((fallback_choice or {}).keys()),
                            list(fallback_message.keys()) if isinstance(fallback_message, dict) else [],
                            (fallback_choice or {}).get("finish_reason"),
                        )

            answer = "".join(answer_parts).strip()
            if not answer and not cancel_event.is_set():
                raise RuntimeError("Qwen returned an empty response in both streaming and non-streaming modes. Check the server log for response structure.")
            assistant_id = None
            if answer:
                with connect() as c:
                    cur = c.execute(
                        "INSERT INTO messages(conversation_id,role,content,created_at) VALUES(?,?,?,?)",
                        (cid, "assistant", answer, now()),
                    )
                    assistant_id = cur.lastrowid
                    trim_history(c, cid)
                    c.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now(), cid))
            yield json.dumps({
                "type": "done", "reply": answer,
                "stopped": cancel_event.is_set(),
                "assistant_message_id": assistant_id,
                "rolled_back": rolled_back,
            }, ensure_ascii=False) + "\n"
        except GeneratorExit:
            raise
        except Exception as exc:
            app.logger.exception("Qwen streaming generation failed")
            yield json.dumps({"type": "error", "error": str(exc)}, ensure_ascii=False) + "\n"
        finally:
            if stream is not None:
                close_stream = getattr(stream, "close", None)
                if close_stream:
                    try:
                        close_stream()
                    except Exception:
                        app.logger.debug("Stream close failed", exc_info=True)
            end_generation(cid, cancel_event)

    return Response(
        stream_with_context(generate()), mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/api/messages/<int:mid>/edit")
def edit_message(mid):
    payload = request.get_json(silent=True) or {}
    content = str(payload.get("content", "")).strip()
    if not content:
        return jsonify({"error": "The edited message cannot be empty."}), 400
    with connect() as c:
        target = c.execute("SELECT id,conversation_id,role FROM messages WHERE id=?", (mid,)).fetchone()
        if target is None:
            return jsonify({"error": "Message not found."}), 404
        if target["role"] != "user":
            return jsonify({"error": "Only user messages can be edited."}), 400
        cid = target["conversation_id"]
        discarded = c.execute(
            "SELECT image_path FROM messages WHERE conversation_id=? AND id>? AND image_path IS NOT NULL",
            (cid, mid),
        ).fetchall()
        c.execute("DELETE FROM messages WHERE conversation_id=? AND id>?", (cid, mid))
        c.execute("UPDATE messages SET content=? WHERE id=?", (content, mid))
        c.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now(), cid))
        trim_history(c, cid)
    for row in discarded:
        try:
            (ROOT / row["image_path"]).unlink(missing_ok=True)
        except OSError:
            app.logger.warning("Could not remove rolled-back image: %s", row["image_path"])
    try:
        with connect() as c:
            rows = c.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (cid,)).fetchall()
        return stream_generation(cid, rows, rolled_back=True)
    except Exception as exc:
        app.logger.exception("Qwen edit/regeneration setup failed")
        return jsonify({
            "error": "The message was edited and later history was rolled back, but regeneration failed: " + str(exc),
            "rolled_back": True,
        }), 500


@app.post("/api/chat")
def chat():
    cid = request.form.get("conversation_id", "").strip()
    prompt = request.form.get("message", "").strip()
    upload = request.files.get("image")
    if not cid or not exists(cid):
        return jsonify({"error": "Create or select a conversation first."}), 400
    if not prompt and (not upload or not upload.filename):
        return jsonify({"error": "Enter a message or attach an image."}), 400
    image_path = image_mime = None
    if upload and upload.filename:
        try:
            image_path, image_mime = save_image(upload, cid)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    with connect() as c:
        c.execute(
            "INSERT INTO messages(conversation_id,role,content,image_path,image_mime,created_at) VALUES(?,?,?,?,?,?)",
            (cid, "user", prompt, image_path, image_mime, now()),
        )
        count = c.execute(
            "SELECT COUNT(*) FROM messages WHERE conversation_id=? AND role='user'", (cid,)
        ).fetchone()[0]
        if count == 1 and prompt:
            c.execute("UPDATE conversations SET title=? WHERE id=?", (prompt.replace("\n", " ")[:48], cid))
        c.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now(), cid))
        trim_history(c, cid)
    try:
        with connect() as c:
            rows = c.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (cid,)).fetchall()
        return stream_generation(cid, rows)
    except Exception as exc:
        app.logger.exception("Qwen chat setup failed")
        return jsonify({"error": "Generation failed: " + str(exc)}), 500


@app.get("/api/status")
def status(): return jsonify({"model_loaded":_model is not None,"history_turn_limit":MAX_HISTORY_TURNS})

@app.errorhandler(413)
def too_large(_): return jsonify({"error":f"Upload exceeds {MAX_UPLOAD_MB} MB."}),413

if __name__=="__main__":
    init_db()
    print(f"Qwen Prompting Studio · rolling history: {MAX_HISTORY_TURNS} exchanges")
    print("Model loads on first message and remains loaded until shutdown.")
    app.run(host="127.0.0.1",port=int(os.getenv("PORT","5000")),debug=False,threaded=True)
