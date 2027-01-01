"""Công cụ web cục bộ kiểm chứng 407 nhãn ngoại hình (chế độ mù + phím tắt 1 tay).

Sử dụng:
    python tools/review_attributes.py              # Mở giao diện tại http://127.0.0.1:5055
    python tools/review_attributes.py --report     # Xuất tỷ lệ đồng thuận & Cohen's kappa
    python tools/review_attributes.py --apply      # Áp dụng nhãn đã duyệt và đánh giá lại
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flask import Flask, jsonify, render_template_string, request, send_file
import pandas as pd

from petlens import appearance as ap, attribute_audit as aa

HTML_PAGE = r"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <title>PetLens · Kiểm chứng 407 nhãn ngoại hình</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f1f5f9; }
    header { display: flex; gap: 16px; align-items: center; justify-content: space-between; padding: 12px 20px; background: #1e293b; border-bottom: 1px solid #334155; }
    .controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    select, input, button { background: #0f172a; color: #f1f5f9; border: 1px solid #475569; border-radius: 8px; padding: 6px 10px; font-size: 13px; cursor: pointer; }
    button.primary { background: #2563eb; border-color: #2563eb; font-weight: 600; }
    button.active { background: #16a34a; border-color: #16a34a; font-weight: 600; }
    main { display: grid; grid-template-columns: 1fr 420px; gap: 20px; padding: 20px; max-width: 1280px; margin: 0 auto; height: calc(100vh - 64px); }
    .viewer { display: flex; flex-direction: column; align-items: center; justify-content: center; background: #020617; border-radius: 12px; border: 1px solid #334155; padding: 12px; overflow: hidden; }
    .viewer img { max-width: 100%; max-height: 72vh; object-fit: contain; border-radius: 8px; }
    .panel { background: #1e293b; border-radius: 12px; border: 1px solid #334155; padding: 16px; display: flex; flex-direction: column; gap: 14px; overflow-y: auto; }
    .group label { display: block; font-size: 12px; color: #94a3b8; margin-bottom: 6px; font-weight: 600; text-transform: uppercase; }
    .btns { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
    .btns button { padding: 10px 6px; font-size: 13px; }
    .meta { font-size: 13px; color: #cbd5e1; line-height: 1.5; }
    .ai-box { background: #0f172a; border: 1px dashed #64748b; border-radius: 8px; padding: 10px; font-size: 12px; color: #e2e8f0; }
    .hint { font-size: 12px; color: #94a3b8; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; background: #334155; margin-right: 6px; }
    .badge.ok { background: #166534; }
    .badge.warn { background: #b45309; }
  </style>
</head>
<body>
  <header>
    <div>
      <strong>PetLens · Kiểm chứng 407 nhãn</strong>
      <span id="progress" class="badge">0/407</span>
    </div>
    <div class="controls">
      <select id="filter">
        <option value="unreviewed">Chưa duyệt</option>
        <option value="priority">Ưu tiên nghi lệch</option>
        <option value="test">Tập test (61)</option>
        <option value="val_model">Tập val (61)</option>
        <option value="train_model">Tập train (285)</option>
        <option value="unclear">Ảnh AI chưa rõ (có gợi ý)</option>
        <option value="all">Tất cả</option>
      </select>
      <input id="reviewer" placeholder="Tên người duyệt" value="human" style="width:120px">
      <button id="toggle-ai" title="Phím H">Hiện nhãn AI (H)</button>
    </div>
  </header>
  <main>
    <div class="viewer">
      <img id="photo" alt="Pet image">
      <div class="meta" id="img-meta" style="margin-top:8px"></div>
    </div>
    <div class="panel">
      <div class="group">
        <label>1. Dáng tai (1 = Rủ · 2 = Dựng · 3 = Khó rõ)</label>
        <div class="btns" data-trait="ear_shape">
          <button data-val="drooping">[1] Rủ</button>
          <button data-val="upright">[2] Dựng</button>
          <button data-val="unclear">[3] Khó rõ</button>
        </div>
      </div>
      <div class="group">
        <label>2. Độ dài lông (Q = Ngắn · W = Dài · E = Khó rõ)</label>
        <div class="btns" data-trait="coat_length">
          <button data-val="short">[Q] Ngắn</button>
          <button data-val="long">[W] Dài</button>
          <button data-val="unclear">[E] Khó rõ</button>
        </div>
      </div>
      <div class="group">
        <label>3. Mảng lông trắng (A = Không · S = Có · D = Khó rõ)</label>
        <div class="btns" data-trait="white_patch">
          <button data-val="no">[A] Không</button>
          <button data-val="yes">[S] Có</button>
          <button data-val="unclear">[D] Khó rõ</button>
        </div>
      </div>
      <div class="group">
        <label>Ghi chú (tùy chọn)</label>
        <input id="note" style="width:100%" placeholder="Lý do khó xác định, ngược sáng...">
      </div>
      <div class="ai-box" id="ai-box" hidden></div>
      <div style="display:flex; gap:8px; margin-top:auto">
        <button id="prev" style="flex:1">← Trước</button>
        <button id="save-next" class="primary" style="flex:2">Lưu & Tiếp (Enter)</button>
      </div>
      <div class="hint" id="status">Mặc định bật chế độ mù (ẩn nhãn AI) để tránh thiên lệch neo giữ.</div>
    </div>
  </main>
<script>
let items = [], idx = 0, showAI = false;
let state = { ear_shape: "", coat_length: "", white_patch: "" };
const $ = id => document.getElementById(id);

async function loadItems() {
  const f = $("filter").value;
  const r = await fetch("/api/items?filter=" + encodeURIComponent(f));
  const data = await r.json();
  items = data.items;
  $("progress").textContent = `${data.reviewed}/${data.total}`;
  idx = 0;
  render();
}

function render() {
  showAI = false;
  renderAI();
  if (!items.length) {
    $("img-meta").textContent = "Không còn ảnh trong bộ lọc này.";
    $("photo").src = "";
    return;
  }
  const it = items[idx];
  $("photo").src = "/image/" + encodeURIComponent(it.image_id);
  const doneBadge = it.reviewed ? `<span class="badge ok">Đã duyệt</span>` : `<span class="badge warn">Chưa duyệt</span>`;
  $("img-meta").innerHTML = `${doneBadge} · Ảnh ${idx+1}/${items.length}`;
  state = {
    ear_shape: it.ear_shape_human || "",
    coat_length: it.coat_length_human || "",
    white_patch: it.white_patch_human || "",
  };
  $("note").value = it.note || "";
  syncBtns();
}

function syncBtns() {
  document.querySelectorAll(".btns").forEach(g => {
    const t = g.dataset.trait;
    g.querySelectorAll("button").forEach(b => b.classList.toggle("active", b.dataset.val === state[t]));
  });
}

async function renderAI() {
  $("ai-box").hidden = !showAI;
  $("toggle-ai").textContent = showAI ? "Ẩn nhãn AI (H)" : "Hiện nhãn AI (H)";
  if (!showAI || !items.length) return;
  const it = items[idx];
  $("ai-box").textContent = "Đang tải…";
  const resp = await fetch("/api/reveal/" + encodeURIComponent(it.image_id), {method: "POST"});
  const ai = await resp.json();
  if (!showAI || items[idx] !== it) return;
  $("ai-box").textContent = resp.ok
    ? `Có gợi ý · Tai: ${ai.ear_shape} · Lông: ${ai.coat_length} · Trắng: ${ai.white_patch} · ${ai.flags}`
    : ai.error;
}

async function saveAndNext() {
  if (!items.length) return;
  if (!state.ear_shape || !state.coat_length || !state.white_patch) {
    $("status").textContent = "Hãy chọn đủ cả 3 đặc điểm trước khi lưu.";
    return;
  }
  const it = items[idx];
  const resp = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_id: it.image_id,
      ear_shape_human: state.ear_shape,
      coat_length_human: state.coat_length,
      white_patch_human: state.white_patch,
      blind_mode: !showAI && $("filter").value !== "unclear",
      reviewer: $("reviewer").value || "human",
      note: $("note").value || "",
    }),
  });
  const res = await resp.json();
  if (!resp.ok) { $("status").textContent = res.error; return; }
  Object.assign(it, {
    ear_shape_human: state.ear_shape, coat_length_human: state.coat_length,
    white_patch_human: state.white_patch, note: $("note").value || "", reviewed: true,
  });
  $("progress").textContent = `${res.reviewed}/${res.total}`;
  $("status").textContent = res.blind_mode ? "Đã lưu lượt mù." : "Đã lưu lượt có gợi ý.";
  if (idx < items.length - 1) { idx++; render(); } else { render(); }
}

document.querySelectorAll(".btns button").forEach(b => {
  b.onclick = () => { state[b.parentElement.dataset.trait] = b.dataset.val; syncBtns(); };
});
$("filter").onchange = loadItems;
$("toggle-ai").onclick = () => { showAI = !showAI; renderAI(); };
$("prev").onclick = () => { if (idx > 0) { idx--; render(); } };
$("save-next").onclick = saveAndNext;

document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  const k = e.key.toLowerCase();
  const map = {
    "1": ["ear_shape", "drooping"], "2": ["ear_shape", "upright"], "3": ["ear_shape", "unclear"],
    "q": ["coat_length", "short"], "w": ["coat_length", "long"], "e": ["coat_length", "unclear"],
    "a": ["white_patch", "no"], "s": ["white_patch", "yes"], "d": ["white_patch", "unclear"],
  };
  if (map[k]) { state[map[k][0]] = map[k][1]; syncBtns(); }
  else if (k === "h") { showAI = !showAI; renderAI(); }
  else if (k === "enter" || e.key === "ArrowRight") { e.preventDefault(); saveAndNext(); }
  else if (e.key === "ArrowLeft") { if (idx > 0) { idx--; render(); } }
});

loadItems();
</script>
</body>
</html>"""


def create_app(triage_path: Path | None = None, audit_path: Path | None = None) -> Flask:
    app = Flask(__name__)
    t_path = triage_path or (aa.AUDIT_OUT / "triage.csv")
    h_path = audit_path or aa.HUMAN_AUDIT_PATH
    seen_path = h_path.with_suffix(".seen")
    seen = set(seen_path.read_text(encoding="utf-8").splitlines()) if seen_path.exists() else set()

    def _load_merged() -> pd.DataFrame:
        if t_path.is_file():
            base = pd.read_csv(t_path, keep_default_na=False)
        else:
            attrs = pd.read_csv(aa.ATTR_PATH, keep_default_na=False)
            imgs = pd.read_csv(ap.DATA / "images.csv", usecols=["image_id", "raw_path", "breed", "species"], keep_default_na=False)
            sp = pd.read_csv(aa.DEFAULT_SPLITS, usecols=["image_id", "role"], keep_default_na=False)
            base = attrs.merge(imgs, on="image_id", how="left").merge(sp, on="image_id", how="left")
            base["priority_score"] = 0.0
            base["flags"] = ""
        human = aa.load_human_audit(h_path)
        if len(human):
            merged = base.merge(human, on="image_id", how="left")
        else:
            merged = base.copy()
            for col in aa.HUMAN_COLS[1:]:
                merged[col] = ""
        merged = merged.fillna("")
        merged["reviewed"] = (
            merged["ear_shape_human"].ne("")
            & merged["coat_length_human"].ne("")
            & merged["white_patch_human"].ne("")
        )
        return merged

    @app.get("/")
    def index():
        return render_template_string(HTML_PAGE)

    @app.get("/image/<image_id>")
    def image(image_id):
        df = _load_merged()
        m = df[df["image_id"] == image_id]
        if m.empty:
            return jsonify(error="Không tìm thấy ảnh"), 404
        path = ROOT / str(m.iloc[0]["raw_path"])
        return send_file(path)

    @app.get("/api/items")
    def api_items():
        flt = request.args.get("filter", "priority")
        df = _load_merged()
        total = len(df)
        reviewed = int(df["reviewed"].sum())
        if flt == "unreviewed":
            sub = df[~df["reviewed"]].sample(frac=1, random_state=42)
        elif flt in ("test", "val_model", "train_model"):
            sub = df[df["role"] == flt]
        elif flt == "unclear":
            sub = df[(df["ear_shape"] == "unclear") | (df["coat_length"] == "unclear") | (df["white_patch"] == "unclear")]
        elif flt == "priority":
            sub = df.sort_values(["reviewed", "priority_score", "image_id"], ascending=[True, False, True])
        else:
            sub = df
        cols = ["image_id", "reviewed", "note", *(f"{k}_human" for k in ap.TRAITS)]
        return jsonify(total=total, reviewed=reviewed, items=sub[cols].to_dict(orient="records"))

    @app.post("/api/reveal/<image_id>")
    def reveal(image_id):
        df = _load_merged()
        row = df[df.image_id == image_id]
        if row.empty:
            return jsonify(error="Không tìm thấy ảnh"), 404
        if image_id not in seen:
            with seen_path.open("a", encoding="utf-8") as f:
                f.write(image_id + "\n")
            seen.add(image_id)
        return jsonify(row.iloc[0][[*ap.TRAITS, "flags"]].to_dict())

    @app.post("/api/save")
    def api_save():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Cần bản ghi JSON"), 400
        img_id = str(payload.get("image_id", ""))
        if not img_id:
            return jsonify(error="Thiếu image_id"), 400
        df = _load_merged()
        item = df[df.image_id == img_id]
        if item.empty:
            return jsonify(error="Không tìm thấy ảnh"), 404
        blind = (payload.get("blind_mode") is True and img_id not in seen
                 and str(item.iloc[0].blind_mode).lower() in ("", "true"))
        for trait, (neg, pos) in ap.TRAITS.items():
            val = payload.get(f"{trait}_human", "")
            if val not in (neg, pos, "unclear"):
                return jsonify(error=f"Giá trị {trait}_human không hợp lệ: {val}"), 400
        record = {
            "image_id": img_id,
            "ear_shape_human": payload["ear_shape_human"],
            "coat_length_human": payload["coat_length_human"],
            "white_patch_human": payload["white_patch_human"],
            "blind_mode": str(blind),
            "reviewer": str(payload.get("reviewer", "human")),
            "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": str(payload.get("note", "")),
        }
        aa.save_human_record(record, h_path)
        df = _load_merged()
        return jsonify(status="saved", total=len(df), reviewed=int(df["reviewed"].sum()), blind_mode=blind)

    @app.get("/api/stats")
    def api_stats():
        ai_df = pd.read_csv(aa.ATTR_PATH, keep_default_na=False)
        hu_df = aa.load_human_audit(h_path)
        return jsonify(aa.cohen_kappa_summary(ai_df, hu_df))

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Xuất báo cáo Cohen's kappa")
    parser.add_argument("--apply", action="store_true", help="Áp dụng nhãn người duyệt và huấn luyện/chấm lại 3 đầu Logistic")
    parser.add_argument("--port", type=int, default=5055)
    args = parser.parse_args()
    if args.report:
        aa.write_human_report()
        return
    if args.apply:
        aa.apply_verified_attributes()
        return
    if not (aa.AUDIT_OUT / "triage.csv").is_file():
        print("Chưa có triage.csv — đang chạy sàng lọc tự động trước khi mở giao diện...")
        aa.run_auto_triage()
    app = create_app()
    print(f"Mở công cụ kiểm chứng tại http://127.0.0.1:{args.port}")
    app.run(host="127.0.0.1", port=args.port, threaded=False)


if __name__ == "__main__":
    main()
