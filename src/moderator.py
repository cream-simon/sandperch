"""댓글 → 악성 점수·단계. 로컬 시험용 CLI 와 간단한 HTTP API 를 한 파일에 둔다.

  python -I src/moderator.py demo
  python -I src/moderator.py serve [--port 8000]     # POST /moderate {"comments": ["...", ...]}
단계: show(표시) / review(검토 보류) / hide(자동 숨김). 임계값은 config/thresholds.json(없으면 모델 폴더의 thresholds.json)의 잠정값.
"""
import json, sys, argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "models/kc_full"


class Moderator:
    def __init__(self, model_dir=MODEL_DIR, review=None, hide=None):
        import os
        cfg = "config/thresholds.json"
        th = json.load(open(cfg if os.path.exists(cfg) else f"{model_dir}/thresholds.json"))
        self.review = th["review_hold"] if review is None else review
        self.hide = th["auto_hide"] if hide is None else hide
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.dev).eval()

    def action(self, s):
        return "hide" if s >= self.hide else "review" if s >= self.review else "show"

    @torch.no_grad()
    def score(self, texts, bs=128):
        out = np.zeros(len(texts), dtype=np.float32)
        order = np.argsort([len(t) for t in texts])
        for i in range(0, len(texts), bs):
            j = order[i:i + bs]
            enc = self.tok([texts[k] for k in j], truncation=True, max_length=96, padding=True, return_tensors="pt")
            with torch.autocast(self.dev, dtype=torch.bfloat16, enabled=self.dev == "cuda"):
                lg = self.model(**{k: v.to(self.dev) for k, v in enc.items()}).logits.squeeze(-1).float()
            out[j] = torch.sigmoid(lg).cpu().numpy()
        return out

    def moderate(self, texts):
        return [{"text": t, "score": round(float(s), 3), "action": self.action(s)}
                for t, s in zip(texts, self.score(texts))]


DEMO = ["닭가슴살 샀는데 맛있어요", "더우면 벗어", "영상 잘 봤습니다 응원해요", "ㅋㅋㅋㅋ 이거 개웃기네",
        "너 같은 건 얼굴 보기도 싫다 꺼져", "이런 걸 영상이라고 올리냐 한심하다", "구독자 수준 알만하네 ㅋㅋ",
        "편집 진짜 잘하시네요", "여자가 운전하니까 저렇지", "죽어라 진짜"]


def serve(m, port):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/moderate":
                return self.send_error(404)
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 1_000_000:
                    return self.send_error(413)
                body = json.loads(self.rfile.read(n))
                c = body["comments"]
                assert isinstance(c, list) and len(c) <= 500 and all(isinstance(x, str) for x in c)
            except Exception:
                return self.send_error(400, "bad body; expected {comments: [str, ...]} max 500")
            data = json.dumps(m.moderate(c), ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    print(f"listening on 127.0.0.1:{port}", flush=True)  # 로컬 전용
    HTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["demo", "serve"])
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    m = Moderator()
    if a.cmd == "demo":
        for r in m.moderate(DEMO):
            print(f"{r['action']:6s} {r['score']:.3f}  {r['text']}")
    else:
        serve(m, a.port)
