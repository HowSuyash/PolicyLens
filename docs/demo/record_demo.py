"""Record the 1-2 minute demo video of the running app (Playwright + ffmpeg).

    # 1. start the app on a demo library (PDF handbook, PDF guidelines, Word policy)
    uvicorn app.main:app --port 8765
    # 2. record
    python docs/demo/record_demo.py --url http://localhost:8765

Captions are drawn inside the page, so no video editing is needed. Waiting for the
local LLM is real; those stretches are sped up 5x in the final video and labelled
"sped up" on screen. Also saves report screenshots to docs/screenshots/.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
SHOTS = HERE.parent / "screenshots"
SPEED = 5.0

CAPTION_JS = """
(text) => {
  let el = document.getElementById('__cap');
  if (!el) {
    el = document.createElement('div');
    el.id = '__cap';
    el.style.cssText = 'position:fixed;left:50%;bottom:26px;transform:translateX(-50%);z-index:99999;' +
      'max-width:80%;padding:12px 20px;border-radius:10px;background:rgba(20,20,22,.92);color:#fff;' +
      'font:600 19px/1.35 system-ui,Segoe UI,sans-serif;text-align:center;box-shadow:0 6px 24px rgba(0,0,0,.35);' +
      'border:1px solid rgba(255,255,255,.18);pointer-events:none';
    document.body.appendChild(el);
  }
  el.innerHTML = text;
  el.style.display = text ? 'block' : 'none';
}
"""


class Recorder:
    def __init__(self, page):
        self.page = page
        self.t0 = time.monotonic()
        self.fast: list[tuple[float, float]] = []  # (start, end) seconds to speed up

    def now(self):
        return time.monotonic() - self.t0

    def cap(self, text):
        self.page.evaluate(CAPTION_JS, text)

    def hold(self, s):
        self.page.wait_for_timeout(int(s * 1000))

    def ask(self, question, wait_caption):
        self.page.click("#input")
        self.page.keyboard.type(question, delay=40)
        self.hold(0.6)
        n = self.page.locator(".msg-bot").count()
        self.page.keyboard.press("Enter")
        self.hold(1.5)
        self.cap(wait_caption + " <span style='opacity:.6;font-weight:400'>(waiting for the local LLM, sped up)</span>")
        start = self.now()
        # done (or failed): the new answer's orb stops pulsing
        self.page.wait_for_function(
            f"(() => {{ const m = document.querySelectorAll('.msg-bot'); return m.length > {n} && "
            f"!m[m.length - 1].querySelector('.orb.pulsing'); }})()", timeout=300_000)
        self.fast.append((start, self.now()))
        self.hold(0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8765")
    ap.add_argument("--out", default=str(HERE / "PolicyLens_demo.mp4"))
    args = ap.parse_args()
    raw_dir = HERE / "_raw"
    shutil.rmtree(raw_dir, ignore_errors=True)
    SHOTS.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1440, "height": 860}, color_scheme="dark",
                                  record_video_dir=str(raw_dir), record_video_size={"width": 1440, "height": 860})
        page = ctx.new_page()
        r = Recorder(page)
        page.goto(args.url)
        page.wait_for_selector("#docList .doc-card")
        page.wait_for_function("document.querySelectorAll('#docList .doc-card').length >= 3")
        r.hold(1)

        r.cap("PolicyLens: RAG-based Document Q&amp;A (Project 72). Runs fully offline, no API keys")
        r.hold(4)
        r.cap("The library holds PDF <b>and Word</b> documents, indexed by their own section structure")
        r.hold(2.5)
        page.locator("#docList .doc-card", has_text="Asset").locator("button[data-act=outline]").click()
        r.hold(4)
        page.screenshot(path=str(SHOTS / "word-document-structure.png"))
        page.keyboard.press("Escape")
        r.hold(0.8)

        r.cap("Question about the Word policy")
        r.ask("What happens if I lose my company laptop?",
              "Understand → hybrid search (vectors + BM25) → rerank → grounded answer")
        r.cap("Every claim is cited. Clicking a citation opens the exact clause, highlighted on the page")
        r.hold(2.5)
        page.locator(".msg-bot").last.locator(".answer .cite").first.click()
        page.wait_for_selector("#panePage img", timeout=30_000)
        r.hold(4.5)
        page.screenshot(path=str(SHOTS / "word-answer-with-highlight.png"))

        page.click("#newChat")
        r.hold(0.8)
        r.cap("Questions can be in Hinglish, in everyday words: 'pen drive' is matched to the policy's 'USB drive'")
        r.ask("Kya main pen drive mein company ka data rakh sakta hoon?",
              "Detecting Hinglish, translating, adding policy vocabulary, searching")
        r.hold(4.5)

        page.click("#newChat")
        r.hold(0.8)
        r.cap("Out of scope? It refuses instead of guessing")
        r.ask("What is Acme's share price target for next year?", "Searching the policies")
        r.hold(4)

        r.cap("Conflict scanner: rules that contradict each other across documents")
        page.click("#openConflicts")
        r.hold(4)
        page.mouse.wheel(0, 500)
        r.hold(3)
        page.keyboard.press("Escape")
        r.hold(0.8)

        r.cap("Evaluation built in: 100% answer accuracy, citations and refusals on a 27-question gold set")
        page.click("#openInsights")
        r.hold(5.5)
        page.keyboard.press("Escape")
        r.cap("Python · FastAPI · ChromaDB + BM25 · bge reranker · Llama 3.2 3B via Ollama. Data never leaves the laptop")
        r.hold(4.5)
        total = r.now()
        video_path = page.video.path()
        ctx.close()
        browser.close()

    # Build segments: normal speed, except the LLM waits at SPEED x.
    segs, t = [], 0.0
    for a, b in r.fast:
        segs.append((t, a, 1.0))
        segs.append((a, b, SPEED))
        t = b
    segs.append((t, total + 0.5, 1.0))
    parts, labels = [], []
    for i, (a, b, s) in enumerate(segs):
        if b - a < 0.05:
            continue
        parts.append(f"[0:v]trim=start={a:.2f}:end={b:.2f},setpts=(PTS-STARTPTS)/{s}[v{i}]")
        labels.append(f"[v{i}]")
    graph = ";".join(parts) + ";" + "".join(labels) + f"concat=n={len(labels)}:v=1:a=0[out]"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-filter_complex", graph,
                    "-map", "[out]", "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26",
                    "-preset", "slow", "-movflags", "+faststart", args.out], check=True)
    shutil.rmtree(raw_dir, ignore_errors=True)
    final = sum((b - a) / s for a, b, s in segs)
    print(f"Wrote {args.out} (~{final:.0f} s; recorded {total:.0f} s, LLM waits: {[round(b - a) for a, b in r.fast]})")


if __name__ == "__main__":
    main()
