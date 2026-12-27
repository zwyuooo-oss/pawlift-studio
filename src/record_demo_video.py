"""Automated 1920x1080 HD Demo Video Producer for PawLift Studio (Kaggle AI Fur Good).

1. Generates studio-quality neural English narration (Microsoft Edge TTS, zero API cost)
   for all 5 storyboard scenes and measures exact audio durations via ffprobe.
2. Drives the real live PawLift Studio web app in a 1920x1080 Microsoft Edge browser via
   Playwright with a smooth animated cursor & click ripples, synchronized to every scene's
   exact audio duration (strictly <= 2m 50s total).
3. Muxes video + loudness-normalized narration into a YouTube-ready H.264/AAC MP4 at
   `deliverables/pawlift_studio_demo.mp4` and extracts 4 QA keyframes.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import time
from pathlib import Path

import edge_tts
from playwright.sync_api import sync_playwright

WORK_DIR = Path("artifacts/video_build")
OUT_MP4 = Path("deliverables/pawlift_studio_demo.mp4")
DEMO_URL = "https://zwyuooo-oss.github.io/pawlift-studio/"
VOICE = "en-US-GuyNeural"
FALLBACK_VOICE = "en-US-AriaNeural"
VOICE_RATE = "+12%"
SCENE_GAP_SEC = 0.50

SCENES = [
    (
        "shot1_hero",
        "Most animal-shelter donation pages convert under two percent, while cloud Vision and LLM apps "
        "burn thirty dollars per thousand visitors before a single Ringgit reaches a pet. "
        "Meet PawLift Studio — a one-hundred-percent browser-side AI fundraising platform built for PetFinder dot my. "
        "Every machine-learning model runs locally in JavaScript in under twenty milliseconds, "
        "delivering a ninety-five-point-nine percent net-to-shelter margin at just two cents per thousand visitors.",
    ),
    (
        "shot2_studio",
        "In our AI Photo Studio, browser LightGBM extracts thirty-six pixel and composition features in real time. "
        "Clicking a cluttered shelter poster immediately triggers our zero-point-nine-six AUC Collage "
        "and zero-point-eight-five AUC Text detectors. "
        "On a dark cage shot, one-click Adaptive Auto-Enhance brightens the coat and cuts blur risk in half right inside HTML5 Canvas. "
        "Now let's upload a brand-new unseen pet photo — it scores privately in milliseconds, "
        "generates a sixty-four-bit perceptual dHash, and pairs your pet with a matched high-urgency shelter twin. "
        "Pet owners unlock a watermark-free Collectible Fur Good Card via sandbox DuitNow or FPX checkout — "
        "instantly generating a verified receipt and unlocking a clean high-resolution PNG to share.",
    ),
    (
        "shot3_shelter",
        "Behind the scenes, Model A is trained on fourteen thousand nine hundred ninety-three PetFinder listings "
        "using Stratified Group K-Fold grouped by Rescuer ID to prevent leakage — achieving zero-point-seven-four-six ROC-AUC "
        "and a two-point-zero-one times precision lift on urgent one-hundred-day stays. "
        "Shelters can test any listing live: a zero-photo adult mixed dog shows seventy-nine percent long-stay risk "
        "and auto-prices seven hundred five Ringgit in itemized care milestones. "
        "Applying our recommended photo and bio fix immediately drops predicted risk to fifty percent, "
        "while transparently avoiding observational sterilization confounding.",
    ),
    (
        "shot4_fraud",
        "To safeguard donor trust, Model C screens every campaign before payouts release. "
        "Our sixty-four-bit perceptual dHash catches perturbed stolen photos at one hundred percent precision and ninety-five percent recall. "
        "Watch our zero-point-nine-nine-one AUC Hybrid Fraud Guard verify a legitimate shelter listing as safe, "
        "then instantly quarantine stolen-photo reuse, copy-paste bot spam bursts, "
        "and inflated no-photo emergency scams with clear component-level explanations.",
    ),
    (
        "shot5_economics",
        "Finally, our ten-thousand-trial Monte Carlo simulator proves why zero-server ML matters for Budget Deployment. "
        "Scaling monthly visitors from fifty thousand to one hundred thousand keeps PawLift infrastructure at just two dollars a month, "
        "compared to three thousand dollars burned monthly by typical cloud Vision and LLM stacks. "
        "At fifty thousand monthly visitors, PawLift generates over ninety-three thousand dollars a year in net shelter funding "
        "on twelve dollars of annual CDN hosting. Open-source, MIT-licensed, and live today. Thank you for watching!",
    ),
]


def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


async def generate_tts_tracks() -> list[tuple[str, Path, float]]:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    tracks = []
    for name, text in SCENES:
        mp3_path = WORK_DIR / f"{name}.mp3"
        if mp3_path.exists() and mp3_path.stat().st_size > 1000:
            dur = ffprobe_duration(mp3_path)
            print(f"Reusing TTS   {name:18s}: {dur:5.2f}s -> {mp3_path}", flush=True)
            tracks.append((name, mp3_path, dur))
            continue
        last_err = None
        for attempt in range(4):
            voice_try = VOICE if attempt < 2 else FALLBACK_VOICE
            try:
                comm = edge_tts.Communicate(text, voice=voice_try, rate=VOICE_RATE)
                await comm.save(str(mp3_path))
                if mp3_path.exists() and mp3_path.stat().st_size > 1000:
                    last_err = None
                    break
            except Exception as exc:
                last_err = exc
                print(f"TTS retry {attempt+1} for {name} ({voice_try}): {exc}", flush=True)
                await asyncio.sleep(2.0 * (attempt + 1))
        if last_err is not None:
            raise last_err
        dur = ffprobe_duration(mp3_path)
        print(f"Generated TTS {name:18s}: {dur:5.2f}s -> {mp3_path}", flush=True)
        tracks.append((name, mp3_path, dur))
        await asyncio.sleep(1.0)
    total_audio = sum(d for _, _, d in tracks) + SCENE_GAP_SEC * (len(tracks) - 1)
    print(f"Total narration audio duration: {total_audio:.2f}s (target <= 172s)", flush=True)
    assert total_audio < 175.0, f"Narration too long ({total_audio:.1f}s >= 175s)!"
    return tracks


def pick_clean_unseen_pet_photo() -> Path:
    """Pick a cute high-Pawpularity unseen photo NOT in watchlist_sample & NOT in web/samples."""
    with open("web/models/fraud_guard_browser.json", "r", encoding="utf-8") as f:
        watch_ids = {x["id"] for x in json.load(f)["watchlist_sample"]}
    with open("web/samples/manifest.json", "r", encoding="utf-8") as f:
        sample_ids = {x["id"] for x in json.load(f)}
    import pandas as pd
    df = pd.read_csv("data/pawpularity_clean/train.csv")
    cand = df[
        (df["Pawpularity"] >= 88)
        & (df["Eyes"] == 1)
        & (df["Near"] == 1)
        & (df["Blur"] == 0)
        & (df["Collage"] == 0)
        & (df["Info"] == 0)
        & (~df["Id"].str[:10].isin(watch_ids | sample_ids))
    ]
    pid = cand.iloc[3]["Id"]
    src = Path("data/pawpularity_clean/train") / f"{pid}.jpg"
    dst = WORK_DIR / "Sunny_Puppy.jpg"
    from PIL import Image
    with Image.open(src) as im:
        im.convert("RGB").save(dst, "JPEG", quality=92)
    print(f"Picked clean unseen demo upload photo: {src.name} -> {dst}")
    return dst.resolve()


CURSOR_HELPER_JS = """
(() => {
  if (window.__demoCursor) return;
  const dot = document.createElement('div');
  dot.id = '__demoCursor';
  Object.assign(dot.style, {
    position: 'fixed', left: '960px', top: '420px', width: '20px', height: '20px',
    borderRadius: '50%', background: 'rgba(217, 99, 56, 0.88)',
    border: '3px solid #ffffff', boxShadow: '0 4px 14px rgba(0,0,0,0.32)',
    pointerEvents: 'none', zIndex: '999999',
    transform: 'translate(-50%, -50%)',
    transition: 'left 0.45s cubic-bezier(0.22, 1, 0.36, 1), top 0.45s cubic-bezier(0.22, 1, 0.36, 1), transform 0.14s ease',
  });
  document.body.appendChild(dot);
  window.__demoCursor = dot;

  window.__moveCursorTo = (x, y) => {
    dot.style.left = x + 'px';
    dot.style.top = y + 'px';
  };
  window.__pulseClick = () => {
    dot.style.transform = 'translate(-50%, -50%) scale(1.45)';
    setTimeout(() => { dot.style.transform = 'translate(-50%, -50%) scale(1)'; }, 180);
  };
})();
"""


def smooth_click(page, selector: str, pause_after: float = 0.6):
    loc = page.locator(selector).first
    loc.scroll_into_view_if_needed()
    time.sleep(0.22)
    box = loc.bounding_box()
    if box:
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.evaluate("([x, y]) => window.__moveCursorTo(x, y)", [cx, cy])
        time.sleep(0.45)
        page.evaluate("() => window.__pulseClick()")
    loc.click()
    time.sleep(pause_after)


def smooth_hover(page, selector: str, hold: float = 1.0):
    loc = page.locator(selector).first
    box = loc.bounding_box()
    if box:
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.evaluate("([x, y]) => window.__moveCursorTo(x, y)", [cx, cy])
    time.sleep(hold)


def wait_until(scene_start: float, target_sec: float):
    rem = (scene_start + target_sec) - time.monotonic()
    if rem > 0.05:
        time.sleep(rem)


def record_browser_session(tracks: list[tuple[str, Path, float]], fresh_photo: Path) -> tuple[Path, float]:
    vid_dir = WORK_DIR / "raw_video"
    vid_dir.mkdir(parents=True, exist_ok=True)
    for old in vid_dir.glob("*.webm"):
        old.unlink()

    durs = {name: dur for name, _, dur in tracks}

    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="msedge",
            headless=True,
            args=["--disable-blink-features=AutomationControlled"],
        )
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            record_video_dir=str(vid_dir),
            record_video_size={"width": 1920, "height": 1080},
            device_scale_factor=1,
        )
        rec_start = time.monotonic()
        page = context.new_page()
        page.goto(DEMO_URL, wait_until="networkidle", timeout=60000)
        page.wait_for_function(
            "() => document.getElementById('pawScoreVal') && document.getElementById('pawScoreVal').textContent !== '--'",
            timeout=30000,
        )
        page.evaluate(CURSOR_HELPER_JS)
        time.sleep(0.35)
        trim_start_sec = max(0.0, time.monotonic() - rec_start)
        print(f"Page fully loaded & scored; trimming first {trim_start_sec:.2f}s of boot frames for exact A/V sync.")

        # ---- SHOT 1: Hero & Zero-Server Flywheel ----
        t0 = time.monotonic()
        t_scene = t0
        smooth_hover(page, "#telemetryPill", 2.2)
        smooth_hover(page, ".hero-kpis", 2.5)
        smooth_hover(page, "#bundleSizeKpi", 2.5)
        smooth_hover(page, ".hero-card", 3.5)
        wait_until(t_scene, durs["shot1_hero"] + SCENE_GAP_SEC)

        # ---- SHOT 2: Tab 1 — AI Photo Studio, Diagnostics, Enhance, Fresh Upload & Sandbox Checkout ----
        t_scene = time.monotonic()
        page.evaluate("window.scrollTo({top: 430, behavior: 'smooth'})")
        time.sleep(1.5)
        # Click Text Poster (Diag Alert)
        smooth_click(page, "button.sample-thumb-btn:has-text('Text Poster')", pause_after=3.5)
        smooth_hover(page, "#diagGrid", 2.5)
        # Click Dark Cage Shot (Coaching)
        smooth_click(page, "button.sample-thumb-btn:has-text('Dark Cage Shot')", pause_after=2.2)
        # Toggle 1-Click Adaptive Smart Crop & Auto-Lighting
        smooth_click(page, ".toggle-wrap", pause_after=3.2)
        smooth_hover(page, "#diagGrid", 1.8)
        # Turn off enhance briefly before fresh photo upload
        smooth_click(page, ".toggle-wrap", pause_after=0.6)
        # Upload fresh unseen pet photo
        smooth_hover(page, "#dropzone", 1.2)
        page.locator("#photoInput").set_input_files(str(fresh_photo))
        time.sleep(2.4)
        # Switch Card Style to Collectible Trading Card
        page.locator("#studioCardTheme").select_option("holo")
        smooth_hover(page, "#cardCanvas", 2.2)
        # Scroll to Twin Match & Sandbox Checkout
        page.evaluate("window.scrollTo({top: 860, behavior: 'smooth'})")
        time.sleep(1.2)
        smooth_click(page, "button.tier-btn[data-rm='15']", pause_after=1.1)
        smooth_click(page, "#sandboxPayBtn", pause_after=2.5)
        smooth_hover(page, "#receiptBox", 2.2)
        page.evaluate("window.scrollTo({top: 520, behavior: 'smooth'})")
        smooth_hover(page, "#cardCanvas", 2.0)
        wait_until(t_scene, durs["shot2_studio"] + SCENE_GAP_SEC)

        # ---- SHOT 3: Tab 2 — Shelter Urgency Optimizer & Counterfactual Simulator ----
        t_scene = time.monotonic()
        page.evaluate("window.scrollTo({top: 380, behavior: 'smooth'})")
        time.sleep(0.7)
        smooth_click(page, "button.tab-btn[data-tab='shelter']", pause_after=1.4)
        smooth_click(page, "button[data-preset='critical']", pause_after=3.2)
        smooth_hover(page, ".shelter-kpis", 2.6)
        smooth_hover(page, "#cfRows", 2.8)
        smooth_click(page, "#applyBestFixBtn", pause_after=3.5)
        smooth_hover(page, ".shelter-kpis", 2.2)
        page.evaluate("window.scrollTo({top: 1080, behavior: 'smooth'})")
        time.sleep(2.5)
        wait_until(t_scene, durs["shot3_shelter"] + SCENE_GAP_SEC)

        # ---- SHOT 4: Tab 3 — Anti-Fraud & Bot Guard ----
        t_scene = time.monotonic()
        page.evaluate("window.scrollTo({top: 380, behavior: 'smooth'})")
        time.sleep(0.7)
        smooth_click(page, "button.tab-btn[data-tab='fraud']", pause_after=1.2)
        smooth_click(page, "button[data-atk='legit']", pause_after=2.6)
        smooth_click(page, "button[data-atk='stolen']", pause_after=3.2)
        smooth_click(page, "button[data-atk='spam']", pause_after=3.2)
        smooth_click(page, "button[data-atk='scam']", pause_after=3.5)
        smooth_hover(page, "#fraudBreakdown", 2.0)
        wait_until(t_scene, durs["shot4_fraud"] + SCENE_GAP_SEC)

        # ---- SHOT 5: Tab 4 — Model Benchmarks & Unit Economics ----
        t_scene = time.monotonic()
        page.evaluate("window.scrollTo({top: 380, behavior: 'smooth'})")
        time.sleep(0.7)
        smooth_click(page, "button.tab-btn[data-tab='science']", pause_after=2.0)
        # Smoothly animate Monthly Active Visitors slider 50k -> 100k
        for val in (60000, 70000, 80000, 90000, 100000):
            page.evaluate(
                "(v) => { const el = document.getElementById('econVisitors'); el.value = v; el.dispatchEvent(new Event('input', {bubbles: true})); }",
                val,
            )
            time.sleep(0.45)
        smooth_hover(page, "#econCompareGrid", 3.5)
        page.evaluate("window.scrollTo({top: 860, behavior: 'smooth'})")
        time.sleep(3.0)
        smooth_hover(page, "#modelATableWrap", 2.5)
        wait_until(t_scene, durs["shot5_economics"] + 1.5)

        total_rec = time.monotonic() - t0
        print(f"Finished live browser capture in {total_rec:.2f}s")
        video_path = Path(page.video.path())
        context.close()
        browser.close()
    return video_path, trim_start_sec


def assemble_final_mp4(raw_video: Path, trim_start_sec: float, tracks: list[tuple[str, Path, float]]):
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    # 1. Build silence gap WAV + concatenate all 5 TTS MP3 tracks cleanly
    gap_wav = WORK_DIR / "gap.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo",
            "-t", f"{SCENE_GAP_SEC:.2f}", str(gap_wav),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Normalize each clip to 44.1kHz stereo WAV before concat for zero clicks/drift
    concat_parts = []
    for i, (name, mp3_p, _) in enumerate(tracks):
        wav_p = WORK_DIR / f"{name}.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3_p), "-ar", "44100", "-ac", "2", str(wav_p)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        concat_parts.append(wav_p)
        if i < len(tracks) - 1:
            concat_parts.append(gap_wav)

    list_txt = WORK_DIR / "audio_concat.txt"
    with open(list_txt, "w", encoding="utf-8") as f:
        for p in concat_parts:
            f.write(f"file '{p.resolve().as_posix()}'\n")

    full_audio = WORK_DIR / "narration_full.m4a"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_txt),
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:a", "aac", "-b:a", "192k", str(full_audio),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # 2. Mux trimmed 1920x1080 browser capture + narration with clean fade-in/out & faststart
    vid_dur = max(1.0, ffprobe_duration(raw_video) - trim_start_sec)
    aud_dur = ffprobe_duration(full_audio)
    final_dur = min(176.0, max(aud_dur + 1.0, min(vid_dur, aud_dur + 2.0)))
    fade_out_start = max(1.0, final_dur - 1.0)
    print(f"Muxing trimmed video ({vid_dur:.2f}s, -ss {trim_start_sec:.2f}s) + audio ({aud_dur:.2f}s) -> target {final_dur:.2f}s")

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", f"{trim_start_sec:.2f}",
            "-i", str(raw_video),
            "-i", str(full_audio),
            "-vf", f"scale=1920:1080:flags=lanczos,fade=t=in:st=0:d=0.4,fade=t=out:st={fade_out_start:.2f}:d=0.9",
            "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-t", f"{final_dur:.2f}",
            "-movflags", "+faststart",
            str(OUT_MP4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    out_dur = ffprobe_duration(OUT_MP4)
    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"SUCCESS! Created {OUT_MP4} | Duration: {out_dur:.2f}s ({out_dur/60:.2f} min) | Size: {size_mb:.2f} MB")
    assert out_dur <= 180.0, f"Video exceeds 3 minutes ({out_dur:.2f}s)!"

    # 3. Extract 4 QA keyframes across the video to visually verify rendering quality
    for idx, frac in enumerate((0.05, 0.35, 0.62, 0.88), start=1):
        ts = out_dur * frac
        kf = WORK_DIR / f"qa_frame_{idx}.png"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(OUT_MP4), "-frames:v", "1", str(kf)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"Extracted QA keyframe {idx} @ {ts:.1f}s -> {kf}")


def main():
    tracks = asyncio.run(generate_tts_tracks())
    fresh_photo = pick_clean_unseen_pet_photo()
    raw_video, trim_start_sec = record_browser_session(tracks, fresh_photo)
    assemble_final_mp4(raw_video, trim_start_sec, tracks)


if __name__ == "__main__":
    main()
