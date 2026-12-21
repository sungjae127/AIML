"""Cut reviewed segments with ffmpeg (re-encode to 30 fps) and write segments.csv / excluded.csv."""
import csv, json, subprocess, sys
from pathlib import Path

ROOT = Path(sys.argv[1])                     # final_project/data/raw_videos
SRC = ROOT / "_source"
META = {}
for _m in ["meta.json", "meta2.json"]:
    META.update({r["id"]: r for r in json.load(open(Path(__file__).with_name(_m), encoding="utf-8"))})

# (class, source_class_folder, video_id, start, end, note)
SEGMENTS = [
    # front_kick
    ("front_kick", "front_kick", "6Jn_OrIFAJg", 2.2, 11.8, "front view, chamber+kick reps"),
    ("front_kick", "front_kick", "6Jn_OrIFAJg", 31.0, 34.6, "oblique view"),
    ("front_kick", "front_kick", "6Jn_OrIFAJg", 36.8, 46.6, "side view; foot close-up 35-36.5s and 3D overlay 47s+ removed"),
    ("front_kick", "front_kick", "HCdTof7lkpg", 40.5, 50.5, "front view; knee-only drill (34-40s) excluded as ambiguous"),
    ("front_kick", "front_kick", "IE0w9zXjCsA", 2.0, 9.4, "front view, 2 kicks"),
    # side_kick
    ("side_kick", "side_kick", "68ayZUsrOa4", 0.0, 8.9, "3 kicks, other people in far background"),
    ("side_kick", "side_kick", "2QwtsZYG-Ds", 0.0, 8.4, "high kicks holding a bar, people in background"),
    ("side_kick", "side_kick", "mo99YmmsssY", 28.0, 43.5, "step4 + combination; step1-3 partial drills and slow motion excluded"),
    # low_block
    ("low_block", "low_block", "4blW8fL7LQ0", 0.0, 10.3, "walking stance reps, people in background"),
    ("low_block", "low_block", "BNCR5Y2kXFs", 1.5, 14.5, "front view, 2 reps; close-ups after 15s excluded"),
    ("low_block", "low_block", "jxbcQpqzvY0", 0.5, 20.5, "front (0-11s) and side (11-20s) reps"),
    ("low_block", "low_block", "nlRc8Jb1L6E", 2.0, 6.8, "subtitle '동작1 아래막기'"),
    ("low_block", "high_block", "iUF7U0MFHHM", 3.0, 7.4, "correct demo only; 'wrong example' (X mark) at 0-2.5s excluded; end moved 8.0 -> 7.4 s (caption switches to middle block at 7.5 s, found in held-out preview)"),
    # high_block (올려막기 = 얼굴막기)
    ("high_block", "high_block", "JmINUS6mHBY", 1.3, 6.0, "1 rep, full body"),
    ("high_block", "high_block", "iUF7U0MFHHM", 19.5, 24.1, "correct demo only; 'wrong example' at 18s excluded"),
    ("high_block", "low_block", "nlRc8Jb1L6E", 15.6, 22.6, "subtitle '동작3 얼굴막기'"),
    # punch
    ("punch", "punch", "QGvcKJUkunA", 0.5, 23.0, "front (0-12.5s) and side (12.7-23s) reps"),
    # ready (준비서기 / standing still between techniques)
    ("ready", "ready", "NlsERBPIUWw", 41.0, 47.5, "준비서기 being formed and held"),
    ("ready", "ready", "NlsERBPIUWw", 53.0, 60.0, "준비서기 held"),
    ("ready", "high_block", "JmINUS6mHBY", 0.0, 1.3, "idle before technique (same person as high_block clip)"),
    ("ready", "front_kick", "IE0w9zXjCsA", 0.0, 2.0, "idle before kick (same person as front_kick clip)"),
    ("ready", "front_kick", "6Jn_OrIFAJg", 2.2, 3.8, "standing before stance (same person as front_kick clip)"),
    ("ready", "low_block", "nlRc8Jb1L6E", 23.3, 25.8, "closing stance after blocks"),
    # ---- round 2 ----
    ("punch", "punch", "3NbpF2P_T1E", 2.3, 12.5, "front view reps, 24fps source"),
    ("punch", "punch", "3NbpF2P_T1E", 22.0, 30.9, "front view reps"),
    ("punch", "punch", "_Gqg8JZEbSM", 0.0, 20.8, "horse stance reps (single/double/triple)"),
    ("punch", "punch", "hB5GQRfAvPQ", 1.5, 16.0, "front view; back-view turn 16-22s excluded"),
    ("punch", "punch", "v3cq0IBqvdA", 0.3, 15.3, "front view reps; end effect 15.5s+ excluded"),
    ("front_kick", "front_kick", "cw-OZ0opbB8", 0.0, 11.2, "3 kicks, side view (same person as side_kick cYTXO0GWzTY)"),
    ("front_kick", "front_kick", "IwDOTnd331g", 0.0, 17.4, "repeated kicks from stance, 360p"),
    ("front_kick", "front_kick", "kgxlys-aMUo", 7.4, 30.7, "kicks performed slowly (not slow-motion video); logo 0-7s excluded"),
    ("front_kick", "front_kick", "BkEDKIVt_QY", 0.0, 20.5, "tutorial with text overlay; 'incorrect' demos 21-27s and stretching excluded"),
    ("side_kick", "side_kick", "dS36PMQi4ww", 3.6, 8.3, "full side kicks; close-up at 3s excluded"),
    ("side_kick", "side_kick", "cYTXO0GWzTY", 3.3, 11.7, "3 kicks (same person as front_kick cw-OZ0opbB8)"),
    ("side_kick", "side_kick", "aYI6Rzd1caY", 0.0, 2.8, "flash transitions at 3s/6s cut out"),
    ("side_kick", "side_kick", "aYI6Rzd1caY", 3.2, 5.8, ""),
    ("side_kick", "side_kick", "aYI6Rzd1caY", 6.2, 8.4, "end logo excluded"),
    ("side_kick", "side_kick", "kjzvZFD6Tk8", 1.0, 26.9, "repeated kicks, both legs"),
    ("high_block", "high_block", "RJgbzxlDvtY", 2.0, 33.5, "repeated reps, 360p 24fps"),
    ("high_block", "high_block", "RJgbzxlDvtY", 40.0, 50.5, "repeated reps"),
    ("high_block", "high_block", "sFqmrv-TGOA", 0.0, 18.8, "horse stance reps (same person as punch _Gqg8JZEbSM)"),
    ("high_block", "high_block", "5wyfPQmFNJo", 20.5, 27.0, "3rd section (얼굴막기); middle-block section excluded"),
    ("high_block", "high_block", "q55FdxFhO9U", 0.0, 10.0, "4 reps, some motion blur"),
    ("high_block", "high_block", "EMYSp5mnij0", 12.5, 21.5, "rising block reps; cartoon intro excluded"),
    ("high_block", "high_block", "EMYSp5mnij0", 27.0, 33.5, "rising block reps"),
    ("low_block", "high_block", "5wyfPQmFNJo", 6.5, 13.0, "1st section (아래막기), same person as high_block clip"),
    ("ready", "high_block", "RJgbzxlDvtY", 34.0, 40.0, "standing still in ready stance between sets"),
    ("ready", "side_kick", "dS36PMQi4ww", 8.7, 10.0, "ready stance after kicks (same person as side_kick clip)"),
]

EXCLUDED = [
    ("front_kick", "5YiUtgu93x8", "2-5 people in frame most of the time, 360p"),
    ("front_kick", "99OqNALiP1M", "two people side by side; mostly holding the leg up (static)"),
    ("front_kick", "A8Aa8Yk7Jss", "crowded class, camera moving"),
    ("high_block", "iRorQbSqdkk", "several people, adult arm/pad intruding, legs cut"),
    ("high_block", "j0YKE0f11dw", "upper body only (waist up); kept out to keep the full-body rule"),
    ("high_block", "u9XfxR1UmbA", "animated characters (태권도원 1분 태권도 series)"),
    ("low_block", "P-HZlyQVwxw", "animated characters (태권도원 1분 태권도 series)"),
    ("low_block", "Ht5pxpiR0xM", "same footage as BNCR5Y2kXFs (re-upload); duplicate source"),
    ("punch", "InN7CObXrL0", "animated characters (태권도원 1분 태권도 series)"),
    ("punch", "h3nruhs0Sgw", "instructor and student both in frame throughout"),
    ("punch", "IJbMOztrQyk", "instructor and student both in frame throughout"),
    ("ready", "rhK8CxiQ_Tc", "animated characters (태권도원 1분 태권도 series)"),
    ("ready", "yzcz_XzkT_4", "close-ups of legs/belt, upper body cropped"),
    ("side_kick", "y90bs0RfeZQ", "group training, 4+ people"),
    # ---- round 2 ----
    ("punch", "IbMuYs8QHFM", "download incomplete (decodes only first 12s)"),
    ("punch", "Sku0MVPvicA", "download incomplete (decodes only first 10s)"),
    ("punch", "P3uhUYF90mg", "poomsae sequence mixing low block and punch in one move"),
    ("punch", "WSyibYISCUw", "sparring-style guard punches, not the basic 몸통지르기 form; partial body"),
    ("front_kick", "bT8sE_wvrrQ", "kick shown only in close-up; rest is a 'wrong example'"),
    ("side_kick", "WfFKeRmiG9Y", "poomsae sequence mixing side kick with other techniques"),
    ("high_block", "07cmtpHDzEA", "block shown only in close-up"),
]

counter = {}
rows = []
for cls, src_cls, vid, a, b, note in SEGMENTS:
    k = counter[(cls, vid)] = counter.get((cls, vid), 0) + 1
    out_dir = ROOT / cls
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{vid}_{k}.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{a}", "-to", f"{b}",
                    "-i", str(SRC / src_cls / f"{vid}.mp4"), "-an", "-r", "30",
                    "-c:v", "libx264", "-crf", "18", "-preset", "fast", str(out)], check=True)
    m = META[vid]
    rows.append(dict(clip=f"{cls}/{out.name}", label=cls, video_id=vid,
                     url=f"https://www.youtube.com/watch?v={vid}", channel=m["author"], title=m["title"],
                     start_s=a, end_s=b, duration_s=round(b - a, 1), note=note))
    print("cut", cls, out.name, round(b - a, 1), "s", flush=True)

with open(ROOT / "segments.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
with open(ROOT / "excluded.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["searched_as", "video_id", "url", "channel", "title", "reason"])
    for cls, vid, reason in EXCLUDED:
        m = META[vid]
        w.writerow([cls, vid, f"https://www.youtube.com/watch?v={vid}", m["author"], m["title"], reason])
print("rows", len(rows))
