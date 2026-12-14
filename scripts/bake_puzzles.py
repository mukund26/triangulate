#!/usr/bin/env python3
"""
TRIANGULATE — Zero-PC Daily Puzzle Baker
----------------------------------------
Runs in GitHub Actions (or locally):
1. Reads queue.csv to see scheduled 3-word puzzles.
2. Optionally calls Gemini API (if GEMINI_API_KEY is set and fewer than
   MIN_QUEUE_DAYS upcoming puzzles exist) to auto-generate fresh 3-word trios.
3. Loads the top 25,000 common English words via `wordfreq`.
4. Encodes the dictionary once with `all-MiniLM-L6-v2` (free, local on runner).
5. Scores every word against the 3 anchors (0-100 percentile per anchor) and
   saves compact JSON files to vault/YYYY-MM-DD.json.
6. Writes a human-readable vault/preview.md showing the Top 5 answers per day.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from wordfreq import top_n_list

REPO_ROOT = Path(__file__).resolve().parent.parent
QUEUE_PATH = REPO_ROOT / "queue.csv"
VAULT_DIR = REPO_ROOT / "vault"
PUBLIC_PUZZLES_DIR = REPO_ROOT / "public" / "puzzles"
PREVIEW_PATH = VAULT_DIR / "preview.md"

MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
DICT_SIZE = int(os.environ.get("DICT_SIZE", "25000"))
MIN_QUEUE_DAYS = int(os.environ.get("MIN_QUEUE_DAYS", "10"))
AUTO_GENERATE_BATCH = int(os.environ.get("AUTO_GENERATE_BATCH", "7"))
EPOCH_DATE = dt.date(2026, 12, 14)  # Puzzle #1 date

# Basic stop words & non-content words that make boring answers
STOP_WORDS: Set[str] = {
    "the", "and", "for", "that", "this", "with", "from", "your", "have", "are",
    "was", "were", "been", "being", "has", "had", "does", "did", "doing", "will",
    "would", "shall", "should", "can", "could", "may", "might", "must", "not",
    "but", "nor", "yet", "about", "above", "after", "again", "against", "all",
    "any", "because", "before", "below", "between", "both", "during", "each",
    "few", "further", "here", "there", "when", "where", "why", "how", "into",
    "more", "most", "other", "some", "such", "than", "too", "very", "just",
    "only", "own", "same", "then", "once", "our", "ours", "their", "theirs",
    "them", "they", "you", "yours", "him", "his", "her", "hers", "its", "who",
    "whom", "whose", "which", "what", "also", "even", "much", "many", "still",
    "well", "however", "therefore", "although", "though", "while", "since",
    "until", "unless", "whether", "either", "neither", "ever", "never", "always",
    "often", "sometimes", "usually", "really", "actually", "almost", "already",
    "another", "anyone", "anything", "anywhere", "everyone", "everything",
    "someone", "something", "nothing", "nobody", "etc", "via", "per",
}

# Small blocklist to keep daily leaderboards family-friendly
BLOCKLIST: Set[str] = {
    "fuck", "fucking", "fucked", "fucker", "shit", "shitty", "bitch", "asshole",
    "bastard", "cunt", "dick", "pussy", "slut", "whore", "nigger", "nigga",
    "faggot", "retard", "porn", "porno", "rapist", "rape", "nazi", "hitler",
}


def load_queue() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    if not QUEUE_PATH.exists():
        return rows
    with QUEUE_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            d = (row.get("date") or "").strip()
            a1 = (row.get("anchor1") or "").strip()
            a2 = (row.get("anchor2") or "").strip()
            a3 = (row.get("anchor3") or "").strip()
            if d and a1 and a2 and a3:
                rows.append({
                    "date": d,
                    "anchor1": a1,
                    "anchor2": a2,
                    "anchor3": a3,
                })
    rows.sort(key=lambda r: r["date"])
    return rows


def save_queue(rows: List[Dict[str, str]]) -> None:
    rows.sort(key=lambda r: r["date"])
    with QUEUE_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["date", "anchor1", "anchor2", "anchor3"])
        writer.writeheader()
        writer.writerows(rows)


def is_already_baked(date_str: str) -> bool:
    """Check if a full-dictionary puzzle already exists in vault/ or public/puzzles/."""
    for folder in (VAULT_DIR, PUBLIC_PUZZLES_DIR):
        p = folder / f"{date_str}.json"
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                # Re-bake starter demo JSONs so they upgrade to the full 25K dictionary
                if data.get("is_starter_demo"):
                    return False
                if data.get("word_count", 0) >= 5000:
                    return True
            except Exception:
                return False
    return False


def collect_used_anchors(queue_rows: List[Dict[str, str]]) -> Set[str]:
    used: Set[str] = set()
    for r in queue_rows:
        for k in ("anchor1", "anchor2", "anchor3"):
            used.add(r[k].lower())
    for folder in (VAULT_DIR, PUBLIC_PUZZLES_DIR):
        if not folder.exists():
            continue
        for p in folder.glob("*.json"):
            if p.name == "manifest.json":
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                for a in data.get("anchors", []):
                    used.add(str(a).lower())
            except Exception:
                pass
    return used


def request_llm_trios(used_anchors: Set[str], count: int = 12) -> List[Tuple[str, str, str]]:
    """Ask Gemini API for fresh, creative, concrete 3-word puzzle trios."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY not set — skipping automatic LLM trio generation.")
        return []

    try:
        from google import genai
    except ImportError:
        print("google-genai not installed — skipping automatic LLM trio generation.")
        return []

    recent_list = ", ".join(sorted(list(used_anchors))[-60:]) or "(none)"
    prompt = f"""You design daily puzzles for a viral word-association game called TRIANGULATE.
Each puzzle has 3 single-word English anchor concepts placed at the corners of a triangle.
Players try to type ONE common English word that connects strongly to ALL THREE anchors at once.

Generate {count} fresh, clever, diverse 3-word trios.
Rules:
1. Every anchor must be a single, vivid, concrete English noun or adjective (Title Case).
2. Avoid cliché fantasy/noir loops; span varied themes (food, sports, nature, travel, tech, music, history, everyday life, science, cinema).
3. Each trio MUST have at least 3-5 satisfying common English bridging words (not too obvious, not impossible).
4. Do NOT reuse any of these already-used anchor words: {recent_list}
5. Return ONLY a valid JSON array of 3-element string arrays, e.g.:
[["Honey", "Queen", "Hexagon"], ["Anchor", "Ink", "Skin"]]
"""

    client = genai.Client(api_key=api_key)
    raw_text = ""

    # Support both the Gemini 4 Interactions API and classic generate_content
    try:
        if hasattr(client, "interactions"):
            interaction = client.interactions.create(
                model=GEMINI_MODEL,
                input=prompt,
                generation_config={"temperature": 0.9, "thinking_level": "low"},
            )
            raw_text = getattr(interaction, "output_text", "") or ""
        else:
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
            )
            raw_text = getattr(resp, "text", "") or ""
    except Exception as e:
        print(f"Interactions/primary Gemini call failed ({e}); trying models.generate_content fallback...")
        try:
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
            )
            raw_text = getattr(resp, "text", "") or ""
        except Exception as e2:
            print(f"Gemini fallback failed: {e2}")
            return []

    # Extract JSON array cleanly
    match = re.search(r"\[\s*\[.*\]\s*\]", raw_text, re.DOTALL)
    if not match:
        print("Could not parse JSON array from Gemini response.")
        return []

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        print("Invalid JSON returned by Gemini.")
        return []

    trios: List[Tuple[str, str, str]] = []
    seen_local = set(used_anchors)
    for item in parsed:
        if not isinstance(item, list) or len(item) != 3:
            continue
        cleaned = [str(w).strip().title() for w in item]
        if not all(w.isalpha() and 3 <= len(w) <= 14 for w in cleaned):
            continue
        if len({w.lower() for w in cleaned}) < 3:
            continue
        if any(w.lower() in seen_local for w in cleaned):
            continue
        trios.append((cleaned[0], cleaned[1], cleaned[2]))
        seen_local.update(w.lower() for w in cleaned)

    print(f"Gemini proposed {len(trios)} clean candidate trios.")
    return trios


def load_dictionary(limit: int = DICT_SIZE) -> List[str]:
    raw = top_n_list("en", limit)
    words: List[str] = []
    seen: Set[str] = set()
    for w in raw:
        w = w.strip().lower()
        if (
            w.isalpha()
            and w.isascii()
            and 3 <= len(w) <= 16
            and w not in STOP_WORDS
            and w not in BLOCKLIST
            and w not in seen
        ):
            words.append(w)
            seen.add(w)
    return words


def compute_puzzle(
    date_str: str,
    anchors: List[str],
    model: SentenceTransformer,
    words: List[str],
    word_vecs: np.ndarray,
) -> Dict:
    # Encode anchors with brief contextual framing for richer semantic alignment
    anchor_vecs = model.encode(anchors, normalize_embeddings=True)

    # Cosine similarities: shape (N, 3)
    sims = word_vecs @ anchor_vecs.T

    # Convert raw cosine similarities to intuitive 0-100 scores using a hybrid
    # percentile + smooth power curve so scores spread cleanly without bunching.
    n = len(words)
    scores = np.zeros((n, 3), dtype=np.int32)
    for i in range(3):
        col = sims[:, i]
        ranks = col.argsort().argsort()
        pct = ranks / max(n - 1, 1)
        # Gentle emphasis on top semantic neighbors while keeping mid-range informative
        curved = np.clip(np.round((pct ** 0.85) * 100), 1, 100).astype(np.int32)
        scores[:, i] = curved

    anchor_lower = {a.lower() for a in anchors}
    lookup: Dict[str, List[int]] = {}
    ranked: List[Tuple[int, str, List[int]]] = []

    for idx, w in enumerate(words):
        # Block exact anchors and simple plural/prefix forms of anchors
        if w in anchor_lower or any(w == a + "s" or w == a + "es" for a in anchor_lower):
            continue
        sA, sB, sC = int(scores[idx, 0]), int(scores[idx, 1]), int(scores[idx, 2])
        final = int(round((sA * sB * sC) ** (1.0 / 3.0)))
        lookup[w] = [sA, sB, sC]
        ranked.append((final, w, [sA, sB, sC]))

    ranked.sort(key=lambda x: (-x[0], x[1]))

    puzzle_date = dt.date.fromisoformat(date_str)
    puzzle_num = max(1, (puzzle_date - EPOCH_DATE).days + 1)

    return {
        "id": date_str,
        "puzzle_number": puzzle_num,
        "anchors": anchors,
        "word_count": len(lookup),
        "top_answers": [
            {"word": w, "score": sc, "breakdown": br}
            for sc, w, br in ranked[:5]
        ],
        "dict": lookup,
    }


def write_preview_markdown() -> None:
    entries = []
    for folder in (PUBLIC_PUZZLES_DIR, VAULT_DIR):
        if not folder.exists():
            continue
        for p in sorted(folder.glob("????-??-??.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                status = "LIVE" if folder == PUBLIC_PUZZLES_DIR else "VAULT"
                top = ", ".join(
                    f"{t['word']} ({t['score']}%)" for t in data.get("top_answers", [])[:5]
                )
                anchors = " · ".join(data.get("anchors", []))
                entries.append((data["id"], status, anchors, top, data.get("word_count", 0)))
            except Exception:
                pass

    entries.sort(key=lambda x: x[0])
    lines = [
        "# TRIANGULATE — Baked Puzzle Preview",
        "",
        "Review upcoming puzzles below. To replace any VAULT puzzle, edit `queue.csv` and delete its JSON file from `vault/`.",
        "",
        "| Date | Status | Anchors | Top 5 Answers | Words |",
        "| :--- | :--- | :--- | :--- | :---: |",
    ]
    for d, st, anc, top, wc in entries:
        lines.append(f"| `{d}` | **{st}** | {anc} | {top} | {wc:,} |")

    PREVIEW_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_PUZZLES_DIR.mkdir(parents=True, exist_ok=True)

    queue_rows = load_queue()
    today_utc = dt.datetime.now(dt.timezone.utc).date()

    # Check how many future dates are scheduled
    existing_dates = {r["date"] for r in queue_rows}
    future_count = sum(
        1 for d in existing_dates if dt.date.fromisoformat(d) >= today_utc
    )

    to_bake = [r for r in queue_rows if not is_already_baked(r["date"])]
    need_llm = future_count < MIN_QUEUE_DAYS

    if not to_bake and not need_llm:
        print("All queued puzzles are already baked and queue has plenty of runway. Nothing to do.")
        write_preview_markdown()
        return

    print(f"Loading English dictionary (top {DICT_SIZE} frequency words)...")
    words = load_dictionary(DICT_SIZE)
    print(f"Loaded {len(words):,} clean words.")

    print(f"Loading embedding model: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    print("Encoding dictionary (one-time per run)...")
    word_vecs = model.encode(words, normalize_embeddings=True, batch_size=256, show_progress_bar=False)

    # 1. Bake any unbaked rows currently in queue.csv
    baked_count = 0
    for row in to_bake:
        date_str = row["date"]
        anchors = [row["anchor1"], row["anchor2"], row["anchor3"]]
        puzzle = compute_puzzle(date_str, anchors, model, words, word_vecs)
        top_score = puzzle["top_answers"][0]["score"] if puzzle["top_answers"] else 0

        # If this date is already live as a starter demo, upgrade it directly in vault
        # (release_today.py will promote it immediately)
        out_path = VAULT_DIR / f"{date_str}.json"
        out_path.write_text(json.dumps(puzzle, separators=(",", ":")), encoding="utf-8")
        baked_count += 1
        top_words = [t["word"] for t in puzzle["top_answers"]]
        print(f"[BAKED] {date_str} | {anchors} | top={top_score}% -> {top_words}")

    # 2. Auto-top-up queue using Gemini API if running low
    if need_llm:
        used_anchors = collect_used_anchors(queue_rows)
        candidates = request_llm_trios(used_anchors, count=AUTO_GENERATE_BATCH + 6)

        if candidates:
            max_date = max(
                [dt.date.fromisoformat(r["date"]) for r in queue_rows] + [today_utc - dt.timedelta(days=1)]
            )
            added = 0
            for a1, a2, a3 in candidates:
                if added >= AUTO_GENERATE_BATCH:
                    break
                next_date = max_date + dt.timedelta(days=1)
                date_str = next_date.isoformat()
                puzzle = compute_puzzle(date_str, [a1, a2, a3], model, words, word_vecs)
                top_score = puzzle["top_answers"][0]["score"] if puzzle["top_answers"] else 0

                # Quality gate: ensure strong bridge exists without being trivial
                if 78 <= top_score <= 97:
                    out_path = VAULT_DIR / f"{date_str}.json"
                    out_path.write_text(json.dumps(puzzle, separators=(",", ":")), encoding="utf-8")
                    queue_rows.append({
                        "date": date_str,
                        "anchor1": a1,
                        "anchor2": a2,
                        "anchor3": a3,
                    })
                    max_date = next_date
                    added += 1
                    baked_count += 1
                    print(
                        f"[AUTO-ACCEPTED] {date_str} | {[a1, a2, a3]} | top={top_score}% -> "
                        f"{[t['word'] for t in puzzle['top_answers']]}"
                    )
                else:
                    print(f"[AUTO-REJECTED] {[a1, a2, a3]} (top score {top_score}% outside 78-97%)")

            if added > 0:
                save_queue(queue_rows)

    write_preview_markdown()
    print(f"Done! Baked {baked_count} puzzle(s). Updated vault/preview.md.")


if __name__ == "__main__":
    main()
