# TRIANGULATE — Zero-PC Deployable Daily Word Game

A viral daily semantic triangulation game powered by static JSONs, GitHub Actions, and Cloudflare Pages — **$0 server cost** and **no PC required**.

## Folder Structure

```text
triangulate/
├── queue.csv                        # Edit from your phone on GitHub.com to schedule puzzles
├── requirements.txt                 # Python deps for GitHub Actions runner
├── scripts/
│   ├── bake_puzzles.py              # Scores 25,000 English words + optional Gemini auto-trio refill
│   └── release_today.py             # Promotes today's UTC puzzle from vault/ -> public/puzzles/
├── .github/workflows/
│   ├── bake.yml                     # Auto-bakes puzzles on queue.csv edit or weekly schedule
│   └── daily-release.yml            # Auto-releases 1 puzzle/day at 00:00 UTC
├── vault/                           # Upcoming puzzles (hidden from live site)
└── public/                          # Deployed live by Cloudflare Pages
    ├── index.html                   # Complete game UI, scoring, streaks & share card
    ├── _headers                     # Cloudflare cache rules
    └── puzzles/
        ├── manifest.json            # Index of live puzzle dates
        └── 2026-12-14.json          # Starter puzzle (auto-upgrades to 25K words on first bake)
```

## 5-Minute Deployment Guide (Zero PC Needed After Upload)

### 1. Create a Private GitHub Repository
1. Create a new **Private** repo on GitHub named `triangulate`.
2. Upload all files from this folder into the repo root (preserving `.github/workflows/`, `scripts/`, `vault/`, and `public/`).
3. Go to **Settings → Actions → General → Workflow permissions**, ensure **Read and write permissions** is enabled, and save.

### 2. Run the First Puzzle Bake (Unlocks the Full 25,000-Word Dictionary)
1. Open the **Actions** tab in your GitHub repo.
2. Select **Bake Puzzles** → click **Run workflow** → **Run workflow**.
3. Wait ~1–2 minutes. GitHub's cloud server will bake all 15 puzzles in `queue.csv` into `vault/`, upgrade today's live puzzle to ~22,000+ words, and generate `vault/preview.md` so you can inspect the Top 5 answers right in your browser.

### 3. Deploy Live on Cloudflare Pages (Free & Unlimited Bandwidth)
1. Log in to the [Cloudflare Dashboard](https://dash.cloudflare.com/) → **Workers & Pages** → **Create application** → select **Pages** → **Import an existing Git repository**.
2. Connect your GitHub account and select your private `triangulate` repo.
3. Configure the build settings:
   - **Production branch:** `main`
   - **Framework preset:** `None`
   - **Build command:** `exit 0`
   - **Build output directory:** `public`
4. Click **Save and Deploy**. Your game will be live at `https://triangulate.pages.dev` (or your custom `.io` domain) within ~30 seconds, and will auto-update every midnight UTC!

### 4. Optional: Enable Hands-Off AI Puzzle Refills
If you never want to edit `queue.csv` manually:
1. Get a free API key from [Google AI Studio](https://aistudio.google.com/).
2. In your GitHub repo, go to **Settings → Secrets and variables → Actions → New repository secret**.
3. Name it `GEMINI_API_KEY` and paste your key.
4. Every Sunday at 02:00 UTC, `Bake Puzzles` will automatically ask Gemini for fresh 3-word trios whenever fewer than 10 future days remain, test each trio against the embedding model, keep only high-quality puzzles (top answer between 78% and 97%), and queue them up automatically.
