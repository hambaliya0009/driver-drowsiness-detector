# Putting the demo online for free (no card, no subscription)

Everything here uses free plans that don't ask for payment details (as of Nov 2026; check each site's
pricing page if in doubt). It's fine for a portfolio demo with a modest number of visitors.

| Piece | Service | Free plan limits that matter |
|---|---|---|
| Website + live demo (model runs in the visitor's browser) | **GitHub Pages** | Public repo; site up to 1 GB; ~100 GB traffic a month. Each visitor downloads the ~40 MB model + runtime once. |
| Private queue for corrections | **Supabase** | 1 GB file storage (~5,000 photos), 2 projects. **Pauses after 7 days with no activity**: open the dashboard and click "Restore" (free). |
| Reviewing and retraining | **Your PC** | Nothing to pay. Retraining on a CPU takes roughly 10-30 minutes (my estimate). |

Why not Hugging Face Spaces: since mid-2026, several users have reported that new free accounts can't create Gradio or
Docker Spaces without the paid PRO plan. Only static pages remain free there. These are community reports, not an
official Hugging Face announcement, but a static GitHub Pages site avoids the question.

The step-by-step for GitHub is in [GITHUB_GUIDE.md](GITHUB_GUIDE.md). This file covers Supabase and the review/retrain loop.

## 1. Supabase project

1. Sign in at https://supabase.com with **Continue with GitHub**. Create a project named `drowsiness-demo` on the
   **Free** plan, in the region nearest you. Save the generated database password somewhere safe (you won't need it here).
2. When it's ready: left menu **SQL Editor** > **New query**. Paste everything from `supabase/setup.sql` and click **Run**.
   It should say "Success. No rows returned." Running it twice is harmless.
3. Check: **Table Editor** shows a `submissions` table, and **Storage** shows a private bucket `submissions`.
4. Get two values from **Project Settings > API Keys** (in some versions it's under **Data API** / **API**):
   * **Project URL**, like `https://abcdefghijkl.supabase.co`
   * the **publishable key** (`sb_publishable_...`). If you only see "anon" and "service_role", the **anon** key is the publishable one.
   * the **secret key** (`sb_secret_...`, or the legacy **service_role** key). **This one stays on your PC.**
     Never paste it into `config.js`, a commit, a chat or a screenshot.

## 2. Connect the website

Edit `docs/config.js`:

```js
SUPABASE_URL: "https://abcdefghijkl.supabase.co",
SUPABASE_PUBLISHABLE_KEY: "sb_publishable_...",
CONTACT: "https://www.linkedin.com/in/your-profile",   // shown in the consent text
```

The publishable key is designed to be public. The rules in `setup.sql` only let it upload a *pending* photo and add
its row, and withdraw a submission with its delete code. It can't read, list, approve or delete anything else.
Commit and push (GITHUB_GUIDE.md, step 6), then send yourself one test correction from the live site.

## 3. Review corrections (on your PC)

One-time setup, in the repo's `app` folder:

```
pip install -r requirements.txt
```

Each time (Windows PowerShell; on macOS/Linux use `export NAME=value`):

```
$env:SUPABASE_URL="https://abcdefghijkl.supabase.co"
$env:SUPABASE_SECRET_KEY="sb_secret_..."
$env:ADMIN_PASSWORD="any-password-you-like"
python app.py
```

Open http://127.0.0.1:7860, go to **4 · Review**, type the password, click **Open review queue**. For each photo:
fix the class or box if needed, then **Approve** (it becomes training data) or **Reject** (it's deleted).
Opening the queue also erases photos that visitors withdrew and anything unreviewed for 30 days, so open it at least
once a week. That also stops Supabase from pausing.

Tip: to avoid retyping, save the three `$env:` lines in a file named `owner.env.ps1` inside `app` and run
`. .\owner.env.ps1` before `python app.py`. The `.gitignore` already keeps any `owner.env*` file out of git.

## 4. Retrain (on your PC)

Needs the original project folder next to the repo (`FinalProject Folder`, with `yolov5` and `data_split`),
and `pip install -r requirements-retrain.txt`. Then, with the same `SUPABASE_*` variables set:

```
python retrain.py
```

It downloads only approved photos, holds out 1 in 5 of them for testing, fine-tunes the current model, and replaces
`docs/model/best.onnx` **only if** the new model is at least as good on new faces and not more than 0.02 mAP worse on
the original 16 test photos. It skips the run if fewer than 10 new photos were approved (`--force` to override).
After a successful run, commit and push `docs/model/best.onnx`. The website uses it within a minute or two.

To make it weekly on Windows: Task Scheduler > Create Basic Task > Weekly > Start a program `python` with argument
`retrain.py` and "Start in" set to the `app` folder. Set `SUPABASE_URL` and `SUPABASE_SECRET_KEY` as user environment
variables first (Start > "Edit environment variables for your account"). The push stays manual, so you check
the scores before anything goes live.

## What was and wasn't tested

* Tested here: the website in Chromium with a simulated webcam (live alert, snapshot, drawing a box, sending,
  wrong-code delete), the owner review tool, the full queue logic against a local imitation of Supabase's API, and
  `setup.sql` on a real PostgreSQL 16 with Supabase-like roles (visitors can insert pending rows/photos only, can't
  read or update, and delete-by-code works).
* Not tested: the real Supabase service and real GitHub Pages. If sending fails with a 401/403 error, the most likely
  cause is the key type. Try the legacy **anon** key in `config.js`.

## Privacy checklist

Built in: opt-in consent text before sending, 18+/own face only, webcam only (no file upload), no names or accounts,
photos re-encoded (drops GPS and other hidden data), delete code for every submitter, rejected photos deleted,
30-day limit on unreviewed photos, at most 5 sends per visit, JPEG-only uploads up to 2 MB.

Still on you: put a real contact in `CONTACT`, keep the bucket private, never publish approved photos without asking
each person again. If you plan to promote it widely, or to people in the EU or Illinois (strict biometric laws),
get the consent text checked. I'm not a lawyer, and this is a sensible starting point, not legal advice.
