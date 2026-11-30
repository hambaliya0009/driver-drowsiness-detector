# Putting the project on GitHub (free), step by step

Result: a public repo `driver-drowsiness-detector` with your code, and a free live demo at
`https://YOUR-USERNAME.github.io/driver-drowsiness-detector/`. You'll use GitHub Desktop, so no git commands
are needed (command-line version at the end).

## What goes in, and what stays out

| In the repo (public) | Kept out (private, on your PC only) |
|---|---|
| Website (`docs/`), including the trained model `docs/model/best.onnx` (28 MB) | Your 80 face photos and labels (`data/`, `data_split/`) |
| Owner tools, retrain script, tests (`app/`) | `.pt` weight files and training runs (big, and the ONNX file is enough) |
| Supabase rules (`supabase/setup.sql`) | The `yolov5/` code folder (anyone can get it from Ultralytics) |
| Split script, dataset config, result charts (`training/`) | The Supabase **secret** key, your admin password, any `.env` file |
| Notebooks with outputs cleared, annotation tools, write-ups | Visitor photos (they live only in your private Supabase bucket) |

`.gitignore` already enforces the right-hand column. The three screenshots in `docs/img/` show your face.
They're useful in the README, but delete them before publishing if you'd rather not show it.

## Step 1. Put the folder in the right place

Download the `github_repo` folder from the project files and rename it `driver-drowsiness-detector`. Put it
**next to** your original project folder, like this:

```
Documents\DrowsinessProject\
    FinalProject Folder\           <- original (photos, yolov5, weights): stays private
    driver-drowsiness-detector\    <- this repo: goes on GitHub
```

The retrain script and tools look for `..\FinalProject Folder`, so keep that layout.

## Step 2. Quick safety check before the first upload

* Open `docs\config.js`. It may contain the Supabase URL and the **publishable** key. It must **not** contain
  anything starting with `sb_secret_`, or the legacy `service_role` key.
* No `.jpg` photos anywhere except what you chose to keep in `docs\img\` (those are `.png` screenshots).

## Step 3. Create the repository with GitHub Desktop

1. Open GitHub Desktop (signed in). **File > Add local repository…**, choose the `driver-drowsiness-detector` folder.
2. It says "This directory does not appear to be a Git repository". Click **create a repository** in that message.
3. Name `driver-drowsiness-detector`. Add a description: "Live drowsiness detection in the browser (YOLOv5 → ONNX)
   with a human-reviewed learning loop". Leave **Git ignore** and **License** on *None* (the folder already has both).
   Click **Create repository**.
4. The left panel lists the files for the first commit. Scroll through it: you should see no `.pt` files and no
   `data` folders. Type "First version" in Summary and click **Commit to main**.
5. Click **Publish repository**. **Untick "Keep this code private"** (free GitHub Pages needs a public repo). Publish.

The upload is about 45 MB and takes a minute or two.

## Step 4. Turn on the free website (GitHub Pages)

1. On github.com, open your repo > **Settings** > **Pages** (left menu).
2. Under "Build and deployment": Source **Deploy from a branch**, Branch **main**, folder **/docs**. Click **Save**.
3. Wait 1-2 minutes and refresh. The page shows "Your site is live at https://YOUR-USERNAME.github.io/driver-drowsiness-detector/".
4. Open it on your phone or laptop, press **Start camera**, and allow the camera.

## Step 5. Polish the repo page (recruiters see this first)

1. In `README.md`, replace `YOUR-USERNAME` in the first link with your GitHub username.
2. On the repo's main page, click the ⚙️ next to **About**. Tick "Use your GitHub Pages website" and add topics:
   `computer-vision`, `yolov5`, `object-detection`, `onnx`, `data-annotation`, `human-in-the-loop`, `driver-safety`.
3. On your GitHub profile: **Customize your pins** > pin this repo.
4. Put the live-demo link on your CV and LinkedIn. The demo works without anyone installing anything.

## Step 6. Updating later

Whenever you change a file (for example `docs\config.js` after creating Supabase, or a new `docs\model\best.onnx`
after `retrain.py` promotes a better model):

1. Open GitHub Desktop. Your changes are listed on the left.
2. Write a short summary (e.g. "Connect Supabase", "Model retrained on 40 approved photos"). Click **Commit to main**.
3. Click **Push origin**. The website updates within a minute or two (hard-refresh with Ctrl+F5).

## Linking it all together

* README → live demo link (step 5) and the demo page → "Source code on GitHub" (added automatically in the footer).
* Supabase doesn't need a link to GitHub. The website talks to it using the URL and publishable key in `config.js`.

## Command-line alternative

```
cd "Documents\DrowsinessProject\driver-drowsiness-detector"
git init -b main
git add .
git status            # check: no .pt, no data folders, no secrets
git commit -m "First version"
# create an EMPTY public repo named driver-drowsiness-detector on github.com first (no README), then:
git remote add origin https://github.com/YOUR-USERNAME/driver-drowsiness-detector.git
git push -u origin main
```

If a push is ever rejected for a file over 100 MB, that file shouldn't be in the repo. Check `.gitignore`.
The biggest file here is the 28 MB model, well under the limit.
