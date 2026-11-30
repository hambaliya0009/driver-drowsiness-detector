**What you share.** One photo of your face, the answer you picked, the box you drew, the model's guess and the time. No name, email, account or location. The photo is re-saved, which removes hidden data such as GPS.

**Why.** To retrain this detector so it works for more faces than the one person it was trained on.

**Who sees it.** Only the project owner, who reviews each photo by hand. Rejected photos are deleted. Approved photos become training data for this model. They are never published.

**Where.** In a private storage bucket (Supabase) that only the owner can open. The web page can add photos but cannot read them.

**How long.** Unreviewed photos are deleted after 30 days. Approved photos are kept while the project runs, unless you delete yours.

**Your choice.** Optional. You can delete your photo any time with the ID and code you get after sending. It is removed from the queue and training data at once, and the file is erased the next time the owner opens the review tool. A model already trained with your photo can't "unlearn" it, but it won't be used for any later training.

**Who can take part.** Adults (18+) only, and only your own face.

(The same text is shown on the web page, in docs/app.js. Keep the two in sync.)
