// Settings for the public demo page. Fill these in after creating your free Supabase project
// (Project Settings > API). Leave them empty and the page still works; only "send a correction" is off.
//
// The publishable (anon) key is MEANT to be public: it can only do what supabase/setup.sql allows
// (upload a pending photo, withdraw it with its code). NEVER put the secret / service_role key here.
window.DEMO_CONFIG = {
  SUPABASE_URL: "https://pdrgmshzymqkheetwedk.supabase.co",
  SUPABASE_PUBLISHABLE_KEY: "sb_publishable_zYivF6Y2KvUswXGAcf3VTg_P6XwXLSn",
  ALERT_SECONDS: 2,             // seconds of continuous "drowsy" before the pull-over alert
  CONFIDENCE: 0.5,
  CONTACT: "",                  // e.g. a link to your LinkedIn or GitHub profile, shown in the consent text
};
