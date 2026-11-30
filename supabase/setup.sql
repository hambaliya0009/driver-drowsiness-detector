-- One-time setup for the free Supabase project that stores visitor corrections.
-- Paste all of this into Supabase: SQL Editor > New query > Run.
--
-- What visitors (the public web page, using the publishable/anon key) can do:
--   * upload a JPEG to submissions/pending/<id>.jpg      (cannot read, list, overwrite or delete)
--   * add one row to public.submissions as 'pending'      (cannot read or change rows)
--   * call delete_submission(id, code) to withdraw their own photo
-- Everything else (reading, approving, deleting) needs the secret key, which only your PC has.

create table if not exists public.submissions (
  id                 text primary key check (id ~ '^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}$'),
  class              text not null check (class in ('awake', 'drowsy')),
  box_norm_xyxy      jsonb not null,
  model_guess        jsonb,
  consent            jsonb not null,
  delete_code_sha256 text not null check (delete_code_sha256 ~ '^[0-9a-f]{64}$'),
  status             text not null default 'pending'
                     check (status in ('pending', 'approved', 'deleted_by_user')),
  created_at         timestamptz not null default now(),
  approved_at        timestamptz
);

alter table public.submissions enable row level security;

revoke all on public.submissions from anon, authenticated;
grant insert on public.submissions to anon;

drop policy if exists "visitors add pending submissions" on public.submissions;
create policy "visitors add pending submissions" on public.submissions
  for insert to anon
  with check (
    status = 'pending'
    and approved_at is null
    and (consent ->> 'accepted')::boolean is true
    and created_at > now() - interval '5 minutes'
    and created_at < now() + interval '5 minutes'
  );
-- No select / update / delete policies for anon: visitors can't read or change anything.

-- Withdraw a submission with its delete code. Marks the row; the owner's review tool then erases
-- the photo file (the web page has no permission to delete files itself).
create or replace function public.delete_submission(p_id text, p_code text)
returns boolean
language plpgsql
security definer
set search_path = public
as $$
declare n int;
begin
  update public.submissions
     set status = 'deleted_by_user'
   where id = p_id
     and status <> 'deleted_by_user'
     and delete_code_sha256 = encode(sha256(convert_to(trim(p_code), 'UTF8')), 'hex');
  get diagnostics n = row_count;
  return n > 0;
end;
$$;
revoke all on function public.delete_submission(text, text) from public;
grant execute on function public.delete_submission(text, text) to anon;

-- Private bucket: JPEG only, max 2 MB per photo.
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('submissions', 'submissions', false, 2097152, array['image/jpeg'])
on conflict (id) do update
  set public = false, file_size_limit = 2097152, allowed_mime_types = array['image/jpeg'];

drop policy if exists "visitors upload pending photos" on storage.objects;
create policy "visitors upload pending photos" on storage.objects
  for insert to anon
  with check (
    bucket_id = 'submissions'
    and name ~ '^pending/[0-9]{8}-[0-9]{6}-[0-9a-f]{8}\.jpg$'
  );
