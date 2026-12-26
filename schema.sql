create table thiep(id uuid primary key default gen_random_uuid(), chu uuid not null default auth.uid() references auth.users, slug text unique not null check(slug ~ '^[a-z0-9-]{3,60}$'), data jsonb not null);
create table rsvp(id bigint generated always as identity primary key, thiep_id uuid not null references thiep on delete cascade, ten text not null check(length(ten) between 1 and 80), den boolean not null, so int not null check(so between 0 and 10), loi text check(length(loi)<=500), luc timestamptz default now());
alter table thiep enable row level security;
alter table rsvp enable row level security;
create policy chu_thiep on thiep for all to authenticated using(chu=auth.uid()) with check(chu=auth.uid());
create policy chu_doc on rsvp for select to authenticated using(exists(select 1 from thiep t where t.id=thiep_id and t.chu=auth.uid()));
create function xem_thiep(s text) returns table(id uuid,data jsonb) language sql security definer set search_path=public as $$ select id,data-'khach' from thiep where slug=s $$;
create function gui_rsvp(t uuid,ten text,den boolean,so int,loi text) returns void language sql security definer set search_path=public as $$ insert into rsvp(thiep_id,ten,den,so,loi) values(t,ten,den,so,loi) $$;
