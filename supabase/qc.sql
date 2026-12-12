begin;
create schema if not exists egoflow;
revoke all on schema egoflow from public;
create table if not exists egoflow.frame_qc (
    snapshot text not null,
    scene text not null,
    revision bigint not null check (revision >= 0),
    track text not null,
    frame integer not null check (frame >= 0),
    points integer check (points >= 0),
    anchors jsonb not null check (jsonb_typeof(anchors) = 'array'),
    method text not null,
    review_state text not null,
    recorded_at timestamptz not null default now(),
    primary key(snapshot, frame)
);
alter table egoflow.frame_qc enable row level security;
revoke all on egoflow.frame_qc from public;
commit;
