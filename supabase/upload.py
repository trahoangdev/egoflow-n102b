"""Import a Studio QC export over a trusted PostgreSQL connection."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def build_query(snapshot):
    rows = snapshot["rows"]
    if not rows or not isinstance(rows, list) or len(rows) > 10000:
        raise ValueError("Invalid QC batch")
    seen = set()
    for row in rows:
        if row["track_id"] != snapshot["track"] or row["frame"] in seen:
            raise ValueError("Mixed track or duplicate frame")
        seen.add(row["frame"])
        points = row["points"]
        if points is not None and (type(points) is not int or points < 0):
            raise ValueError("Invalid point count")
    payload = json.dumps(snapshot, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()
    digest = hashlib.sha256(payload).hexdigest()
    return f"""
    with source as (select convert_from(decode('{payload.hex()}','hex'),'UTF8')::jsonb as doc)
    insert into egoflow.frame_qc(snapshot, scene, revision, track, frame, points, anchors, method, review_state)
    select '{digest}', doc->>'scene', (doc->>'revision')::bigint, doc->>'track',
        (item->>'frame')::integer, (item->>'points')::integer, item->'anchors', item->>'method', item->>'review'
    from source, jsonb_array_elements(doc->'rows') as item
    on conflict (snapshot,frame) do nothing;
    """


if __name__ == "__main__":
    if not os.getenv("PGSERVICE") and not os.getenv("PGHOST"):
        sys.exit("Set PGSERVICE or PGHOST for the intended project.")
    if not os.getenv("PGHOST", "").startswith("/"):
        os.environ["PGSSLMODE"] = "verify-full"
    query = build_query(json.loads(Path(sys.argv[1]).read_text()))
    subprocess.run(["psql", "-X", "-v", "ON_ERROR_STOP=1"], input=query, text=True, check=True)
