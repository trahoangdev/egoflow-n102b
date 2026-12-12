#!/bin/bash
set -eu
cd "$(dirname "$0")"
for python in "../../.venv/bin/python" /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 python3.12 python3 /opt/homebrew/bin/python3; do
    if "$python" -B -c 'import sqlite3, sys; assert sys.version_info >= (3,11)' >/dev/null 2>&1; then
        exec "$python" -B preview.py . 18716 --open-browser
    fi
done
echo "Cần Python 3.11 trở lên kèm sqlite3. Chạy python3.12 -B preview.py . 18716 --open-browser trong thư mục này."
exit 1
