from pathlib import Path
import shutil
import sys
from runtime import build_runtime

source = Path(__file__).resolve().parent
package = source.parent / "n1_02b"
target = Path(sys.argv[1]).resolve()
target.mkdir(parents=True, exist_ok=False)
shutil.copytree(source / "api", target / "api", ignore=shutil.ignore_patterns("__pycache__"))
shutil.copyfile(source / "vercel.json", target / "vercel.json")
shutil.copytree(package / "web", target / "public")
shutil.copyfile(target / "public" / "index.html", target / "public" / "home" / "index.html")
(target / "n1_02b").mkdir()
for module in package.glob("*.py"):
    shutil.copyfile(module, target / "n1_02b" / module.name)
shutil.copytree(package / "data" / "models", target / "n1_02b" / "data" / "models")
client = target / "public" / "js" / "api.js"
shutil.copyfile(source / "demo.js", client.with_name("demo.js"))
original = client.read_text()
start = original.index("  const headers = {")
end = original.index("  const text = await resp.text();")
client.write_text('import { demoRequest } from "./demo.js";\n' + original[:start]
                  + "  const resp = await demoRequest(method, path, body, signal);\n" + original[end:])
worker = client.with_name("lidar-color-worker.js")
old = 'fetch(`${base}/points3d?stride=1&max_points=200000`, { signal })'
new = 'fetch("/api/studio", { method: "POST", signal, headers: {"Content-Type":"application/json"}, body: JSON.stringify({history:[], command:["GET", `${base}/points3d?stride=1&max_points=200000`, {}]}) })'
assert old in worker.read_text()
worker.write_text(worker.read_text().replace(old, new))
build_runtime(target / 'public' / 'engine')
print(target)
