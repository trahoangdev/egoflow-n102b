"""Package a previously tested static + API build. No datasets, logs or credentials."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
FOLDERS = ("api", "n1_02b", "public")
EXCEPTIONS = {"public/engine/studio-core.zip", "public/engine/python_stdlib.zip"} | {
    "public/home/assets/street/asphalt012_"+kind+"_1k.jpg" for kind in ("color","normal_gl","roughness")
}
INSTRUCTIONS = """# EgoFlow · Chạy không cần mạng

Trên máy Mac có Python 3.11 trở lên, nháy đúp Mo-EgoFlow.command. Trình duyệt mở bài tập F0. Nếu trình duyệt mặc định thiếu WebGL, sao chép đường dẫn Terminal in ra vào Chrome. Để nguyên cửa sổ Terminal khi trình diễn. Nhấn Ctrl+C khi xong.

Có thể chạy trực tiếp trong thư mục này bằng `python3 -B preview.py . 18716 --open-browser`. Trên Windows dùng `py -3.12 -B preview.py . 18716 --open-browser`. Cổng chỉ mở trên máy này. Nếu cổng bận, dùng đường dẫn tạm in trong Terminal. Mỗi cổng và trình duyệt có vùng lưu riêng.

1. Làm theo hướng dẫn trong Chi tiết vật thể. Chọn F4, điền vị trí mẫu, nhấn K. F8 có ngoại suy. F12 chỉ có Preview. Chọn F15, điền vị trí mẫu rồi nhấn K.
2. Đối chiếu ảnh và điểm, xử lý cảnh báo rồi duyệt từng hộp nháp. Chọn Kiểm tra và xuất. JSON có 16 khung và ba mốc F0, F4, F15 nếu hoàn tất bài mẫu. Lưu tệp trước khi đóng tab.
3. Về trang chủ bằng logo để xem Kết quả hoặc mở ZIP của nhóm. Gói này chỉ gồm ứng dụng và các cảnh mô phỏng. Dữ liệu thật cần chọn riêng trên máy. Mở lại cùng ZIP bằng cùng địa chỉ để khôi phục tiến độ cục bộ.

Đặt lại bài mẫu trong Cài đặt và phím tắt → Đặt lại phiên. Thao tác này trong chế độ ZIP sẽ xóa tiến độ cục bộ của tất cả cảnh trong ZIP đang mở. Xuất trước khi đặt lại.
"""


def pack(build, dest):
    build = build.resolve(strict=True)
    if not (build/"public/engine/studio-core.zip").is_file() or not (build/"api/studio.py").is_file():
        raise ValueError("Build with hosting/build.py first")
    dest = dest.resolve()
    if build == dest or build in dest.parents or dest.with_suffix(".zip").exists():
        raise ValueError("Choose a new folder outside the build")
    dest.mkdir(parents=True, exist_ok=False)
    for folder in FOLDERS:
        for source in sorted((build/folder).rglob("*")):
            rel = source.relative_to(build)
            if "__pycache__" in rel.parts or source.name==".DS_Store":
                continue
            if source.is_symlink() or any(p.startswith(".") for p in rel.parts):
                raise ValueError(f"Unexpected private file {rel}")
            if not source.is_file():
                continue
            if source.suffix.lower() in (".csv",".jpg",".jpeg",".sqlite",".sqlite3",".db",".pcd",".bin",".env",".log",".zip") and rel.as_posix() not in EXCEPTIONS:
                raise ValueError(f"Unexpected data file {rel}")
            target = dest/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
    shutil.copyfile(HERE.parent/"preview.py", dest/"preview.py")
    launcher=dest/"Mo-EgoFlow.command"
    shutil.copyfile(HERE/"launch.command", launcher)
    launcher.chmod(0o755)
    (dest/"DOC-TRUOC.md").write_text(INSTRUCTIONS, encoding="utf-8")
    files=sorted(f for f in dest.rglob("*") if f.is_file())
    manifest=dest/"SHA256SUMS.txt"
    manifest.write_text("".join(sha256(f.read_bytes()).hexdigest()+"  "+f.relative_to(dest).as_posix()+"\n" for f in files))
    with ZipFile(dest.with_suffix(".zip"),"x",compression=ZIP_DEFLATED,compresslevel=6) as archive:
        for path in [*files,manifest]:
            archive.write(path, Path("EgoFlow-Offline") / path.relative_to(dest))
    print(dest, len(files), "files", sha256(dest.with_suffix(".zip").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("build",type=Path)
    parser.add_argument("dest",type=Path)
    args=parser.parse_args()
    pack(args.build,args.dest)
