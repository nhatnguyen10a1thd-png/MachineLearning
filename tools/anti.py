"""Gửi một lượt giao việc hoặc phản hồi từ Codex tới Antigravity CLI."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import UUID


AGY = Path.home() / ".gemini" / "bin" / "agy.exe"
MODEL = "gemini-helium-medium"
SETTINGS = {
    "agentMode": "",
    "permissions": {
        "deny": [
            "read_file(*)", "write_file(*)", "command(*)",
            "read_url(*)", "execute_url(*)", "mcp(*)",
        ],
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reply", type=UUID, help="ID phiên Gemini cần phản hồi")
    parser.add_argument("task", help="Mô tả đã lọc sẽ gửi đến Gemini, không kèm mã riêng tư")
    args = parser.parse_args()
    if not args.task.strip():
        parser.error("Thiếu nội dung giao việc.")
    if not AGY.is_file():
        sys.exit(f"Không tìm thấy Antigravity CLI ở {AGY}")

    command = [
        str(AGY), "--sandbox", "--disable-slash-commands", "--model", MODEL,
        "--output-format", "json", "--print-timeout", "5m",
        "--settings", json.dumps(SETTINGS),
    ]
    if args.reply:
        command.extend(["--conversation", str(args.reply)])
    prompt = (
        "Bạn là Gemini, lập trình viên do Codex phụ trách. Chỉ dùng nội dung tin nhắn. "
        "Không dùng công cụ, đọc tệp, chạy lệnh hay gọi agent khác. "
        "Trả trực tiếp mã đề xuất hoặc nhận xét ngắn "
        "bằng tiếng Việt. Codex sẽ duyệt, áp dụng và kiểm thử.\n" + args.task
    )
    # Keep stderr visible because the CLI can report a blocked tool even on success.
    try:
        # Start outside the repo so project files and instructions are not auto-loaded.
        with TemporaryDirectory(prefix="codex-anti-") as workspace:
            proc = subprocess.run(
                [*command, "--print", prompt], cwd=workspace, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, encoding="utf-8", timeout=330,
            )
        result = json.loads(proc.stdout)
    except subprocess.TimeoutExpired:
        sys.exit("Antigravity quá thời gian chờ.")
    except (OSError, ValueError) as exc:
        sys.exit(f"Không lấy được phản hồi JSON từ Antigravity. {exc}")
    if not isinstance(result, dict):
        sys.exit("Phản hồi Antigravity sai định dạng.")
    if proc.returncode or result.get("status") != "SUCCESS":
        sys.exit(str(result.get("error") or result.get("status") or "Antigravity gặp lỗi."))
    try:
        session = UUID(str(result.get("conversation_id")))
    except ValueError:
        sys.exit("Antigravity không trả ID phiên hợp lệ.")
    if args.reply and args.reply != session:
        sys.exit("ID phản hồi không trùng với phiên được giao.")
    answer = result.get("response")
    if not isinstance(answer, str) or not answer.strip():
        sys.exit("Gemini chưa trả nội dung.")
    print(f"{MODEL} | --reply {session}")
    print(answer.strip())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
