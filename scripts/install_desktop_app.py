#!/usr/bin/env python3
"""Install or remove the user-level Fedora desktop launcher (no sudo, stdlib only)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER_SCRIPT = REPO_ROOT / "scripts" / "launch_companion.sh"
DESKTOP_FILENAME = "aria-companion.desktop"


def desktop_file_path() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "applications" / DESKTOP_FILENAME


def render_desktop_entry(launcher: Path = LAUNCHER_SCRIPT, repo_root: Path = REPO_ROOT) -> str:
    return (
        "[Desktop Entry]\n"
        "Version=1.0\n"
        "Type=Application\n"
        "Name=Personal AI Companion\n"
        "Comment=Local-first Personal AI Companion (Aria)\n"
        f"Exec={launcher}\n"
        f"Path={repo_root}\n"
        "Terminal=false\n"
        "Categories=Utility;Development;\n"
        "StartupNotify=true\n"
    )


def print_shortcut_tip(launcher: Path = LAUNCHER_SCRIPT) -> None:
    print("KDE Plasma shortcut tip: open System Settings -> Shortcuts -> Add New -> Command or Script.")
    print(f"Bind Meta+Shift+A (or preferred key) to: {launcher}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install user-level .desktop launcher for Personal AI Companion.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Print generated .desktop content without writing.")
    group.add_argument("--uninstall", action="store_true", help="Remove the installed .desktop launcher.")
    args = parser.parse_args(argv)

    target = desktop_file_path()
    if args.uninstall:
        if target.is_file():
            target.unlink()
            print(f"Removed {target}")
        else:
            print(f"Not installed ({target})")
        return 0

    content = render_desktop_entry()
    if args.dry_run:
        print(content, end="")
        return 0

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    os.chmod(target, 0o755)
    print(f"Installed {target}")
    print_shortcut_tip()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
