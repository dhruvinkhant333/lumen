#!/usr/bin/env python3
"""Install or remove the user-level Fedora desktop launcher (no sudo, stdlib only)."""

from __future__ import annotations

import argparse, os, shutil, subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER_SCRIPT = REPO_ROOT / "scripts" / "launch_companion.sh"
ICON_SOURCE = REPO_ROOT / "src" / "assistant" / "ui" / "static" / "lumen-icon.png"
DESKTOP_FILENAME = "aria-companion.desktop"
ICON_FILENAME = "lumen.png"


def _xdg_data_home() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    return Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")


def desktop_file_path() -> Path:
    return _xdg_data_home() / "applications" / DESKTOP_FILENAME


def icon_file_path() -> Path:
    return _xdg_data_home() / "icons" / "hicolor" / "512x512" / "apps" / ICON_FILENAME


def render_desktop_entry(launcher: Path = LAUNCHER_SCRIPT, repo_root: Path = REPO_ROOT, icon_path: Path | None = None) -> str:
    resolved_icon = icon_file_path() if icon_path is None else icon_path
    return (
        "[Desktop Entry]\nVersion=1.0\nType=Application\nName=Lumen\n"
        "Comment=Lumen — Local-first Desktop AI Companion\n"
        f"Exec={launcher}\nIcon={resolved_icon}\nPath={repo_root}\n"
        "Terminal=false\nCategories=Utility;Development;\nStartupNotify=true\n"
    )


def refresh_desktop_cache(apps_dir: Path) -> None:
    """Best-effort refresh of KDE/XDG desktop caches without failing if absent."""
    cmds = []
    if kbuild := shutil.which("kbuildsycoca6"):
        cmds.append([kbuild, "--noincremental"])
    if update_db := shutil.which("update-desktop-database"):
        cmds.append([update_db, str(apps_dir)])
    for cmd in cmds:
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=15)
        except (OSError, subprocess.SubprocessError):
            pass


def print_shortcut_tip(launcher: Path = LAUNCHER_SCRIPT) -> None:
    print("KDE Plasma shortcut tip: open System Settings -> Shortcuts -> Add New -> Command or Script.")
    print(f"Bind Meta+Shift+A (or preferred key) to: {launcher}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install user-level .desktop launcher for Lumen.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Print generated .desktop content without writing.")
    group.add_argument("--uninstall", action="store_true", help="Remove the installed .desktop launcher and icon.")
    args = parser.parse_args(argv)

    target, icon_target = desktop_file_path(), icon_file_path()
    if args.uninstall:
        removed = False
        for path in (target, icon_target):
            if path.is_file():
                path.unlink()
                print(f"Removed {path}")
                removed = True
        if not removed:
            print(f"Not installed ({target})")
        refresh_desktop_cache(target.parent)
        return 0

    content = render_desktop_entry(icon_path=icon_target)
    if args.dry_run:
        print(content, end="")
        return 0

    if not ICON_SOURCE.is_file():
        print(f"Missing icon file: {ICON_SOURCE}")
        return 1
    icon_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ICON_SOURCE, icon_target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    os.chmod(target, 0o755)
    refresh_desktop_cache(target.parent)
    print(f"Installed {target}\nInstalled {icon_target}")
    print_shortcut_tip()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
