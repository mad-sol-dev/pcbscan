"""Command line: pcbscan gui | run | init"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pcbscan", description="Turn board scans into KiCad tracks")
    sub = ap.add_subparsers(dest="cmd")
    g = sub.add_parser("gui", help="start the GUI (default)")
    g.add_argument("project", nargs="?")
    r = sub.add_parser("run", help="compute and export a project without the GUI")
    r.add_argument("project")
    r.add_argument("-o", "--output")
    r.add_argument("--no-nets", action="store_true", help="do not assign nets on export")
    i = sub.add_parser("init", help="create a new project file")
    i.add_argument("project")
    i.add_argument("--scan", required=True)
    i.add_argument("--board", required=True)
    i.add_argument("--layer", default="B.Cu", choices=["B.Cu", "F.Cu"])
    a = ap.parse_args(argv)
    if a.cmd == "run":
        from .project import Project, Session
        p = Project(a.project)
        s = Session(p)
        s.run()
        print(json.dumps(s.quality, indent=2, ensure_ascii=False))
        info = s.export(a.output, with_nets=not a.no_nets)
        print(json.dumps(info, indent=2, ensure_ascii=False))
    elif a.cmd == "init":
        from .project import Project
        p = Project()
        p.path = a.project
        p.scan = p.relpath(a.scan)
        p.board = p.relpath(a.board)
        p.layer = a.layer
        p.save()
        print("created:", a.project)
    else:
        from .gui import run_gui
        sys.exit(run_gui(getattr(a, "project", None)))


if __name__ == "__main__":
    main()
