"""Explicit single-process, loopback-only Workbench entry point."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in {'inspect', 'backup', 'restore', 'migrate'}:
        from .maintenance import main as maintenance
        return maintenance(argv)
    parser = argparse.ArgumentParser(description="Local Cell Insight Workbench. Management shutdown leaves independent Workers running. Maintenance: inspect / backup / restore / migrate.")
    parser.add_argument("--workspace", type=Path, required=True, help="Absolute local workspace path (read-only unless task management is enabled)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dev-origin", action="append", default=[], help="Explicit loopback frontend origin, including port")
    parser.add_argument("--enable-task-management", action="store_true",
                        help="Initialize SQLite and start one Supervisor with training, preflight and monitoring")
    parser.add_argument('--serve-ui', action='store_true', help='Serve the bundled production UI on the same loopback port')
    parser.add_argument('--ui-dir', type=Path, help='Explicit absolute Vite dist directory (requires --serve-ui)')
    args = parser.parse_args(argv)
    if args.ui_dir is not None and not args.serve_ui:
        parser.error('--ui-dir requires --serve-ui')
    try:
        import uvicorn
        from .app import AppSettings, create_app
    except ImportError:
        parser.error("Workbench dependencies are missing. Install the optional cellinsight[workbench] extra before running this entry.")
    try:
        if args.enable_task_management and os.name == 'nt':
            from .processes.identity import observe
            if Path(observe().executable).resolve() != Path(sys.executable).resolve():
                parser.error('Windows Python redirector is unsupported for Worker identity. Use the direct Conda python.exe, not a venv launcher.')
        supplied = os.environ.get("CELL_INSIGHT_WORKBENCH_SESSION")
        options = {"session_token": supplied} if supplied is not None else {}
        settings = AppSettings(workspace=args.workspace, port=args.port,
                               development_origins=tuple(args.dev_origin),
                               enable_task_management=args.enable_task_management,
                               frontend_dir=(args.ui_dir or Path(__file__).resolve().parent / 'static') if args.serve_ui else None,
                               **options)
        app = create_app(settings)
    except ValueError as exc:
        parser.error(str(exc))
    label = "Workbench task management" if settings.enable_task_management else "Workbench foundation"
    print(f"{label}: http://127.0.0.1:{settings.port}/api/v1/health", flush=True)
    if args.serve_ui:
        print(f"Training UI: http://127.0.0.1:{settings.port}/", flush=True)
    if supplied is None:
        print(f"Local X-Workbench-Session (this process only): {settings.session_token}", flush=True)
    else:
        print("Local session supplied through CELL_INSIGHT_WORKBENCH_SESSION.", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=settings.port, workers=1, reload=False,
                proxy_headers=False, access_log=False, server_header=False, lifespan="on",
                ws="websockets-sansio" if settings.enable_task_management else "none",
                ws_max_size=16384)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
