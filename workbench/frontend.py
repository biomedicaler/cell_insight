"""Serve only a built UI and its assets; never serve workspace files."""
from pathlib import Path
import re

from fastapi import HTTPException, Request
from starlette.responses import FileResponse

from .paths import WorkspacePaths

_PAGE = re.compile(r"/(?:overview|settings|training/new|training/tasks(?:/[0-9a-f-]{36})?|runs/[0-9a-f-]{36})?\Z")
_ASSET = re.compile(r"/assets/[A-Za-z0-9_.-]+\.(?:js|css|svg|png|ico|woff2?)\Z")


def is_frontend_path(path: str) -> bool:
    return bool(_PAGE.fullmatch(path) or _ASSET.fullmatch(path))


def install_frontend(app, directory: Path):
    paths = WorkspacePaths(directory)
    index = paths.resolve('index.html', must_exist=True, for_write=True)
    if not index.is_file():
        raise ValueError('Built frontend index.html is missing')

    @app.api_route('/{ui_path:path}', methods=['GET', 'HEAD'], include_in_schema=False)
    async def frontend(request: Request, ui_path: str):
        path = '/' + ui_path
        if not is_frontend_path(path):
            raise HTTPException(404)
        relative = path[1:] if _ASSET.fullmatch(path) else 'index.html'
        try:
            file = paths.resolve(relative, must_exist=True, for_write=True)
        except ValueError:
            raise HTTPException(404) from None
        if not file.is_file():
            raise HTTPException(404)
        return FileResponse(file, headers={
            'X-Content-Type-Options': 'nosniff',
            'Content-Security-Policy': "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:; font-src 'self' data:; connect-src 'self' ws://127.0.0.1:* ws://localhost:*; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        })
