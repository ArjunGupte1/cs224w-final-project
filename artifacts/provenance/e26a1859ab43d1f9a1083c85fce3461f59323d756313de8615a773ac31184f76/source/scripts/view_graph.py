#!/usr/bin/env python3
"""Serve an existing graph export; no model loading required."""
import argparse
from pathlib import Path
import threading


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph_files', type=Path)
    parser.add_argument('--port', type=int, default=8041)
    args = parser.parse_args()
    path = args.graph_files.resolve()
    if not path.is_dir() or not list(path.glob('*.json')):
        parser.error('Expected an existing graph_files directory with JSON exports')
    from circuit_tracer.frontend.local_server import serve
    server = serve(data_dir=str(path), port=args.port)
    print(f'Graph viewer: http://localhost:{args.port}/index.html', flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.stop()


if __name__ == '__main__':
    main()
