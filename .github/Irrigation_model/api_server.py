"""
Simple Python API Server for Irrigation XAI System
Lightweight alternative to Flask/PHP
"""

from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import sys
import os
from urllib.parse import urlparse, parse_qs
from prediction_helper import predict_and_explain

class APIHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        """Handle GET requests"""
        path = urlparse(self.path).path

        if path == '/api/health':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            response = {
                "status": "healthy",
                "api": "Python",
                "version": "1.0.0"
            }
            self.wfile.write(json.dumps(response).encode())

        elif path == '/api/model-info':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            response = get_model_info()
            self.wfile.write(json.dumps(response).encode())

        else:
            self.send_response(404)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps({"error": "Not found"}).encode())

    def do_POST(self):
        """Handle POST requests"""
        path = urlparse(self.path).path
        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length)

        try:
            data = json.loads(body) if body else {}
        except:
            data = {}

        if path == '/api/predict-with-explain':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()

            features = data.get('features', [])
            response = predict_and_explain(features)
            self.wfile.write(json.dumps(response).encode())

        else:
            self.send_response(404)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps({"error": "Not found"}).encode())

    def do_OPTIONS(self):
        """Handle CORS preflight"""
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def log_message(self, format, *args):
        """Suppress default logging"""
        pass


if __name__ == '__main__':
    port = 8000
    server_address = ('', port)
    httpd = HTTPServer(server_address, APIHandler)

    print("=" * 50)
    print("Irrigation XAI - Python API Server")
    print("=" * 50)
    print(f"\nStarting API on http://localhost:{port}")
    print(f"   Health: http://localhost:{port}/api/health")
    print(f"   Info:   http://localhost:{port}/api/model-info")
    print(f"   POST /api/predict-with-explain")
    print("\n[OK] API Server Ready!")
    print("=" * 50 + "\n")
    print("Press Ctrl+C to stop...\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[OK] API Server stopped")
        sys.exit(0)
