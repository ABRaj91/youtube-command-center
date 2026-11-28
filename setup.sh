#!/bin/bash
# ============================================================
# YouTube Neural Hub — Setup Script
# ============================================================
set -e

echo "🎬 YouTube Neural Hub — Setup"
echo "============================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is required. Install it from https://python.org"
    exit 1
fi
echo "✅ Python 3 found: $(python3 --version)"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate
source venv/bin/activate
echo "✅ Virtual environment activated"

# Install dependencies
echo "📥 Installing dependencies..."
pip install -r requirements.txt --quiet
echo "✅ Dependencies installed"

# Check for client_secret.json
echo ""
if [ ! -f "client_secret.json" ]; then
    echo "⚠️  IMPORTANT: You need to set up Google OAuth credentials!"
    echo ""
    echo "   Follow these steps:"
    echo ""
    echo "   1. Go to https://console.cloud.google.com/"
    echo "   2. Create a new project (or select existing)"
    echo "   3. Enable these APIs:"
    echo "      - YouTube Data API v3"
    echo "      - YouTube Analytics API"
    echo "      - YouTube Reporting API"
    echo "   4. Go to 'Credentials' → 'Create Credentials' → 'OAuth 2.0 Client ID'"
    echo "   5. Application type: 'Web application'"
    echo "   6. Add authorized redirect URI: http://127.0.0.1:5050/api/auth/callback"
    echo "   7. Download the JSON and save it as 'client_secret.json' in this directory"
    echo ""
    echo "   Once you have client_secret.json, run this script again or start the server."
    echo ""
else
    echo "✅ client_secret.json found"
fi

# Create tokens directory
mkdir -p tokens
echo "✅ Tokens directory ready"

echo ""
echo "============================================"
echo "🚀 To start the dashboard:"
echo ""
echo "   source venv/bin/activate"
echo "   python3 app.py"
echo ""
echo "   Then open: http://127.0.0.1:5050"
echo "============================================"
