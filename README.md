# 🎬 YouTube Neural Hub

A unified command center dashboard for managing and monitoring multiple YouTube channels from a single interface.

![Neural Hub](https://img.shields.io/badge/Neural_Hub-YouTube_Dashboard-red?style=for-the-badge&logo=youtube)

## Features

- **Multi-Account Dashboard** — Monitor 3 YouTube channels in one place
- **Real-time Analytics** — Views, watch time, subscribers, revenue, CTR, impressions
- **Trending Detection** — See which of your videos are trending
- **Weekly Performance Charts** — Best vs worst performing content, week over week
- **Global Community Insights** — Trending topics in your niche with actionable suggestions
- **Competitor Benchmarking** — See how you stack up against similar channels
- **Auto-refresh** — Data refreshes every 5 minutes
- **Secure OAuth 2.0** — Industry-standard authentication, tokens stored locally

## Prerequisites

- Python 3.9+
- A Google Cloud Project with the following APIs enabled:
  - YouTube Data API v3
  - YouTube Analytics API
  - YouTube Reporting API

## Quick Start

### 1. Clone & Setup

```bash
cd youtube-command-center
chmod +x setup.sh
./setup.sh
```

### 2. Create Google OAuth Credentials

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project (or select an existing one)
3. Navigate to **APIs & Services** → **Library**
4. Enable these APIs:
   - **YouTube Data API v3**
   - **YouTube Analytics API**  
   - **YouTube Reporting API**
5. Go to **APIs & Services** → **Credentials**
6. Click **Create Credentials** → **OAuth 2.0 Client ID**
7. Application type: **Web application**
8. Add Authorized redirect URI: `http://127.0.0.1:5050/api/auth/callback`
9. Download the JSON file
10. Rename it to `client_secret.json` and place it in this directory

> **Note:** If this is a new project, you'll also need to configure the **OAuth consent screen** (External or Internal, add your email as a test user).

### 3. Configure Your Channels

Edit `config.json` to customize your channel labels and colors:

```json
{
  "accounts": [
    {
      "name": "Channel 1",
      "label": "My Tech Channel",
      "color_from": "#3b82f6",
      "color_to": "#06b6d4",
      "avatar_letter": "T"
    }
  ]
}
```

### 4. Start the Dashboard

```bash
source venv/bin/activate
python3 app.py
```

Open **http://127.0.0.1:5050** in your browser.

### 5. Connect Your YouTube Accounts

On first visit, you'll see the Setup screen. Click **"Connect"** for each of your 3 YouTube accounts. Each will redirect you to Google's OAuth consent screen. After granting access, you'll be returned to the dashboard.

Tokens are stored locally in the `tokens/` directory and auto-refresh — you only need to sign in once per account.

## Project Structure

```
youtube-command-center/
├── app.py                 # Flask backend (API + OAuth)
├── config.json            # Configuration (channels, colors, server settings)
├── client_secret.json     # Google OAuth credentials (you provide this)
├── requirements.txt       # Python dependencies
├── setup.sh              # Setup script
├── tokens/               # OAuth tokens (auto-generated, gitignored)
│   ├── account_0.json
│   ├── account_1.json
│   └── account_2.json
└── templates/
    └── dashboard.html     # Neural Hub frontend
```

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /` | Serves the dashboard |
| `GET /api/status` | Auth status for all accounts |
| `GET /api/auth/start/<index>` | Start OAuth for account 0/1/2 |
| `GET /api/auth/callback` | OAuth callback handler |
| `GET /api/overview` | Aggregated stats across all channels |
| `GET /api/channel/<index>/details` | Detailed channel data + top videos |
| `GET /api/channel/<index>/analytics` | Watch time, weekly trends, best/worst |
| `GET /api/channel/<index>/revenue` | Revenue, CPM, impressions, CTR |
| `GET /api/trending/<category_id>` | Global trending in a category |
| `GET /api/suggestions` | AI-powered content suggestions |

## Security

- **No passwords stored** — Uses OAuth 2.0 tokens only
- **Tokens stored locally** — In `tokens/` directory, never transmitted
- **Auto-refresh** — Tokens refresh automatically without re-authentication
- **Local only** — Server binds to 127.0.0.1 by default

## Troubleshooting

### "client_secret.json not found"
Download your OAuth credentials from Google Cloud Console and save as `client_secret.json`.

### "Quota exceeded"
YouTube Data API has a daily quota of 10,000 units. The dashboard caches responses (default 5 min TTL) to minimize API usage. If you hit the quota, data will refresh the next day.

### "Token expired / invalid"
Click the channel in the sidebar and use the "Reconnect" button. This re-starts the OAuth flow.

### Revenue data not showing
Revenue data requires the YouTube Partner Program (YPP). Channels not in YPP will show $0.

## License

MIT
