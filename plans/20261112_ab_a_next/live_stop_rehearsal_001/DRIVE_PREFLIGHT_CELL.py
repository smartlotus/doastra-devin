"""Read-only diagnostics for the existing Kaggle Drive Secret and its three objects."""

import json

import requests
from kaggle_secrets import UserSecretsClient


def preflight():
    try:
        config = json.loads(UserSecretsClient().get_secret("DOASTRA_GDRIVE_OAUTH_JSON"))
    except Exception as error:
        return {"stage": "secret", "error_type": type(error).__name__}

    token_uri = "https://oauth2.googleapis.com/token"
    keys = ("client_id", "client_secret", "refresh_token")
    if config.get("token_uri", token_uri) != token_uri or not all(config.get(key) for key in keys):
        return {"stage": "secret", "format": "unexpected"}

    form = {key: config[key] for key in keys}
    form["grant_type"] = "refresh_token"
    try:
        reply = requests.post(token_uri, data=form, timeout=20, allow_redirects=False)
    except requests.RequestException as error:
        return {"stage": "oauth_refresh_connection", "error_type": type(error).__name__}
    with reply:
        if reply.status_code != 200:
            try:
                reason = reply.json().get("error")
            except ValueError:
                reason = None
            allowed = ("invalid_grant", "invalid_client", "unauthorized_client", "invalid_request", "access_denied")
            return {"stage": "oauth_refresh", "http_status": reply.status_code,
                    "error": reason if reason in allowed else "other"}
        headers = {"Authorization": "Bearer " + reply.json()["access_token"]}

    objects = {
        "folder": "1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am",
        "request": "1hSrcYBlvm64SNqZeKR1pZ6bhbwZn3Nc9",
        "proof": "1tEaV4Ec288UHIPT5dVBO6mBoTHinuZDN",
    }
    status = {}
    for name, file_id in objects.items():
        try:
            with requests.get("https://www.googleapis.com/drive/v3/files/" + file_id,
                              params={"fields": "id"}, headers=headers, timeout=10,
                              allow_redirects=False) as response:
                status[name] = response.status_code
        except requests.RequestException as error:
            status[name] = type(error).__name__
    return {"stage": "drive_metadata", "oauth_http": 200, "object_http": status}


print("DOASTRA_DRIVE_PREFLIGHT", json.dumps(preflight(), sort_keys=True))
