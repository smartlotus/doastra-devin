"""Read-only probe of the user-selected A-line Secret; never prints credential values."""

import json

import requests
from kaggle_secrets import UserSecretsClient

SECRET_NAME = "DOASTRA_GDRIVE_OAUTH_JSON02FORALINE"


def preflight():
    try:
        config = json.loads(UserSecretsClient().get_secret(SECRET_NAME))
    except Exception as error:
        return {"stage": "secret", "error_type": type(error).__name__}
    token_uri = "https://oauth2.googleapis.com/token"
    keys = ("client_id", "client_secret", "refresh_token")
    if (not isinstance(config, dict) or config.get("token_uri", token_uri) != token_uri
            or not all(isinstance(config.get(key), str) and config[key].strip() for key in keys)):
        return {"stage": "secret_format"}
    form = {key: config[key] for key in keys}
    form["grant_type"] = "refresh_token"
    try:
        with requests.post(token_uri, data=form, timeout=15, allow_redirects=False) as reply:
            if reply.status_code != 200:
                reason = reply.json().get("error")
                allowed = ("invalid_grant", "invalid_client", "unauthorized_client", "invalid_request", "access_denied")
                return {"stage": "oauth_refresh", "http_status": reply.status_code,
                        "error": reason if reason in allowed else "other"}
            headers = {"Authorization": "Bearer " + reply.json()["access_token"]}
        status = {}
        for name, file_id in {
                "folder": "1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am",
                "request": "1hSrcYBlvm64SNqZeKR1pZ6bhbwZn3Nc9",
                "proof": "1tEaV4Ec288UHIPT5dVBO6mBoTHinuZDN"}.items():
            with requests.get("https://www.googleapis.com/drive/v3/files/" + file_id,
                              params={"fields": "id"}, headers=headers, timeout=10,
                              allow_redirects=False) as response:
                status[name] = response.status_code
        return {"stage": "drive_metadata", "oauth_http": 200, "object_http": status}
    except Exception as error:
        return {"stage": "transport", "error_type": type(error).__name__}


print("DOASTRA_ALINE_SECRET_PROBE", json.dumps(preflight(), sort_keys=True))
