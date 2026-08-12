import os

paths = [
    os.path.expanduser(r"~\AppData\Roaming\Antigravity IDE\User\globalStorage"),
    os.path.expanduser(r"~\AppData\Roaming\Antigravity IDE\User\workspaceStorage"),
    os.path.expanduser(r"~\AppData\Roaming\Code\User\globalStorage"),
]

for p in paths:
    print("Checking path:", p)
    if os.path.exists(p):
        for root, dirs, files in os.walk(p):
            for f in files:
                if "codex" in f.lower() or "chat" in f.lower() or "history" in f.lower() or "state" in f.lower():
                    print("  Found:", os.path.join(root, f))
