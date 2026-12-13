import re,sys
p=sys.argv[1]; s=open(p).read()
old="ARENA_NUCLEUS_DIR: str = ISAACLAB_NUCLEUS_DIR.replace(\"omniverse-content-production\", \"omniverse-content-staging\")"
new="""# replan_gate patch: the staging bucket has no Assets/Isaac/6.1 tree (404); production 6.1 has every asset we use.
import os as _os
ARENA_NUCLEUS_DIR: str = (
    ISAACLAB_NUCLEUS_DIR
    if _os.environ.get(\"ARENA_ASSETS_PRODUCTION\") == \"1\"
    else ISAACLAB_NUCLEUS_DIR.replace(\"omniverse-content-production\", \"omniverse-content-staging\")
)"""
if "replan_gate patch" not in s:
    assert old in s; s=s.replace(old,new); open(p,"w").write(s); print("patched", p)
else: print("already patched", p)
