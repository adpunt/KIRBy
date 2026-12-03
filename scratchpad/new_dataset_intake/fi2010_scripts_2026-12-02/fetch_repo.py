import sys, json, os, urllib.request
repo, sha, dest = sys.argv[1], sys.argv[2], sys.argv[3]
t = json.load(urllib.request.urlopen(f"https://api.github.com/repos/{repo}/git/trees/{sha}?recursive=1", timeout=60))
exts = ('.py','.md','.ipynb','.yaml','.yml','.txt','.cfg','.json','.sh','.toml')
for e in t['tree']:
    if e['type']!='blob': continue
    p=e['path']; sz=e.get('size',0)
    keep = p.endswith(exts) and sz < 3_000_000
    print(('GET ' if keep else 'skip'), sz, p)
    if keep:
        out=os.path.join(dest,p); os.makedirs(os.path.dirname(out) or dest, exist_ok=True)
        data=urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/{sha}/{p}", timeout=60).read()
        open(out,'wb').write(data)
