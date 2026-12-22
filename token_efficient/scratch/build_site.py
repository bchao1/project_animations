"""Build site/: picker page for the 10 styles (index.html, poster frames, symlinks to the finals).

  python scratch/build_site.py
Serve:  cd site && SLIDES_AUTH="$(cat ~/bulk/supp_auth)" python3 serve.py 8431   (Range support for seeking)
"""
import ast
import glob
import html
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, "site")


def main():
    os.makedirs(f"{SITE}/posters", exist_ok=True)
    os.makedirs(f"{SITE}/videos", exist_ok=True)
    cards = []
    for f in sorted(glob.glob(f"{ROOT}/styles/te_s*.py")):
        base = os.path.basename(f)[:-3]
        nn, name = base.split("_")[1], "_".join(base.split("_")[2:])
        doc = ast.get_docstring(ast.parse(open(f).read())) or ""
        title, _, desc = doc.partition(":")
        vid = f"TokenEfficient_{nn}_{name}_1024p60.mp4"
        src = f"{ROOT}/media/final/{vid}"
        if not os.path.exists(src):
            continue
        link = f"{SITE}/videos/{vid}"
        if not os.path.islink(link):
            os.symlink(os.path.relpath(src, f"{SITE}/videos"), link)
        poster = f"{SITE}/posters/{nn}.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "5.2", "-i", src, "-frames:v", "1", "-vf",
                        "scale=768:-2", "-q:v", "3", poster], check=True)
        desc = " ".join(desc.split())
        desc = desc[:1].upper() + desc[1:]
        cards.append((nn, title.split(" ", 1)[1] if " " in title else title, desc, vid))

    items = "\n".join(f"""    <article class="card" id="{nn}">
      <div class="meta"><span class="nn">{nn[1:]}</span><h2>{html.escape(t)}</h2></div>
      <video src="videos/{v}" poster="posters/{nn}.jpg" preload="metadata" muted loop playsinline controls></video>
      <p>{html.escape(d)}</p>
      <a class="dl" href="videos/{v}" download>Download mp4</a>
    </article>""" for nn, t, d, v in cards)

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Token-efficient teaser picker</title>
<style>
:root {{ --bg:#F8F8F4; --ink:#1d1d1b; --muted:#6b6b66; --red:#8C1515; --card:#ffffff; --line:#e4e4dc; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:16px/1.45 Arial, "Liberation Sans", Helvetica, sans-serif; }}
header {{ padding:28px 32px 8px; max-width:1500px; margin:auto; }}
h1 {{ color:var(--red); font-size:36px; margin:0 0 6px; }}
header p {{ margin:4px 0; color:var(--muted); max-width:900px; }}
.bar {{ display:flex; gap:10px; margin:14px 0 4px; flex-wrap:wrap; }}
button {{ font:inherit; padding:8px 14px; border:1px solid var(--line); background:var(--card); border-radius:6px; cursor:pointer; }}
button:hover {{ border-color:var(--red); color:var(--red); }}
main {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(560px,1fr)); gap:22px; padding:16px 32px 48px;
        max-width:1500px; margin:auto; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }}
.meta {{ display:flex; align-items:baseline; gap:10px; margin-bottom:8px; }}
.nn {{ color:var(--red); font-weight:700; font-size:20px; }}
h2 {{ font-size:19px; margin:0; }}
video {{ width:100%; aspect-ratio:3/2; display:block; background:#111; border-radius:4px; }}
.card p {{ color:var(--muted); margin:10px 0 8px; font-size:15px; }}
.dl {{ color:var(--red); font-size:14px; }}
@media (max-width:640px) {{ main {{ grid-template-columns:1fr; padding:12px 16px 40px; }} header {{ padding:20px 16px 0; }} }}
</style></head><body>
<header>
  <h1>Token-efficient generation: 10 teaser styles</h1>
  <p>8 s, 1536 x 1024, 60 fps. Same four papers, same demos, same title and label style in every version;
  only the layout and motion change. Hover or tap a video to play it.</p>
  <div class="bar"><button id="all">Play all</button><button id="stop">Pause all</button><button id="sync">Restart all together</button></div>
</header>
<main>
{items}
</main>
<script>
const vids=[...document.querySelectorAll('video')];
vids.forEach(v=>{{ v.addEventListener('mouseenter',()=>v.play().catch(()=>{{}})); }});
document.getElementById('all').onclick=()=>vids.forEach(v=>v.play().catch(()=>{{}}));
document.getElementById('stop').onclick=()=>vids.forEach(v=>v.pause());
document.getElementById('sync').onclick=()=>vids.forEach(v=>{{v.currentTime=0; v.play().catch(()=>{{}});}});
</script>
</body></html>
"""
    open(f"{SITE}/index.html", "w").write(page)
    print(f"{len(cards)} styles -> {SITE}/index.html")


if __name__ == "__main__":
    main()
