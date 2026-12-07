"""
Turn GitHub links into segments (one link = one unit of analysis).

Supported link types
  * repository      https://github.com/owner/repo               -> README (+ description)
  * file            https://github.com/owner/repo/blob/ref/path -> raw file text
  * raw file        https://raw.githubusercontent.com/...       -> raw file text
  * issue / PR      https://github.com/owner/repo/issues/12     -> title + body + comments
                    https://github.com/owner/repo/pull/34
  * discussion      https://github.com/owner/repo/discussions/5 -> title + body + comments
                                                                   (needs GITHUB_TOKEN)
  * gist            https://gist.github.com/user/<id>           -> all gist files

A GITHUB_TOKEN (optional, read-only) raises the API rate limit from 60 to 5000
requests per hour and is required for discussions and private repositories.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

import requests

from .schemas import Segment

API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"
TIMEOUT = 30


@dataclass
class LinkResult:
    url: str
    kind: str
    title: str = ""
    text: str = ""
    error: str = ""


# --------------------------------------------------------------------------- #
# URL parsing
# --------------------------------------------------------------------------- #
def parse_github_url(url: str) -> dict:
    """Classify a GitHub URL. Raises ValueError for unsupported links."""
    u = urlparse(url.strip())
    host = u.netloc.lower().removeprefix("www.")
    parts = [p for p in u.path.split("/") if p]
    if host == "raw.githubusercontent.com" and len(parts) >= 4:
        return {"kind": "raw", "raw_url": url.strip()}
    if host == "gist.github.com" and parts:
        return {"kind": "gist", "gist_id": parts[-1]}
    if host != "github.com" or len(parts) < 2:
        raise ValueError("not a GitHub repository, file, issue, PR, discussion or gist link")
    owner, repo = parts[0], parts[1].removesuffix(".git")
    base = {"owner": owner, "repo": repo}
    if len(parts) == 2:
        return {"kind": "repo", **base}
    section = parts[2]
    if section in ("blob", "raw") and len(parts) >= 5:
        ref, path = parts[3], "/".join(parts[4:])
        return {"kind": "file", **base, "ref": ref, "path": path,
                "raw_url": f"{RAW}/{owner}/{repo}/{ref}/{path}"}
    if section in ("issues", "pull") and len(parts) >= 4 and parts[3].isdigit():
        return {"kind": "issue" if section == "issues" else "pull", **base, "number": int(parts[3])}
    if section == "discussions" and len(parts) >= 4 and parts[3].isdigit():
        return {"kind": "discussion", **base, "number": int(parts[3])}
    if section == "tree":
        return {"kind": "repo", **base}
    raise ValueError(f"unsupported GitHub link type '/{section}/'")


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #
class GitHubFetcher:
    def __init__(self, token: Optional[str] = None, max_comments: int = 50,
                 session: Optional[requests.Session] = None):
        self.token = token or os.getenv("GITHUB_TOKEN") or None
        self.max_comments = max_comments
        self.s = session or requests.Session()
        self.token_failed = False  # set when the token was rejected and we fell back

    def _headers(self, raw: bool = False) -> dict:
        h = {"Accept": "application/vnd.github.raw+json" if raw else "application/vnd.github+json",
             "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "thematic-analysis-crewai"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _request(self, method: str, url: str, use_token: bool = True, **kw) -> requests.Response:
        headers = dict(kw.pop("headers", {}) or {})
        if not use_token:
            headers.pop("Authorization", None)
        r = self.s.request(method, url, headers=headers, timeout=TIMEOUT, **kw)
        # A wrong/expired token makes GitHub answer 401/403/404 even for public
        # content: retry once without it so public links still work.
        if use_token and "Authorization" in headers and r.status_code in (401, 403, 404):
            r2 = self._request(method, url, use_token=False, headers=headers, **kw)
            if r2.ok:
                self.token_failed = True
                return r2
        return r

    def _check(self, r: requests.Response) -> requests.Response:
        if r.status_code == 403 and "rate limit" in r.text.lower():
            raise RuntimeError("GitHub API rate limit reached - add a GITHUB_TOKEN")
        if r.status_code == 404:
            raise RuntimeError("not found (private, deleted, or wrong link)")
        r.raise_for_status()
        return r

    def _get(self, url: str, raw: bool = False, params: Optional[dict] = None) -> requests.Response:
        return self._check(self._request("GET", url, headers=self._headers(raw), params=params))

    def _raw(self, url: str) -> str:
        h = {"User-Agent": "thematic-analysis-crewai"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        r = self._request("GET", url, headers=h)
        if r.status_code == 404:
            raise RuntimeError("file not found")
        r.raise_for_status()
        return r.text

    # ---- per kind -----------------------------------------------------------
    def repo(self, owner: str, repo: str) -> tuple[str, str]:
        desc = ""
        try:
            readme = self._get(f"{API}/repos/{owner}/{repo}/readme", raw=True).text
            try:
                desc = self._get(f"{API}/repos/{owner}/{repo}").json().get("description") or ""
            except Exception:
                pass
        except Exception as api_err:  # API blocked / rate-limited -> raw fallback
            readme = None
            for name in ("README.md", "readme.md", "README.rst", "README.txt", "README"):
                try:
                    readme = self._raw(f"{RAW}/{owner}/{repo}/HEAD/{name}")
                    break
                except Exception:
                    continue
            if readme is None:
                raise RuntimeError(f"could not read README ({api_err})")
        text = (f"Repository description: {desc}\n\n" if desc else "") + readme
        return f"{owner}/{repo} README", text

    def issue(self, owner: str, repo: str, number: int, kind: str) -> tuple[str, str]:
        data = self._get(f"{API}/repos/{owner}/{repo}/issues/{number}").json()
        lines = [f"Title: {data.get('title', '')}",
                 f"Opened by {data.get('user', {}).get('login', '?')}:", data.get("body") or ""]
        if data.get("comments"):
            comments = self._get(f"{API}/repos/{owner}/{repo}/issues/{number}/comments",
                                 params={"per_page": min(100, self.max_comments)}).json()
            for c in comments[: self.max_comments]:
                lines += ["", f"Comment by {c.get('user', {}).get('login', '?')}:", c.get("body") or ""]
        label = "PR" if kind == "pull" else "Issue"
        return f"{owner}/{repo} {label} #{number}: {data.get('title', '')}", "\n".join(lines)

    def discussion(self, owner: str, repo: str, number: int) -> tuple[str, str]:
        if not self.token:
            raise RuntimeError("discussions need a GITHUB_TOKEN (GitHub GraphQL API)")
        q = """query($o:String!,$r:String!,$n:Int!,$c:Int!){repository(owner:$o,name:$r){
               discussion(number:$n){title body author{login}
               comments(first:$c){nodes{body author{login}}}}}}"""
        r = self.s.post(f"{API}/graphql", headers=self._headers(),
                        json={"query": q, "variables": {"o": owner, "r": repo, "n": number,
                                                        "c": min(100, self.max_comments)}},
                        timeout=TIMEOUT)
        r.raise_for_status()
        d = (r.json().get("data") or {}).get("repository", {}).get("discussion")
        if not d:
            raise RuntimeError(f"discussion not found: {r.json().get('errors')}")
        lines = [f"Title: {d['title']}", f"Opened by {(d.get('author') or {}).get('login', '?')}:", d["body"]]
        for c in d["comments"]["nodes"]:
            lines += ["", f"Comment by {(c.get('author') or {}).get('login', '?')}:", c["body"]]
        return f"{owner}/{repo} Discussion #{number}: {d['title']}", "\n".join(lines)

    def gist(self, gist_id: str) -> tuple[str, str]:
        data = self._get(f"{API}/gists/{gist_id}").json()
        texts = [f"File {name}:\n{f.get('content', '')}" for name, f in (data.get("files") or {}).items()]
        return f"Gist {gist_id}: {data.get('description') or ''}", "\n\n".join(texts)

    # ---- dispatcher ---------------------------------------------------------
    def fetch(self, url: str) -> LinkResult:
        try:
            info = parse_github_url(url)
        except ValueError as e:
            return LinkResult(url=url, kind="unknown", error=str(e))
        try:
            k = info["kind"]
            if k == "repo":
                title, text = self.repo(info["owner"], info["repo"])
            elif k in ("file", "raw"):
                text, title = self._raw(info["raw_url"]), info.get("path", info["raw_url"])
            elif k in ("issue", "pull"):
                title, text = self.issue(info["owner"], info["repo"], info["number"], k)
            elif k == "discussion":
                title, text = self.discussion(info["owner"], info["repo"], info["number"])
            elif k == "gist":
                title, text = self.gist(info["gist_id"])
            else:
                raise RuntimeError(k)
            if not text.strip():
                raise RuntimeError("the link has no text content")
            return LinkResult(url=url, kind=k, title=title, text=text)
        except Exception as e:
            return LinkResult(url=url, kind=info.get("kind", "?"), error=str(e)[:300])


def clean_markup(text: str) -> str:
    """Remove HTML tags, images/badges and code-fence noise; keep the readable text."""
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)            # markdown images / badges
    text = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)", " ", text)  # linked badges
    text = re.sub(r"<[^>]+>", " ", text)                            # html tags
    text = re.sub(r"\[([^\]]+)\]\((?:https?://)[^)]*\)", r"\1", text)  # keep link text only
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n(\s*\n)+", "\n\n", text)
    return text.strip()


def clean_links(raw: str) -> list[str]:
    """Split pasted text (newlines, commas, spaces) into unique links, keeping order."""
    links = re.findall(r"https?://[^\s,;<>\"']+", raw)
    return list(dict.fromkeys(l.rstrip(").") for l in links))


def segments_from_github(urls: list[str], token: Optional[str] = None, max_chars: int = 30000,
                         fetcher: Optional[GitHubFetcher] = None) -> tuple[list[Segment], list[LinkResult]]:
    """Fetch every link. Returns (segments, failed_links). One link = one segment."""
    f = fetcher or GitHubFetcher(token)
    segs, failed = [], []
    for url in urls:
        res = f.fetch(url)
        if res.error:
            failed.append(res)
            continue
        text = clean_markup(res.text)
        truncated = len(text) > max_chars
        segs.append(Segment(
            segment_id=f"L{len(segs) + 1:03d}",
            text=text[:max_chars],
            source=url,
            participant_id=None,
            metadata={"url": url, "link_type": res.kind, "title": res.title,
                      "chars": len(text), "truncated": truncated},
        ))
    return segs, failed
