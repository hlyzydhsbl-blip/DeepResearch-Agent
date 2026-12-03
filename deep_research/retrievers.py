import csv
import hashlib
import html
import http.client
import io
import json
import os
import re
import sqlite3
import ssl
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen

_RETRYABLE_HTTP_STATUS = (429, 500, 502, 503, 504)
_TRANSIENT_NETWORK_ERRORS = (
    URLError,
    ssl.SSLError,
    TimeoutError,
    ConnectionError,
    http.client.HTTPException,
)


def _validate_retry_config(max_retries: int, retry_backoff: float) -> None:
    if max_retries < 0:
        raise ValueError("最大重试次数不能小于 0。")
    if retry_backoff < 0.0:
        raise ValueError("重试退避基数不能小于 0。")


def _fetch_response_bytes(
    request: Request,
    *,
    service_name: str,
    timeout: float,
    max_retries: int,
    retry_backoff: float,
    on_http_error: Callable[[HTTPError], RuntimeError],
    read_limit: Optional[int] = None,
    require_status_200: bool = False,
) -> bytes:
    """带有限次指数退避重试地读取 HTTPS 响应体，屏蔽瞬时 TLS EOF/网络抖动。"""
    for attempt in range(max_retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                if require_status_200 and response.status != 200:
                    raise RuntimeError(
                        f"{service_name}返回 HTTP {response.status}；"
                        "请求可能触发验证或限流，请稍后重试。"
                    )
                return response.read() if read_limit is None else response.read(read_limit)
        except HTTPError as error:
            if error.code in _RETRYABLE_HTTP_STATUS and attempt < max_retries:
                time.sleep(retry_backoff * (2**attempt))
                continue
            raise on_http_error(error) from error
        except _TRANSIENT_NETWORK_ERRORS as error:
            if attempt < max_retries:
                time.sleep(retry_backoff * (2**attempt))
                continue
            reason = error.reason if isinstance(error, URLError) else error
            raise RuntimeError(
                f"连接 {service_name} 失败（已重试 {max_retries} 次）：{reason}；"
                "请检查网络连接、代理稳定性或尝试将并发数调低为 1 后重试。"
            ) from error
    raise RuntimeError(f"连接 {service_name} 失败。")


@dataclass(frozen=True)
class Evidence:
    source_id: str
    source_type: str
    title: str
    content: str
    url: str = ""


class WebSearch(Protocol):
    def search(self, query: str, max_results: int = 5) -> List[Evidence]:
        ...


def _safe_path(workspace_root: Path, path: str) -> Path:
    root = workspace_root.resolve()
    target = (root / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()
    try:
        target.relative_to(root)
    except ValueError as error:
        raise PermissionError(f"拒绝访问工作区之外的路径：{path}") from error
    return target


def _search_terms(text: str) -> List[str]:
    terms = set(re.findall(r"[a-z0-9][a-z0-9_.:-]*", text.lower()))
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        terms.add(run.lower())
        terms.update(run[index:index + 2].lower() for index in range(len(run) - 1))
    return sorted(terms)


def _document_score(query: str, title: str, content: str) -> int:
    haystack = f"{title}\n{content}".lower()
    return sum(1 for term in _search_terms(query) if term in haystack)


def _stable_document_id(path: Path, workspace_root: Path) -> str:
    relative_path = path.resolve().relative_to(workspace_root.resolve()).as_posix()
    return "DOC-" + hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:10].upper()


class DuckDuckGoHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: List[Dict[str, str]] = []
        self._title_active = False
        self._title_parts: List[str] = []
        self._title_url = ""
        self._snippet_index: Optional[int] = None
        self._snippet_depth = 0
        self._snippet_parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())
        if tag == "a" and "result__a" in classes:
            self._title_active = True
            self._title_parts = []
            self._title_url = attributes.get("href") or ""
        if "result__snippet" in classes and self.results:
            self._snippet_index = len(self.results) - 1
            self._snippet_depth = 1
            self._snippet_parts = []
        elif self._snippet_depth:
            self._snippet_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self._title_active and tag == "a":
            self.results.append(
                {"title": "".join(self._title_parts).strip(), "url": self._title_url, "snippet": ""}
            )
            self._title_active = False
        if self._snippet_depth:
            self._snippet_depth -= 1
            if self._snippet_depth == 0 and self._snippet_index is not None:
                self.results[self._snippet_index]["snippet"] = " ".join(
                    "".join(self._snippet_parts).split()
                )
                self._snippet_index = None

    def handle_data(self, data: str) -> None:
        if self._title_active:
            self._title_parts.append(data)
        if self._snippet_depth:
            self._snippet_parts.append(data)


def _normalize_search_url(url: str) -> str:
    candidate = html.unescape(url.strip())
    if candidate.startswith("//"):
        candidate = "https:" + candidate
    parsed = urlparse(candidate)
    if parsed.hostname and parsed.hostname.endswith("duckduckgo.com") and parsed.path == "/l/":
        redirected = parse_qs(parsed.query).get("uddg", [])
        if redirected:
            candidate = redirected[0]
            parsed = urlparse(candidate)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    return candidate


class DuckDuckGoSearch:
    endpoint = "https://html.duckduckgo.com/html/"

    def __init__(
        self,
        timeout: float = 15.0,
        max_retries: int = 2,
        retry_backoff: float = 0.8,
    ) -> None:
        _validate_retry_config(max_retries, retry_backoff)
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff

    def search(self, query: str, max_results: int = 5) -> List[Evidence]:
        if not query.strip():
            raise ValueError("网页搜索关键词不能为空。")
        if max_results < 1:
            raise ValueError("网页搜索结果数量必须大于 0。")

        request = Request(
            self.endpoint + "?" + urlencode({"q": query}),
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html",
                "Connection": "close",
            },
        )
        raw_bytes = _fetch_response_bytes(
            request,
            service_name="DuckDuckGo 网页搜索",
            timeout=self.timeout,
            max_retries=self.max_retries,
            retry_backoff=self.retry_backoff,
            on_http_error=lambda error: RuntimeError(
                f"DuckDuckGo 网页搜索返回 HTTP {error.code}。"
            ),
            read_limit=2_000_000,
            require_status_200=True,
        )
        page = raw_bytes.decode("utf-8", errors="replace")

        parser = DuckDuckGoHTMLParser()
        parser.feed(page)
        if not parser.results:
            raise RuntimeError(
                "DuckDuckGo 已返回页面，但未识别到搜索结果；"
                "页面可能发生变化，或搜索请求触发了验证。"
            )
        evidence: List[Evidence] = []
        seen_urls = set()
        for result in parser.results:
            url = _normalize_search_url(result["url"])
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            title = result["title"] or url
            snippet = result["snippet"].strip() or title
            source_id = "WEB-" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:10].upper()
            evidence.append(
                Evidence(
                    source_id=source_id,
                    source_type="web",
                    title=title,
                    content=snippet,
                    url=url,
                )
            )
            if len(evidence) >= max_results:
                break
        return evidence


class TavilySearch:
    endpoint = "https://api.tavily.com/search"

    def __init__(
        self,
        api_key: str,
        timeout: float = 30.0,
        max_retries: int = 2,
        retry_backoff: float = 0.8,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Tavily API 密钥不能为空。")
        _validate_retry_config(max_retries, retry_backoff)
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff

    @staticmethod
    def _build_http_error(error: HTTPError) -> RuntimeError:
        if error.code in (401, 403):
            detail = "请检查 TAVILY_API_KEY。"
        elif error.code == 429:
            detail = "请检查 Tavily 账户额度或稍后重试。"
        else:
            detail = "请检查搜索服务状态和请求参数。"
        return RuntimeError(f"Tavily 搜索返回 HTTP {error.code}；{detail}")

    def search(self, query: str, max_results: int = 5) -> List[Evidence]:
        if not query.strip():
            raise ValueError("网页搜索关键词不能为空。")
        if max_results < 1:
            raise ValueError("网页搜索结果数量必须大于 0。")

        payload = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": "basic",
            "topic": "general",
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
        }
        request = Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Connection": "close"},
            method="POST",
        )
        raw_bytes = _fetch_response_bytes(
            request,
            service_name="Tavily 搜索服务",
            timeout=self.timeout,
            max_retries=self.max_retries,
            retry_backoff=self.retry_backoff,
            on_http_error=self._build_http_error,
        )
        try:
            body = json.loads(raw_bytes.decode("utf-8"))
        except json.JSONDecodeError as error:
            raise RuntimeError("Tavily 搜索服务返回了无效 JSON。") from error

        if not isinstance(body, dict):
            raise RuntimeError("Tavily 搜索响应必须是 JSON 对象。")
        if body.get("error"):
            raise RuntimeError(f"Tavily 搜索失败：{body['error']}")
        results = body.get("results")
        if not isinstance(results, list):
            raise RuntimeError("Tavily 搜索响应缺少 results 列表。")

        evidence: List[Evidence] = []
        seen_urls = set()
        for result in results:
            if not isinstance(result, dict):
                continue
            url = _normalize_search_url(str(result.get("url") or ""))
            if not url or url in seen_urls:
                continue
            title = str(result.get("title") or "").strip() or url
            content = str(result.get("content") or "").strip() or title
            seen_urls.add(url)
            source_id = "WEB-" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:10].upper()
            evidence.append(Evidence(source_id, "web", title, content, url))
            if len(evidence) >= max_results:
                break
        return evidence


class SQLiteRetriever:
    def __init__(
        self,
        workspace_root: Path,
        snapshot_path: Optional[str] = "demo_research/benchmark_metrics.sql",
        csv_paths: Sequence[str] = (),
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        configured_snapshot = (snapshot_path or "").strip()
        self.snapshot_path: Optional[Path] = (
            _safe_path(self.workspace_root, configured_snapshot)
            if configured_snapshot
            else None
        )
        self.csv_paths: Tuple[Path, ...] = tuple(
            _safe_path(self.workspace_root, str(path).strip())
            for path in csv_paths
            if str(path).strip()
        )

    def search(self) -> List[Evidence]:
        evidence: List[Evidence] = []
        if self.snapshot_path is not None:
            evidence.extend(self._search_snapshot(self.snapshot_path))
        for csv_path in self.csv_paths:
            item = self._search_csv(csv_path)
            if item is not None:
                evidence.append(item)
        return evidence

    def _search_snapshot(self, snapshot_path: Path) -> List[Evidence]:
        if not snapshot_path.is_file():
            raise FileNotFoundError(f"找不到 SQLite 数据源：{snapshot_path}")

        if snapshot_path.suffix.lower() == ".sql":
            connection = sqlite3.connect(":memory:")
            try:
                connection.executescript(snapshot_path.read_text(encoding="utf-8"))
                connection.execute("PRAGMA query_only = ON")
                return self._read_tables(connection)
            except sqlite3.Error as error:
                raise RuntimeError(f"无法读取 SQL 快照：{error}") from error
            finally:
                connection.close()

        database_uri = snapshot_path.as_uri() + "?mode=ro"
        try:
            connection = sqlite3.connect(database_uri, uri=True)
        except sqlite3.Error as error:
            raise RuntimeError(f"无法打开只读 SQLite 数据库：{error}") from error
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only = ON")
            return self._read_tables(connection)
        except sqlite3.Error as error:
            raise RuntimeError(f"无法查询 SQLite 数据库：{error}") from error
        finally:
            connection.close()

    @staticmethod
    def _decode_csv_text(csv_path: Path) -> str:
        raw = csv_path.read_bytes()
        for encoding in ("utf-8-sig", "gb18030"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"无法识别 CSV 文件编码（支持 UTF-8 与 GB18030）：{csv_path.name}")

    @staticmethod
    def _normalize_csv_columns(raw_headers: Sequence[str]) -> List[str]:
        columns: List[str] = []
        seen: Dict[str, int] = {}
        for idx, raw_name in enumerate(raw_headers, start=1):
            base = str(raw_name).strip() or f"col_{idx}"
            count = seen.get(base, 0) + 1
            seen[base] = count
            columns.append(base if count == 1 else f"{base}_{count}")
        return columns

    def _search_csv(self, csv_path: Path) -> Optional[Evidence]:
        if not csv_path.is_file():
            raise FileNotFoundError(f"找不到 CSV 数据源：{csv_path}")

        text = self._decode_csv_text(csv_path)
        rows = [
            row
            for row in csv.reader(text.splitlines())
            if any(cell.strip() for cell in row)
        ]
        if len(rows) < 2:
            return None

        columns = self._normalize_csv_columns(rows[0])
        data_rows = rows[1:]
        total_rows = len(data_rows)
        table_name = re.sub(r"[^0-9A-Za-z_\u4e00-\u9fff]+", "_", csv_path.stem).strip("_") or "uploaded_table"
        quoted_table = '"' + table_name.replace('"', '""') + '"'
        column_defs = ", ".join(
            '"' + col.replace('"', '""') + '" TEXT' for col in columns
        )
        placeholders = ", ".join("?" for _ in columns)

        connection = sqlite3.connect(":memory:")
        try:
            connection.execute(f"CREATE TABLE {quoted_table} ({column_defs})")
            normalized_rows = [
                tuple(
                    (row[i] if i < len(row) else "")
                    for i in range(len(columns))
                )
                for row in data_rows
            ]
            connection.executemany(
                f"INSERT INTO {quoted_table} VALUES ({placeholders})",
                normalized_rows,
            )
            connection.execute("PRAGMA query_only = ON")
            connection.row_factory = sqlite3.Row
            preview_rows = connection.execute(
                f"SELECT * FROM {quoted_table} LIMIT 30"
            ).fetchall()
        except sqlite3.Error as error:
            raise RuntimeError(f"无法读取 CSV 数据表 {csv_path.name}：{error}") from error
        finally:
            connection.close()

        records = [dict(row) for row in preview_rows]
        if not records:
            return None

        relative_posix = csv_path.resolve().relative_to(self.workspace_root).as_posix()
        digest = hashlib.sha256(relative_posix.encode("utf-8")).hexdigest()[:10].upper()
        suffix = "，展示前 30 行" if total_rows > 30 else ""
        return Evidence(
            source_id=f"SQL-{digest}",
            source_type="sql",
            title=f"CSV 数据表：{csv_path.name}（共 {total_rows} 行{suffix}）",
            content=json.dumps(records, ensure_ascii=False, default=str),
        )

    @staticmethod
    def _read_tables(connection: sqlite3.Connection) -> List[Evidence]:
        connection.row_factory = sqlite3.Row
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        evidence: List[Evidence] = []
        for table_row in tables:
            table_name = str(table_row["name"])
            quoted_table = '"' + table_name.replace('"', '""') + '"'
            rows = connection.execute(f"SELECT * FROM {quoted_table} LIMIT 30").fetchall()
            if not rows:
                continue
            records = [dict(row) for row in rows]
            if table_name == "model_benchmarks":
                source_id = "SQL-BENCH"
            else:
                digest = hashlib.sha256(table_name.encode("utf-8")).hexdigest()[:10].upper()
                source_id = "SQL-" + digest
            evidence.append(
                Evidence(
                    source_id=source_id,
                    source_type="sql",
                    title=f"SQLite 表：{table_name}",
                    content=json.dumps(records, ensure_ascii=False, default=str),
                )
            )
        return evidence


class HybridRetriever:
    def __init__(
        self,
        workspace_root: Path,
        corpus_file: Optional[str] = "demo_research/knowledge_corpus.jsonl",
        local_dir: Optional[str] = "research_sources",
        db_snapshot: Optional[str] = "demo_research/benchmark_metrics.sql",
        web_search: Optional[WebSearch] = None,
        extra_local_dirs: Sequence[str] = (),
        extra_csv_paths: Sequence[str] = (),
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        configured_corpus = (corpus_file or "").strip()
        self.corpus_file: Optional[Path] = (
            _safe_path(self.workspace_root, configured_corpus)
            if configured_corpus
            else None
        )
        configured_local_dir = (local_dir or "").strip()
        self.local_dir: Optional[Path] = (
            _safe_path(self.workspace_root, configured_local_dir)
            if configured_local_dir
            else None
        )
        self.extra_local_dirs: Tuple[Path, ...] = tuple(
            _safe_path(self.workspace_root, str(path).strip())
            for path in extra_local_dirs
            if str(path).strip()
        )
        self.database = SQLiteRetriever(
            self.workspace_root,
            db_snapshot,
            csv_paths=extra_csv_paths,
        )
        self.web_search: Optional[WebSearch] = web_search

    def _default_web_search(self) -> WebSearch:
        api_key = os.environ.get("TAVILY_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "未配置网页检索器且未设置环境变量 TAVILY_API_KEY；"
                "请在 .env 中配置 TAVILY_API_KEY，或显式传入 web_search。"
            )
        return TavilySearch(api_key)

    def search_web(self, query: str, max_results: int = 5) -> List[Evidence]:
        """执行网页检索，未显式传入检索器时默认使用 Tavily 官方 API。"""
        web_search = self.web_search or self._default_web_search()
        return web_search.search(query, max_results=max_results)

    def search_local(self, query: str, max_results: int = 5) -> List[Evidence]:
        if max_results < 1:
            raise ValueError("本地检索结果数量必须大于 0。")
        documents = self._load_documents()
        ranked = [
            (_document_score(query, item.title, item.content), item)
            for item in documents
        ]
        ranked = [(score, item) for score, item in ranked if score > 0]
        ranked.sort(key=lambda result: (-result[0], result[1].source_id))
        return [item for _, item in ranked[:max_results]]

    def search(
        self,
        query: str,
        max_results: int = 5,
        web_results: int = 5,
        include_sql: bool = True,
    ) -> List[Evidence]:
        evidence = self.search_local(query, max_results=max_results)
        evidence.extend(self.search_web(query, max_results=web_results))
        if include_sql:
            evidence.extend(self.database.search())
        return evidence

    @staticmethod
    def _read_text_file(path: Path) -> str:
        raw = path.read_bytes()
        for encoding in ("utf-8", "utf-8-sig", "gb18030"):
            try:
                return raw.decode(encoding).strip()
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace").strip()

    def _load_documents(self) -> List[Evidence]:
        documents: List[Evidence] = []
        seen_ids = set()

        if self.corpus_file is not None:
            if not self.corpus_file.is_file():
                raise FileNotFoundError(f"找不到本地 JSONL 语料：{self.corpus_file}")
            with self.corpus_file.open("r", encoding="utf-8") as corpus:
                for line_number, line in enumerate(corpus, start=1):
                    if not line.strip():
                        continue
                    try:
                        document = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"语料文件 {self.corpus_file} 第 {line_number} 行不是有效 JSON。"
                        ) from error
                    source_id = str(document.get("source_id", ""))
                    title = str(document.get("title", "")).strip()
                    content = str(document.get("content", "")).strip()
                    if not re.fullmatch(r"DOC-[A-Za-z0-9]+", source_id) or not title or not content:
                        raise ValueError(
                            f"语料文件 {self.corpus_file} 第 {line_number} 行缺少有效的 source_id、title 或 content。"
                        )
                    if source_id not in seen_ids:
                        seen_ids.add(source_id)
                        documents.append(
                            Evidence(source_id, "local", title, content)
                        )

        scan_dirs: List[Path] = []
        for directory in (self.local_dir, *self.extra_local_dirs):
            if directory is None:
                continue
            resolved_dir = directory.resolve()
            if resolved_dir not in scan_dirs:
                scan_dirs.append(resolved_dir)

        supported_suffixes = {".md", ".markdown", ".pdf", ".txt"}
        for directory in scan_dirs:
            if not directory.exists():
                continue
            if not directory.is_dir():
                raise NotADirectoryError(f"本地文档路径不是文件夹：{directory}")

            for path in sorted(directory.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in supported_suffixes:
                    continue
                if path.suffix.lower() == ".pdf":
                    try:
                        from pypdf import PdfReader
                    except ImportError as error:
                        raise RuntimeError(
                            "读取 PDF 需要 pypdf，请先运行：.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt"
                        ) from error
                    pages = PdfReader(io.BytesIO(path.read_bytes())).pages
                    content = "\n".join(page.extract_text() or "" for page in pages).strip()
                else:
                    content = self._read_text_file(path)
                if not content:
                    continue
                heading = re.search(r"(?m)^\s*#\s+(.+?)\s*$", content)
                title = heading.group(1).strip() if heading else path.stem
                source_id = _stable_document_id(path, self.workspace_root)
                if source_id not in seen_ids:
                    seen_ids.add(source_id)
                    documents.append(
                        Evidence(
                            source_id=source_id,
                            source_type="local",
                            title=title,
                            content=content,
                        )
                    )
        return documents
