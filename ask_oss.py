# vllm_pipeline.py
# -*- coding: utf-8 -*-
"""
vLLM OpenAI兼容接口( http://localhost:8000/v1/chat/completions )的流水线队列封装
— 扩展版：支持“记忆/RAG 上下文”并列于提示词的接口 —

新增要点：
- submit(..., memory=..., memory_mode="system"|"user"|"dual", memory_token_budget=None, memory_char_budget=None)
- memory 可为 str 或 List[Dict]: [{"title","content","source","score"}]
- pipeline 级别全局记忆：set_global_memory(...) / clear_global_memory() / get_global_memory()
- 任务与队列查询返回 memory 预览字段 memory_preview
- 可选 token/字符预算对记忆进行截断（优先 token；自动探测 tiktoken，缺失则回退为字符近似）

原有功能保持不变：
- 任务下单/排队、并发工作线程、队列查询、状态/结果查询、取消、结构化 JSON 返回、max_tokens<=8192 硬上限
"""

from __future__ import annotations
import json
import time
import uuid
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, List, Union

import requests

# ===== 可选：token 计数器（优先用 tiktoken，无则回退为字符近似） =====
def _fallback_estimate_tokens(text: str) -> int:
    # 简单近似：中文≈1-2字/Token；英文≈4字符/Token；这里取保守 4 字符/Token
    return max(1, len(text) // 4)

try:
    import tiktoken  # type: ignore
    _ENC = None

    def _estimate_tokens(text: str) -> int:
        global _ENC
        if _ENC is None:
            # 通用：cl100k_base 覆盖面广；若你明确模型词表，可改为相应 encoding
            _ENC = tiktoken.get_encoding("cl100k_base")
        return len(_ENC.encode(text))
except Exception:
    _estimate_tokens = _fallback_estimate_tokens


# ===== 类型定义 =====
MemoryType = Union[str, List[Dict[str, Any]]]


@dataclass
class Job:
    id: str
    prompt: str
    topic: str
    structured: bool
    structured_schema: Optional[Dict[str, Any]] = None
    system_prompt: Optional[str] = None
    temperature: float = 0.2
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None   # 单任务输出上限（仍受全局上限约束）
    stop: Optional[List[str]] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)

    # —— 新增记忆/RAG 上下文字段 ——
    memory: Optional[MemoryType] = None
    memory_mode: str = "system"          # "system" | "user" | "dual"
    memory_title: str = "Memory / Context"
    memory_token_budget: Optional[int] = None
    memory_char_budget: Optional[int] = None

    status: str = field(default="queued")  # queued / running / done / error / cancelled
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    # 结果
    raw_response: Optional[Dict[str, Any]] = None
    output_text: Optional[str] = None
    output_json: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class VLLMPipeline:
    def __init__(
            self,
            base_url: str = "http://localhost:8000/v1",
            model: str = "openai/gpt-oss-safeguard-120b",
            concurrency: int = 1,
            global_max_tokens: int = 8192,        # 生成上限硬限制
            request_timeout: int = 600,
            retry_times: int = 2,
            retry_backoff: float = 1.5,
            default_system_prompt: str = "You are a helpful assistant.",
            default_memory_mode: str = "system",   # 默认把记忆作为 system 消息注入
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.global_max_tokens = int(global_max_tokens)
        self.request_timeout = int(request_timeout)
        self.retry_times = int(retry_times)
        self.retry_backoff = float(retry_backoff)
        self.default_system_prompt = default_system_prompt
        self.default_memory_mode = default_memory_mode

        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._pending_ids: List[str] = []  # 仅存 id 用于排位与展示
        self._jobs: Dict[str, Job] = {}
        self._stopping = False

        # —— 管道级全局记忆（所有任务都会附带） ——
        self._global_memory: Optional[MemoryType] = None
        self._global_memory_mode: str = default_memory_mode
        self._global_memory_title: str = "Global Memory"

        # 启动工作线程
        self._workers: List[threading.Thread] = []
        for i in range(int(concurrency)):
            t = threading.Thread(target=self._worker_loop, name=f"vllm-worker-{i}", daemon=True)
            t.start()
            self._workers.append(t)

    # ========== 全局记忆 API ==========
    def set_global_memory(
            self,
            memory: MemoryType,
            mode: Optional[str] = None,
            title: Optional[str] = None,
    ):
        """设置全局记忆（所有任务都会自动附带）"""
        with self._lock:
            self._global_memory = memory
            if mode:
                self._global_memory_mode = mode
            if title:
                self._global_memory_title = title

    def clear_global_memory(self):
        with self._lock:
            self._global_memory = None

    def get_global_memory(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "memory": self._global_memory,
                "mode": self._global_memory_mode,
                "title": self._global_memory_title,
                "enabled": self._global_memory is not None,
            }

    # ========== 任务接口 ==========
    def submit(
            self,
            prompt: str,
            topic: str = "",
            structured: bool = False,
            structured_schema: Optional[Dict[str, Any]] = None,
            system_prompt: Optional[str] = None,
            temperature: float = 0.2,
            top_p: Optional[float] = None,
            max_tokens: Optional[int] = None,
            stop: Optional[List[str]] = None,
            # —— 新增并列“记忆/上下文”接口 ——
            memory: Optional[MemoryType] = None,
            memory_mode: Optional[str] = None,            # None -> 使用默认
            memory_title: Optional[str] = None,
            memory_token_budget: Optional[int] = None,    # 仅限制记忆部分
            memory_char_budget: Optional[int] = None,     # 记忆字符预算（作为 token 计数fallback）
            **extra_params,
    ) -> Dict[str, Any]:
        """下单一个任务，返回 job 元信息（含当前排位）"""
        job_id = uuid.uuid4().hex
        job = Job(
            id=job_id,
            prompt=str(prompt),
            topic=str(topic or ""),
            structured=bool(structured),
            structured_schema=structured_schema,
            system_prompt=system_prompt,
            temperature=float(temperature),
            top_p=top_p if (top_p is None) else float(top_p),
            max_tokens=(int(max_tokens) if max_tokens is not None else None),
            stop=stop,
            extra_params=extra_params or {},
            # 记忆
            memory=memory,
            memory_mode=(memory_mode or self.default_memory_mode),
            memory_title=(memory_title or "Memory / Context"),
            memory_token_budget=memory_token_budget,
            memory_char_budget=memory_char_budget,
        )
        with self._cv:
            self._jobs[job_id] = job
            self._pending_ids.append(job_id)
            position = len(self._pending_ids)  # 1-based
            self._cv.notify(1)

        return {
            "job_id": job_id,
            "position": position,
            "queue_size": self.queue_size(),
            "structured": job.structured,
            "topic": job.topic,
            "prompt_preview": (job.prompt[:64] + "…") if len(job.prompt) > 64 else job.prompt,
            "memory_preview": self._memory_preview(job),
        }

    def queue_size(self) -> int:
        with self._lock:
            return len(self._pending_ids)

    def list_queue(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._lock:
            ids = self._pending_ids[: limit or None]
            out = []
            for idx, jid in enumerate(ids, start=1):
                j = self._jobs.get(jid)
                if not j:
                    continue
                out.append({
                    "position": idx,
                    "job_id": jid,
                    "topic": j.topic,
                    "structured": j.structured,
                    "prompt_preview": (j.prompt[:64] + "…") if len(j.prompt) > 64 else j.prompt,
                    "memory_preview": self._memory_preview(j),
                    "created_at": j.created_at,
                })
            return out

    def get_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            j = self._jobs.get(job_id)
            if not j:
                return {"error": "job_not_found", "job_id": job_id}

            data = {
                "job_id": j.id,
                "status": j.status,
                "topic": j.topic,
                "structured": j.structured,
                "prompt": j.prompt,
                "system_prompt": j.system_prompt or self.default_system_prompt,
                "created_at": j.created_at,
                "started_at": j.started_at,
                "finished_at": j.finished_at,
                "position": self.get_position(job_id),
                "error": j.error,
                # 记忆概览
                "memory_mode": j.memory_mode,
                "memory_title": j.memory_title,
                "memory_preview": self._memory_preview(j),
            }
            if j.status == "done":
                data["output_text"] = j.output_text
                data["output_json"] = j.output_json
                data["raw_response"] = j.raw_response
            return data

    def get_position(self, job_id: str) -> int:
        with self._lock:
            if job_id in self._pending_ids:
                return self._pending_ids.index(job_id) + 1  # 1-based
            j = self._jobs.get(job_id)
            if not j:
                return -1
            if j.status == "running":
                return 0
            # 完成/错误/取消
            return -1

    def list_jobs(self, status: Optional[str] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items: List[Job] = list(self._jobs.values())
            if status:
                items = [j for j in items if j.status == status]
            items.sort(key=lambda x: x.created_at)
            if limit is not None:
                items = items[:limit]
            out = []
            for j in items:
                out.append({
                    "job_id": j.id,
                    "status": j.status,
                    "topic": j.topic,
                    "structured": j.structured,
                    "position": self.get_position(j.id),
                    "created_at": j.created_at,
                    "started_at": j.started_at,
                    "finished_at": j.finished_at,
                    "error": j.error,
                    "memory_preview": self._memory_preview(j),
                })
            return out

    def cancel(self, job_id: str) -> Dict[str, Any]:
        with self._cv:
            if job_id in self._pending_ids:
                self._pending_ids.remove(job_id)
                j = self._jobs.get(job_id)
                if j:
                    j.status = "cancelled"
                    j.finished_at = time.time()
                return {"ok": True, "job_id": job_id, "status": "cancelled"}
            j = self._jobs.get(job_id)
            if not j:
                return {"ok": False, "error": "job_not_found", "job_id": job_id}
            if j.status in ("queued",):
                j.status = "cancelled"
                j.finished_at = time.time()
                return {"ok": True, "job_id": job_id, "status": "cancelled"}
            return {"ok": False, "error": "cannot_cancel_running_or_finished_task", "status": j.status, "job_id": job_id}

    def shutdown(self):
        with self._cv:
            self._stopping = True
            self._cv.notify_all()
        for t in self._workers:
            t.join(timeout=1.0)

    # ========== 内部：工作线程 ==========
    def _worker_loop(self):
        while True:
            with self._cv:
                while not self._pending_ids and not self._stopping:
                    self._cv.wait(timeout=0.5)
                if self._stopping:
                    return
                job_id = self._pending_ids.pop(0)
                job = self._jobs.get(job_id)
                if not job:
                    continue
                job.status = "running"
                job.started_at = time.time()

            try:
                self._run_job(job)
            except Exception as e:
                with self._lock:
                    job.status = "error"
                    job.error = f"unhandled_exception: {e!r}"
                    job.finished_at = time.time()

    # ========== 内部：消息构造 & 请求 ==========
    def _run_job(self, job: Job):
        # 每次 max_tokens <= global_max_tokens
        per_job_max = self.global_max_tokens
        if job.max_tokens is not None:
            per_job_max = min(int(job.max_tokens), self.global_max_tokens)

        messages = self._compose_messages(job)

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": per_job_max,
            "temperature": job.temperature,
        }
        if job.top_p is not None:
            payload["top_p"] = job.top_p
        if job.stop:
            payload["stop"] = job.stop

        # response_format：优先 json_schema，其次 json_object
        if job.structured_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": job.structured_schema,
            }
        elif job.structured:
            payload["response_format"] = {"type": "json_object"}

        if job.extra_params:
            payload.update(job.extra_params)

        url = f"{self.base_url}/chat/completions"

        last_err = None
        for attempt in range(self.retry_times + 1):
            try:
                resp = requests.post(url, json=payload, timeout=self.request_timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    self._handle_ok(job, data)
                    return
                else:
                    last_err = f"http_{resp.status_code}: {resp.text[:200]}"
            except Exception as e:
                last_err = f"exception: {e!r}"

            if attempt < self.retry_times:
                time.sleep(self.retry_backoff ** attempt)

        with self._lock:
            job.status = "error"
            job.error = last_err or "unknown_error"
            job.finished_at = time.time()

    def _handle_ok(self, job: Job, data: Dict[str, Any]):
        text = None
        try:
            choices = data.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                text = msg.get("content")
        except Exception:
            text = None

        parsed_json = None
        if job.structured and text:
            try:
                parsed_json = json.loads(text)
            except Exception:
                stripped = text.strip()
                if stripped.startswith("```") and stripped.endswith("```"):
                    lines = stripped.splitlines()
                    if len(lines) >= 3:
                        body = "\n".join(lines[1:-1])
                        try:
                            parsed_json = json.loads(body)
                        except Exception:
                            parsed_json = None

        with self._lock:
            job.raw_response = data
            job.output_text = text
            job.output_json = parsed_json
            job.status = "done"
            job.finished_at = time.time()

    # ========== 内部：记忆与消息拼装 ==========
    def _compose_messages(self, job: Job) -> List[Dict[str, str]]:
        sys_text = job.system_prompt or self.default_system_prompt
        messages: List[Dict[str, str]] = [{"role": "system", "content": sys_text}]

        # 1) 全局记忆（若开启）
        gmem_msgs = self._memory_to_messages(
            memory=self._global_memory,
            mode=self._global_memory_mode,
            title=self._global_memory_title,
            token_budget=None,
            char_budget=None,
        )
        messages.extend(gmem_msgs)

        # 2) 任务级记忆（按预算剪裁）
        mem_msgs = self._memory_to_messages(
            memory=job.memory,
            mode=job.memory_mode,
            title=job.memory_title,
            token_budget=job.memory_token_budget,
            char_budget=job.memory_char_budget,
        )
        messages.extend(mem_msgs)

        # 3) 用户提示
        messages.append({"role": "user", "content": job.prompt})
        return messages

    def _memory_to_messages(
            self,
            memory: Optional[MemoryType],
            mode: str,
            title: str,
            token_budget: Optional[int],
            char_budget: Optional[int],
    ) -> List[Dict[str, str]]:
        if not memory:
            return []

        text = self._format_memory(memory, title=title)

        # 预算裁剪（优先 token）
        if token_budget is not None and token_budget > 0:
            # 粗暴二分裁剪
            lo, hi = 0, len(text)
            while lo < hi:
                mid = (lo + hi) // 2
                if _estimate_tokens(text[:mid]) <= token_budget:
                    lo = mid + 1
                else:
                    hi = mid
            text = text[: max(1, lo - 1)]

        elif char_budget is not None and char_budget > 0:
            text = text[:char_budget]

        # 注入模式
        if mode == "user":
            return [{"role": "user", "content": f"[{title}]\n{text}"}]
        elif mode == "dual":
            half = len(text) // 2
            return [
                {"role": "system", "content": f"[{title} — sys]\n{text[:half]}"},
                {"role": "user", "content": f"[{title} — user]\n{text[half:]}"},
            ]
        else:  # 默认 "system"
            return [{"role": "system", "content": f"[{title}]\n{text}"}]

    @staticmethod
    def _format_memory(memory: MemoryType, title: str) -> str:
        if isinstance(memory, str):
            return memory.strip()
        # 列表文档：按 RAG 常见结构格式化
        lines: List[str] = []
        for i, doc in enumerate(memory, start=1):
            t = str(doc.get("title", f"Doc {i}")).strip()
            c = str(doc.get("content", "")).strip()
            s = str(doc.get("source", "")).strip()
            sc = doc.get("score", None)
            head = f"{i}. {t}"
            meta = []
            if s:
                meta.append(f"source={s}")
            if sc is not None:
                meta.append(f"score={sc}")
            if meta:
                head += f" ({', '.join(meta)})"
            lines.append(head)
            if c:
                lines.append(c)
            lines.append("-" * 16)
        body = "\n".join(lines).rstrip("- \n")
        return body

    @staticmethod
    def _memory_preview(job: Job) -> str:
        mem = job.memory
        if not mem:
            return ""
        if isinstance(mem, str):
            s = mem.strip()
            return (s[:48] + "…") if len(s) > 48 else s
        # list
        if len(mem) == 0:
            return ""
        first = mem[0]
        title = str(first.get("title", "Doc 1"))
        return f"[{title}] +{len(mem)-1} more" if len(mem) > 1 else f"[{title}]"


# ========== 使用示例 ==========
if __name__ == "__main__":
    pipe = VLLMPipeline(
        base_url="http://localhost:8010/v1",
        model="gpt-oss-safeguard-120b",
        concurrency=2,
        global_max_tokens=8192,
    )

    # （可选）设置全局记忆：适用于所有任务
    pipe.set_global_memory(
        memory="你是面向金融量化与数学推导的助手，回答时给出关键公式与推导步骤要点。",
        mode="system",
        title="Global Instruction",
    )

    # 1) 直接字符串记忆（system 注入）
    r1 = pipe.submit(
        prompt="基于近三年美股波动，给出一个月度再平衡的简化择时框架。",
        topic="量化框架",
        structured=False,
        memory=(
            "过往讨论纪要要点：偏好低换手、回撤可控；"
            "篮子以大盘ETF+3个行业ETF构成；参数不超过5个。"
        ),
        memory_mode="system",
        memory_token_budget=512,  # 限制记忆部分最多 ~512 tokens
    )
    print("提交任务1:", r1)

    # 2) RAG 风格记忆（user 注入），传入检索到的文档列表
    rag_docs = [
        {"title": "FOMC 声明(摘录)", "content": "通胀趋缓但仍高位，未来政策仍依赖数据…", "source": "fed.gov", "score": 0.92},
        {"title": "企业盈利季要点", "content": "非必选消费盈利上修，能源下修…", "source": "earnings-db", "score": 0.87},
    ]
    r2 = pipe.submit(
        prompt="结合上下文提炼三条投资要点，并给出每条背后的假设。",
        topic="投研要点卡片",
        structured=True,
        memory=rag_docs,
        memory_mode="user",
        memory_title="检索到的背景资料",
        memory_char_budget=2000,   # 若无 tiktoken，则按字符截断
        max_tokens=2048,
    )
    print("提交任务2:", r2)

    # 简单轮询
    ids = [r1["job_id"], r2["job_id"]]
    done = set()
    t0 = time.time()
    while len(done) < len(ids) and time.time() - t0 < 120:
        time.sleep(1)
        for jid in ids:
            if jid in done:
                continue
            info = pipe.get_job(jid)
            # print(f"[{jid[:8]}] 状态={info['status']}, 位置={info['position']}, memory={info['memory_preview']}")
            if info["status"] in ("done", "error", "cancelled"):
                done.add(jid)
                print(f"—— 结果：{json.dumps(info, ensure_ascii=False)}")

    pipe.shutdown()
