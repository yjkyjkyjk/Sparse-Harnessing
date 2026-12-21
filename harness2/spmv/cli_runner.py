"""Launch isolated, bounded native OpenCode sessions."""
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from .contracts import (EDITOR_ROLES, OutputLimit, editor_output_unbounded, encode, parse, role_format,
                        role_output, write_json)
from .evaluator import ABI, Pause, SEED
from .harness import PATTERNS, materialise

VERSION = "1.19.5"


class OpenCodeRunner:
    def __init__(self, executable, model, *, steps=8, timeout=1200):
        self.executable = str(Path(executable).resolve(strict=True))
        if "/" not in model:
            raise ValueError("Expected a provider/model OpenCode route")
        self.model, self.steps, self.timeout = model, steps, timeout

    def preflight(self):
        version = subprocess.check_output([self.executable, "--version"], text=True, timeout=15).strip()
        if version != VERSION:
            raise ValueError(f"Expected OpenCode {VERSION}, got {version}")

    def __call__(self, harness, role, context, incumbent, dest, *, tools=None, steps=None, timeout=None,
                 candidate_source=None):
        if role == "coordinator":
            steps, timeout = None, None
        else:
            steps = self.steps if steps is None else steps
            timeout = self.timeout if timeout is None else timeout
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="qiwu-oc-") as temporary:
            root = Path(temporary).resolve()
            work = root / "workspace"
            body = materialise(harness, role, work)
            write_json(work / "context.json", context, indent=2)
            sources = {}
            if role == "coder" or (role == "diagnostician" and (incumbent is not None or candidate_source is not None)):
                sources["candidate_api.cuh"] = ABI
            if incumbent is not None:
                sources["incumbent.cuh"] = incumbent
            if candidate_source is not None:
                filename = "repair_candidate.cuh" if role == "coder" else "diagnostic_candidate.cuh"
                sources[filename] = candidate_source
            provider, model_id = self.model.split("/", 1)
            codex_route = provider == "codex-local"
            if codex_route and role not in EDITOR_ROLES:
                raise ValueError("The local Codex gateway is for SpMV editor roles only")
            go_flash = self.model == "opencode-go/deepseek-v4.1-flash"
            inline_coder = role == "coder" and body is not None
            inline_diagnosis = go_flash and role == "diagnostician" and body is not None
            # Give editor roles the same inline JSON context when using a custom
            # OpenAI Responses route as the established OpenCode Go route.
            inline_editor = (go_flash or codex_route) and role in EDITOR_ROLES
            uncapped_editor = role in EDITOR_ROLES and editor_output_unbounded()
            inline_sources = inline_coder or inline_diagnosis
            if inline_coder and incumbent is None:
                sources["reference_csr.cuh"] = SEED
            if not inline_sources:
                for name, source in sources.items():
                    (work / name).write_bytes(source.read_bytes())
            local_home = root / "home"
            local_home.mkdir()
            readable = {"*": "deny"}
            for relative_path in ("context.json", *sources, f".opencode/{PATTERNS}"):
                file = work / relative_path
                if not file.is_file():
                    continue
                # OpenCode uses worktree-relative paths even when the worktree is a drive root.
                relative = file.relative_to(file.anchor)
                for pattern in (relative_path, str(relative), relative.as_posix(), str(file), file.as_posix()):
                    readable[pattern] = "allow"
            permissions = {"*": "deny", "read": "deny" if inline_sources or inline_editor else readable,
                           "external_directory": "deny"}
            if body is not None and not inline_coder:
                permissions["skill"] = "allow"
            config = {"autoupdate": False, "share": "disabled", "permission": permissions}
            if tools is not None:
                permissions.update(qiwu_delegate="allow", qiwu_profile_incumbent="allow")
                config["mcp"] = {"qiwu": tools}
            args = [self.executable, "run", "--dir", str(work), "--model", self.model, "--format", "json"]
            if body is not None:
                selected = f"qiwu-{role}"
                config["instructions"] = [str(work / "AGENTS.md")]
                config["skills"] = {"paths": [str(work / ".opencode" / "skills")]}
                agent = {"mode": "primary", "description": f"QiWu {role}",
                         "prompt": body, "permission": permissions}
                if inline_coder:
                    agent["prompt"] += ("\n\nAll inputs are in the user message. No tools are available. "
                                        "Return only the requested JSON. Do not emit shell commands, tool calls, "
                                        "or tool markup outside the candidate JSON.")
                if inline_diagnosis:
                    agent["prompt"] += ("\n\nUse the supplied inline source and evidence. Call the profiling skill "
                                        "only if needed. Return one bare JSON diagnosis without a preamble.")
                if steps is not None:
                    agent["steps"] = steps
                config["agent"] = {selected: agent}
                args += ["--agent", selected]
            elif role == "coder" or role in EDITOR_ROLES:
                agent = {"steps": steps, "permission": permissions}
                config["agent"] = {"build": agent}
            else:
                raise ValueError("The empty harness only runs the default Coder")
            go_coder = go_flash and inline_coder
            go_planner = go_flash and role == "planner"
            go_json = go_flash and (go_coder or inline_diagnosis or inline_editor or go_planner)
            if go_json:
                args += ["--variant", "low"]
                agent["options"] = {"response_format": {"type": "json_object"}}
            if codex_route:
                agent["options"] = {"response_format": {"type": "json_object"}}
            if provider == "qiwu-deepseek":
                if not os.getenv("DEEPSEEK_API_KEY"):
                    raise Pause("Missing DEEPSEEK_API_KEY")
                config["provider"] = {provider: {"npm": "@ai-sdk/openai-compatible",
                    "options": {"baseURL": "https://api.deepseek.com/v1", "apiKey": "{env:DEEPSEEK_API_KEY}"},
                    "models": {self.model.split("/", 1)[1]: {"name": self.model.split("/", 1)[1]}}}}
            if codex_route:
                base_url = os.getenv("QIWU_OPENAI_BASE_URL")
                if not base_url or not os.getenv("OPENAI_API_KEY"):
                    raise Pause("Set QIWU_OPENAI_BASE_URL and OPENAI_API_KEY for the Codex gateway")
                config["provider"] = {provider: {"npm": "@ai-sdk/openai",
                    "options": {"baseURL": base_url, "apiKey": "{env:OPENAI_API_KEY}"},
                    "models": {model_id: {"name": model_id}}}}
            if role == "coordinator" or uncapped_editor:
                # OpenCode supplies maxOutputTokens even without a limit in the agent config.
                # For an editor, the schema validator remains the boundary while the
                # model response is deliberately not cut at a token cap.
                plugin = root / "coordinator-output.mjs"
                plugin.write_text(
                    'export default async () => ({\n'
                    '  "chat.params": async (_input, output) => {\n'
                    '    output.maxOutputTokens = undefined;\n'
                    '  },\n'
                    '});\n',
                    encoding="utf-8",
                )
                config["plugin"] = [plugin.as_uri()]
            write_json(root / "opencode.json", config)
            env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "PATHEXT", "COMSPEC", "LANG",
                   "SSL_CERT_FILE", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY") if key in os.environ}
            selected_key = {"qiwu-deepseek": "DEEPSEEK_API_KEY", "deepseek": "DEEPSEEK_API_KEY",
                            "opencode-go": "OPENCODE_API_KEY", "opencode": "OPENCODE_API_KEY",
                            "codex-local": "OPENAI_API_KEY"}.get(provider)
            if selected_key and selected_key in os.environ:
                env[selected_key] = os.environ[selected_key]
            env.update({key: str(local_home) for key in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
                        "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "TMP", "TEMP")})
            env.update(OPENCODE_CONFIG=str(root / "opencode.json"), OPENCODE_DISABLE_PROJECT_CONFIG="1",
                       OPENCODE_DISABLE_CLAUDE_CODE="1", OPENCODE_DISABLE_EXTERNAL_SKILLS="1",
                       OPENCODE_DISABLE_AUTOUPDATE="1", OPENCODE_PERMISSION=encode(permissions))
            bounded_go_output = go_coder or (go_flash and inline_editor and not uncapped_editor)
            if bounded_go_output:
                env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] = "49152"
            if tools is not None:
                env["NO_PROXY"] = ",".join(filter(None, (env.get("NO_PROXY"), "127.0.0.1", "localhost")))
                env["no_proxy"] = env["NO_PROXY"]
            prompt = (f"{context['task']}\nReturn one JSON object with exactly the fields in this example. "
                      f"Use the given types and omit JSON Schema keywords.\n{role_format(role)}")
            if role not in EDITOR_ROLES or inline_editor:
                payload = {key: value for key, value in context.items() if key != "task"}
                prompt += "\nRole context\n" + encode(payload)
            else:
                prompt += "\nRead context.json for the experiment evidence."
            if inline_sources:
                prompt += "\nCandidate source context follows. The listed files are supplied inline."
                for name, source in sources.items():
                    prompt += f"\n{name}\n```cuda\n{source.read_text(encoding='utf-8')}\n```"
            prompt_file = root / "prompt.txt"
            prompt_file.write_bytes(prompt.encode("utf-8"))
            write_json(dest / "session-input.json", {"role": role, "context": context, "model": self.model,
                       "version": VERSION, "steps": steps, "provider_requests": None,
                       "context_delivery": "readable_file" if role in EDITOR_ROLES and not inline_editor else "inline_prompt",
                       **({"source_delivery": "inline_prompt", "source_inputs": list(sources)} if inline_sources else {}),
                       **({"model_variant": "low"} if go_json else {}),
                       **({"output_token_limit": 49152} if bounded_go_output else
                          {"output_token_limit": None, "output_token_limit_mode": "unbounded"}
                          if uncapped_editor else {}),
                       **({"response_format": "json_object"} if go_json or codex_route else {})})
            with (prompt_file.open("rb") as stdin, (dest / "events.jsonl").open("xb") as stdout,
                  (dest / "stderr.log").open("xb") as stderr):
                p = subprocess.Popen(args, env=env, cwd=work, stdin=stdin, stdout=stdout,
                                     stderr=stderr, start_new_session=os.name != "nt")
                try:
                    p.wait(timeout=timeout)
                except BaseException as exc:
                    if os.name != "nt":
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        p.kill()
                    p.wait()
                    if isinstance(exc, subprocess.TimeoutExpired):
                        raise Pause("OpenCode timed out") from exc
                    raise
            events = []
            for line in (dest / "events.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    value = parse(line)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    events.append(value)
            finishes = [e for e in events if e.get("type") == "step_finish"]
            finish_reason = finishes[-1].get("part", {}).get("reason") if finishes else None
            sessions = {e["sessionID"] for e in events if isinstance(e.get("sessionID"), str)}
            write_json(dest / "session-result.json", {"exit_code": p.returncode, "sessions": sorted(sessions),
                        "completed_model_steps": len(finishes), "finish_reason": finish_reason,
                        "usage_events": [e.get("part", {}).get("tokens") for e in finishes],
                        "seconds": time.monotonic() - started, "provider_requests": None})
            if p.returncode or not finishes or len(sessions) != 1 or any(e.get("type") == "error" for e in events):
                raise Pause("OpenCode failed or event stream is incomplete")
            if finish_reason == "length":
                raise OutputLimit("Model reached the output token limit before returning a complete role artifact")
            if finish_reason == "tool-calls":
                raise ValueError("OpenCode stopped after tool calls without returning a final role artifact")
            final_step = max((index for index, event in enumerate(events)
                              if event.get("type") == "step_start"), default=-1)
            text = "".join(e.get("part", {}).get("text", "") for e in events[final_step + 1:]
                           if e.get("type") == "text").strip()
            if text.startswith("```json\n") and text.endswith("\n```"):
                text = text[8:-4].strip()
            if not text:
                raise ValueError("OpenCode returned no final text for the role artifact")
            return role_output(role, parse(text), context["evidence"])
