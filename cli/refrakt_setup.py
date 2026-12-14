# SPDX-License-Identifier: MIT-0
"""`refrakt setup`: the installer's questions, shared by install.sh and a package install.

A few yes/no questions (plus the starting look), with the default shown as [Y/n] / [y/N].
Each answer comes from, in this order: its flag (--mesa-beta / --no-mesa-beta, ...), its
environment variable (REFRAKT_MESA_BETA=1, ...), the default with --yes or when there is no
terminal, else the question, asked on /dev/tty (so `curl ... | bash` works). Only questions
that apply are asked: NVIDIA-only ones are skipped on AMD / Intel (the same vendor logic as
`refrakt gpu`), the look only on a first install, the Home key only on KDE Plasma.

  refrakt setup [--yes] [--dry-run] [flags]    ask, print the plan, apply it
  install.sh: refrakt setup --installer --ask-only --answers-out FILE   (before the downloads)
              refrakt setup --installer --apply-answers FILE            (after the install)

In installer mode install.sh itself does the AI depth runtime, the patched gamescope and the
Home key (`refrakt install --no-shortcut`); setup does the rest. $REFRAKT_TTY (tests) names
the terminal to ask on instead of /dev/tty.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

RF = None  # the refrakt CLI module (bound by bind())


def bind(rf):
    global RF
    RF = rf
    return sys.modules[__name__]


YES_WORDS = ("y", "yes", "1", "true", "on")
NO_WORDS = ("n", "no", "0", "false", "off")
LOOKS = ("None", "Natural", "Bodycam", "Cinematic", "Performance")
LOOK_ABOUT = {
    "None": "no effects (the game as it is)",
    "Natural": "a bit crisper and more solid, nothing stylised",
    "Bodycam": "body-camera realism",
    "Cinematic": "film look, bounced light",
    "Performance": "light and fast",
}
DEFAULT_LOOK = "Natural"
TRT_SIZE = "~3.5 GB"
MESA_SIZE = "~40 MB"


@dataclass
class Question:
    key: str            # answers-file key
    flag: str           # --flag / --no-flag (yes/no) or --flag NAME (choice)
    env: str            # environment variable
    text: str
    default: object     # bool, or a look name
    kind: str = "yn"    # "yn" | "look"
    choices: tuple = field(default_factory=tuple)


# key -> (flag, env); the order is the order of the questions
KEYS = {
    "mesa_beta": ("mesa-beta", "REFRAKT_MESA_BETA"),
    "ai_depth": ("ai-depth", "REFRAKT_AI_DEPTH"),
    "nvidia_files": ("nvidia-files", "REFRAKT_NVIDIA_FILES"),
    "shader_packs": ("shader-packs", "REFRAKT_SHADER_PACKS"),
    "look": ("look", "REFRAKT_LOOK"),
    "gamescope": ("gamescope", "REFRAKT_BUILD_GAMESCOPE"),
    "home_key": ("home-key", "REFRAKT_HOME_KEY"),
}


# --------------------------------------------------------------------------- parsing

def parse_yes_no(text: str | None, default: bool | None) -> bool | None:
    """'' -> default; y/yes/1/true/on -> True; n/no/0/false/off -> False; else None."""
    s = (text or "").strip().lower()
    if not s:
        return default
    if s in YES_WORDS:
        return True
    if s in NO_WORDS:
        return False
    return None


def parse_look(text: str | None, default: str | None) -> str | None:
    """'' -> default; 1-5 or a look name (any case) -> the look; else None."""
    s = (text or "").strip()
    if not s:
        return default
    if s.isdigit() and 1 <= int(s) <= len(LOOKS):
        return LOOKS[int(s) - 1]
    for n in LOOKS:
        if n.lower() == s.lower():
            return n
    return None


def parse_answer(q: Question, text: str | None, default=None):
    return parse_look(text, default) if q.kind == "look" else parse_yes_no(text, default)


# --------------------------------------------------------------------------- context

def detect_gpu() -> str:
    """nvidia (GPU + driver) | amd | intel | none; $REFRAKT_GPU_VENDOR mocks it."""
    mock = (os.environ.get(RF.GPU_VENDOR_VAR) or "").strip().lower()
    if mock:
        return mock
    vendors = RF.pci_display_vendors()
    if "nvidia" in vendors and RF.nvidia_driver_version():
        return "nvidia"
    return next((v for v in vendors if v in ("amd", "intel")), "none")


def shader_packs_installed() -> bool:
    try:
        fx = RF._fx_module()
        root = fx.shader_root()
        return any((root / n / fx.SOURCE_META).is_file() for n in fx.UPSTREAM)
    except Exception:  # noqa: BLE001 - advisory only
        return False


def context(gpu: str | None = None, installer: bool = False, trt_present: bool = False) -> dict:
    cfg = RF.config_path()
    text = cfg.read_text() if cfg.is_file() else ""
    return {"gpu": gpu or detect_gpu(), "installer": installer, "trt_present": trt_present,
            "first_install": not cfg.is_file(),
            "mesa_configured": bool((RF.ini_get(text, "zink", "mesa_dir") or "").strip()),
            "pacman": bool(shutil.which("pacman")), "kde": bool(shutil.which("kwriteconfig6")),
            "shader_packs_installed": shader_packs_installed()}


def questions(ctx: dict) -> list[Question]:
    """The questions that apply on this machine, in order."""
    gpu = ctx.get("gpu", "none")
    qs: list[Question] = []

    def q(key, text, default, kind="yn", choices=()):
        flag, env = KEYS[key]
        qs.append(Question(key, flag, env, text, default, kind, tuple(choices)))

    if ctx.get("pacman"):
        what = {"amd": "newer RADV Vulkan driver for games launched through refrakt and for AI depth, "
                       "plus faster OpenGL games through Zink",
                "intel": "newer ANV Vulkan driver for games launched through refrakt and for AI depth, "
                         "plus faster OpenGL games through Zink"}.get(gpu, "faster OpenGL games through Zink")
        if ctx.get("mesa_configured"):
            q("mesa_beta", f"Keep beta Mesa and update it ({what}; private copy, your desktop's Mesa is "
                           "untouched; no = back to the system Mesa)?", True)
        else:
            q("mesa_beta", f"Fetch beta Mesa ({what}; {MESA_SIZE}, private copy, does not replace your "
                           "desktop's Mesa)?", False)
    if gpu == "nvidia":
        if ctx.get("installer") and not ctx.get("trt_present"):
            q("ai_depth", f"AI depth: install the TensorRT runtime ({TRT_SIZE} download, user-local) and "
                          "turn on the refraktd depth daemon?", True)
        else:
            q("ai_depth", "AI depth: turn on the refraktd depth daemon (depth effects in Overlay mode)?", True)
    elif gpu in ("amd", "intel"):
        q("ai_depth", "AI depth on the Vulkan backend (experimental on AMD/Intel, small download; "
                      "turned on only if the GPU has cooperative matrix)?", True)
    if gpu == "nvidia":
        q("nvidia_files", "Look for NVIDIA DLSS / DLSS 5 / Frame Warp files in your installed games and "
                          "~/Downloads, and keep a copy for refrakt (games are only read)?", True)
    installed = ctx.get("shader_packs_installed")
    q("shader_packs", ("Update the third-party ReShade shader packs you have" if installed else
                       "Download the third-party ReShade shader packs") +
      " (CRCGI global illumination and curated prod80 / Insane / brussell / FXShaders effects, fetched "
      "unmodified from their authors' GitHub, under their own licences; refrakt's own effects work "
      "without them)?", bool(installed))
    if ctx.get("first_install"):
        q("look", "Starting look?", DEFAULT_LOOK, kind="look", choices=LOOKS)
    if ctx.get("installer"):
        q("gamescope", "Build refrakt's patched gamescope (a few minutes; effects in gamescope's own "
                       "composite, lower latency; no = the stock gamescope)?", True)
    if ctx.get("kde"):
        q("home_key", "Open the refrakt panel with the Home key (KDE Plasma global shortcut)?", True)
    return qs


# --------------------------------------------------------------------------- asking

class Tty:
    def __init__(self, inp, out):
        self.inp, self.out = inp, out

    def ask(self, prompt: str) -> str | None:
        self.out.write(prompt)
        self.out.flush()
        line = self.inp.readline()
        return None if line == "" else line.rstrip("\n")

    def say(self, text: str) -> None:
        self.out.write(text + "\n")
        self.out.flush()


def open_tty(path: str | None = None) -> Tty | None:
    path = path or os.environ.get("REFRAKT_TTY") or "/dev/tty"
    try:
        inp = open(path)
        out = open(path, "w")
    except OSError:
        return None
    return Tty(inp, out)


def prompt_for(q: Question) -> str:
    if q.kind == "look":
        opts = "  ".join(f"{i}) {n}" + (" *" if n == q.default else "") for i, n in enumerate(q.choices, 1))
        return f"{q.text}\n    {opts}\n  [1-{len(q.choices)} or name, Enter = {q.default}] "
    return f"{q.text} {'[Y/n]' if q.default else '[y/N]'} "


def resolve(qs: list[Question], flags: dict, env=None, *, yes: bool = False,
            tty: Tty | None = None, warn=None) -> tuple[dict, dict]:
    """(answers, sources): per key the value and where it came from
    (flag / env / default / answer)."""
    env = os.environ if env is None else env
    warn = warn or (lambda m: print(f"refrakt setup: {m}", file=sys.stderr))
    answers, sources = {}, {}
    asked_header = False
    for q in qs:
        if flags.get(q.key) is not None:
            v = flags[q.key]
            if q.kind == "look":
                v = parse_look(str(v), None)
                if v is None:
                    raise SystemExit(f"refrakt setup: --look {flags[q.key]}: one of {', '.join(LOOKS)}")
            answers[q.key], sources[q.key] = v, "flag"
            continue
        if env.get(q.env) not in (None, ""):
            v = parse_answer(q, env[q.env])
            if v is not None:
                answers[q.key], sources[q.key] = v, "env"
                continue
            warn(f"{q.env}={env[q.env]!r} is not understood; " +
                 (f"one of {', '.join(LOOKS)}" if q.kind == "look" else "use 1 / 0 (yes / no)"))
        if yes or tty is None:
            answers[q.key], sources[q.key] = q.default, "default"
            continue
        if not asked_header:
            tty.say("\nrefrakt setup: a few questions (Enter takes the default, in capitals).")
            asked_header = True
        v = None
        for _ in range(3):
            text = tty.ask(prompt_for(q))
            if text is None:  # end of input: the default
                v = q.default
                break
            v = parse_answer(q, text, q.default)
            if v is not None:
                break
            tty.say("  please answer " + ("with a number or a look name" if q.kind == "look" else "y or n"))
        answers[q.key] = q.default if v is None else v
        sources[q.key] = "answer"
    return answers, sources


# --------------------------------------------------------------------------- plan

def plan_lines(qs: list[Question], answers: dict, sources: dict, ctx: dict) -> list[str]:
    gpu = ctx.get("gpu")
    out = []
    for q in qs:
        v = answers.get(q.key)
        if q.key == "mesa_beta":
            if v:
                d = "fetch mesa-git into ~/.local/share/refrakt/mesa-dev, set [zink] mesa_dir"
                if gpu in ("amd", "intel"):
                    d += ", use its Vulkan driver for refrakt's games and refraktd if it passes a check"
            else:
                d = "remove [zink] mesa_dir, back to the system Mesa" if ctx.get("mesa_configured") \
                    else "no (system Mesa)"
        elif q.key == "ai_depth":
            if not v:
                d = "no (no depth daemon; depth effects need Inject mode)"
            elif gpu == "nvidia" and ctx.get("installer") and not ctx.get("trt_present"):
                d = f"install the TensorRT runtime ({TRT_SIZE}), depth model, enable refraktd"
            elif gpu == "nvidia":
                d = "depth model, enable refraktd"
            else:
                d = "depth model, enable refraktd if the GPU has cooperative matrix (experimental)"
        elif q.key == "nvidia_files":
            d = "scan games + ~/Downloads, copy the newest to ~/.local/share/refrakt/nvidia" if v else "no"
        elif q.key == "shader_packs":
            d = "refrakt shaders update" if v else "no (later: refrakt shaders update)"
        elif q.key == "look":
            d = f"{v} ({LOOK_ABOUT.get(v, '')})"
        elif q.key == "gamescope":
            d = "build the patched gamescope" if v else "no (stock gamescope)"
        else:
            d = "Home opens refrakt-panel" if v else "no"
        out.append(f"  {q.key.replace('_', ' '):<14} {d}   [{sources.get(q.key, 'default')}]")
    return out


def write_answers(path: str, qs: list[Question], answers: dict, ctx: dict) -> None:
    """key=value lines for install.sh: every key, 1/0 for yes/no (0 for questions that did
    not apply), the look name or empty."""
    lines = [f"gpu={ctx.get('gpu', 'none')}"]
    for key in KEYS:
        v = answers.get(key)
        if key == "look":
            lines.append(f"look={v or ''}")
        else:
            lines.append(f"{key}={1 if v else 0}")
    lines.append(f"mesa_configured={1 if ctx.get('mesa_configured') else 0}")
    Path(path).write_text("\n".join(lines) + "\n")


def read_answers(path: str) -> tuple[dict, dict]:
    """(answers, ctx bits) from write_answers' file."""
    answers, ctx = {}, {}
    for line in Path(path).read_text().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k == "gpu":
            ctx["gpu"] = v
        elif k == "mesa_configured":
            ctx["mesa_configured"] = v == "1"
        elif k == "look":
            answers[k] = parse_look(v, None)
        elif k in KEYS:
            answers[k] = v == "1"
    return answers, ctx


# --------------------------------------------------------------------------- actions

def _log(msg: str) -> None:
    print(f"    {msg}", flush=True)


def _cmd(cmd: list[str], dry: bool, **kw) -> int:
    _log("+ " + " ".join(cmd))
    if dry:
        return 0
    try:
        return subprocess.call(cmd, **kw)
    except OSError as e:
        RF.warn(f"{cmd[0]}: {e}")
        return 127


def _cli(argv: list[str], dry: bool) -> int:
    """Another refrakt subcommand in this process."""
    _log("+ refrakt " + " ".join(argv))
    if dry:
        return 0
    try:
        return RF.main(argv) or 0
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1


def fetch_script() -> Path | None:
    """tools/zink/fetch-mesa-dev.sh ($REFRAKT_FETCH_MESA: another script, for tests)."""
    if os.environ.get("REFRAKT_FETCH_MESA"):
        return Path(os.environ["REFRAKT_FETCH_MESA"])
    for p in (RF.SOURCE_ROOT / "tools/zink/fetch-mesa-dev.sh",
              RF.install_paths()["lib"] / "fetch-mesa-dev.sh",
              RF.SCRIPT_PATH.parent.parent / "lib/refrakt/fetch-mesa-dev.sh"):
        if p.is_file():
            return p
    return None


def set_config(pairs: dict[str, str | None], dry: bool) -> None:
    """Set (or, for None, remove) section.key values in refrakt.ini, keeping everything else."""
    text = RF.read_config_text()
    new = edit_config_text(text, pairs)
    for k, v in pairs.items():
        _log(f"refrakt.ini: {k} = {v}" if v is not None else f"refrakt.ini: remove {k}")
    if not dry and new != text:
        RF.write_config_text(new)


def edit_config_text(text: str, pairs: dict[str, str | None]) -> str:
    for dotted, v in pairs.items():
        sec, key = RF.split_key(dotted)
        if v is None:
            if RF.ini_get(text, sec, key) is not None:
                text = RF.ini_remove_key(text, sec, key)
        else:
            text = RF.ini_set(text, sec, key, v)
    return text


def _systemd_user() -> bool:
    return bool(shutil.which("systemctl")) and subprocess.call(
        ["systemctl", "--user", "show-environment"], stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL) == 0


def _restart_refraktd(dry: bool) -> None:
    if dry or _systemd_user():
        _cmd(["systemctl", "--user", "daemon-reload"], dry)
        _cmd(["systemctl", "--user", "try-restart", "refraktd.service"], dry)


def apply_mesa(on: bool, ctx: dict, dry: bool) -> bool:
    gpu = ctx.get("gpu")
    dropin = RF.refraktd_mesa_dropin()
    if not on:
        if ctx.get("mesa_configured"):
            set_config({"zink.mesa_dir": None, "mesa.vulkan": None}, dry)
            if dropin.exists():
                _log(f"remove {dropin}")
                if not dry:
                    dropin.unlink(missing_ok=True)
                _restart_refraktd(dry)
            _log("the private Mesa stays in ~/.local/share/refrakt/mesa-dev (delete it to free the space)")
        return True
    script = fetch_script()
    if script is None:
        RF.warn("tools/zink/fetch-mesa-dev.sh not found; beta Mesa not fetched")
        return False
    _log(f"+ bash {script}")
    if dry:
        set_config({"zink.mesa_dir": "<the fetched dir>"}, True)
        if gpu in ("amd", "intel"):
            _log("check its Vulkan driver (vulkaninfo); if it works: refrakt.ini: mesa.vulkan = true, "
                 f"refraktd drop-in {dropin}")
        return True
    r = subprocess.run(["bash", str(script)], stdout=subprocess.PIPE, text=True)
    lines = (r.stdout or "").strip().splitlines()
    lib = lines[-1].strip() if lines else ""
    if r.returncode != 0 or not lib or not RF._mesa_dir_valid(lib):
        RF.warn("beta Mesa not fetched (see above); games keep the system Mesa. "
                "Retry: refrakt setup --mesa-beta")
        return False
    pairs: dict[str, str | None] = {"zink.mesa_dir": lib}
    if gpu in ("amd", "intel"):
        icds = RF.private_vk_icds(lib, [gpu])
        ok, why = RF.mesa_vk_check(icds, use_cache=False)
        if ok:
            _log(f"beta Mesa Vulkan driver works: {why}")
            pairs["mesa.vulkan"] = "true"
            env = RF.mesa_vk_env(lib, icds, inherit=False)
            _log(f"write {dropin}")
            dropin.parent.mkdir(parents=True, exist_ok=True)
            dropin.write_text(RF.refraktd_mesa_dropin_text(env))
            _restart_refraktd(False)
        else:
            RF.warn(f"beta Mesa Vulkan driver: {why}; games and refraktd keep the system Vulkan "
                    "driver (Zink still uses the beta Mesa when it passes its own check)")
            pairs["mesa.vulkan"] = None
            if dropin.exists():
                dropin.unlink(missing_ok=True)
                _restart_refraktd(False)
    set_config(pairs, False)
    return True


def apply_ai_depth(ctx: dict, dry: bool) -> bool:
    """Standalone (package install): depth model + refraktd when this machine can run it."""
    fetch = shutil.which("refrakt-fetch-model") or str(RF.install_paths()["bin"] / "refrakt-fetch-model")
    if dry or os.path.exists(fetch):
        _cmd([fetch], dry)
    else:
        RF.warn("refrakt-fetch-model not found; depth model not fetched")
    if not dry:
        caps = RF.gpu_capabilities()
        if not caps.get("ai_depth"):
            RF.warn(f"refraktd not enabled: {caps.get('ai_depth_reason')}" +
                    (" (NVIDIA: sudo pacman -S onnxruntime-cuda, or install.sh for the TensorRT runtime)"
                     if ctx.get("gpu") == "nvidia" else ""))
            return False
        if not _systemd_user():
            RF.warn("no systemd user session: later run systemctl --user enable --now refraktd")
            return False
    _cmd(["systemctl", "--user", "enable", "--now", "refraktd"], dry)
    return True


def apply(answers: dict, ctx: dict, dry: bool = False) -> int:
    """Carry out the answers. Installer mode leaves AI depth, gamescope and the Home key to
    install.sh. Returns 0, or 1 when something failed (the rest still runs)."""
    inst = ctx.get("installer")
    ok = True
    if "mesa_beta" in answers and (answers["mesa_beta"] or ctx.get("mesa_configured")):
        print("  * beta Mesa")
        ok &= apply_mesa(bool(answers["mesa_beta"]), ctx, dry)
    if answers.get("ai_depth") and not inst:
        print("  * AI depth")
        ok &= apply_ai_depth(ctx, dry)
    if answers.get("look"):
        print(f"  * starting look: {answers['look']}")
        _log(f"+ refrakt preset apply {answers['look']}")
        try:
            RF.use_preset(answers["look"], dry_run=dry)
        except SystemExit:
            ok = False
    if answers.get("shader_packs"):
        print("  * third-party shader packs")
        ok &= _cli(["shaders", "update"], dry) == 0
    if answers.get("nvidia_files") and ctx.get("gpu", "nvidia") == "nvidia":
        print("  * NVIDIA runtime files (games and ~/Downloads are only read)")
        _cli(["nvidia-files", "scan"], dry)
        _cli(["nvidia-files", "get", "all"], dry)
    if "home_key" in answers and not inst and ctx.get("kde", True):
        if answers["home_key"]:
            RF.kde_home_shortcut(True, dry_run=dry)
    return 0 if ok else 1


# --------------------------------------------------------------------------- CLI

def add_parser(sub) -> None:
    s = sub.add_parser("setup", help="the installer's questions (beta Mesa, AI depth, NVIDIA files, shader "
                                     "packs, starting look, Home key): ask, show the plan, apply",
                       description="Asks a few questions (Enter = the default shown in capitals), prints "
                                   "the plan, then applies it. Every question also has a flag and an "
                                   "environment variable (each --X also has --no-X); --yes takes the defaults for the rest. Without "
                                   "a terminal the defaults are used.")
    s.add_argument("-y", "--yes", action="store_true", help="ask nothing: defaults (plus flags / env)")
    s.add_argument("-n", "--dry-run", action="store_true", help="print the plan and the commands only")
    helps = {
        "mesa_beta": "fetch beta Mesa (mesa-git, private copy) for Zink, and on AMD/Intel its Vulkan "
                     "driver for refrakt's games and refraktd (env REFRAKT_MESA_BETA=1/0; default no)",
        "ai_depth": "AI depth: refraktd (+ the TensorRT runtime from install.sh on NVIDIA; Vulkan on "
                    "AMD/Intel, experimental) (env REFRAKT_AI_DEPTH; default yes)",
        "nvidia_files": "NVIDIA only: look for DLSS / DLSS 5 / Frame Warp files in games and ~/Downloads "
                        "and keep a copy (env REFRAKT_NVIDIA_FILES; default yes)",
        "shader_packs": "download the third-party ReShade shader packs (env REFRAKT_SHADER_PACKS; "
                        "default no, yes when some are installed)",
        "gamescope": "install.sh only: build the patched gamescope (env REFRAKT_BUILD_GAMESCOPE; default yes)",
        "home_key": "KDE Plasma: Home opens the panel (env REFRAKT_HOME_KEY; default yes)",
    }
    for key, (flag, _env) in KEYS.items():
        if key == "look":
            s.add_argument("--look", dest="look", metavar="NAME",
                           help=f"starting look on a first install: {', '.join(LOOKS)} "
                                f"(env REFRAKT_LOOK; default {DEFAULT_LOOK})")
            continue
        g = s.add_mutually_exclusive_group()
        g.add_argument(f"--{flag}", dest=key, action="store_true", default=None, help=helps[key])
        g.add_argument(f"--no-{flag}", dest=key, action="store_false", default=None, help=argparse.SUPPRESS)
    # install.sh's side (not for users)
    s.add_argument("--installer", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--gpu", choices=("nvidia", "amd", "intel", "none"), help=argparse.SUPPRESS)
    s.add_argument("--trt-present", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--ask-only", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--answers-out", metavar="FILE", help=argparse.SUPPRESS)
    s.add_argument("--apply-answers", metavar="FILE", help=argparse.SUPPRESS)


def run(a: argparse.Namespace) -> int:
    if a.apply_answers:
        answers, bits = read_answers(a.apply_answers)
        ctx = context(gpu=bits.get("gpu") or a.gpu, installer=a.installer, trt_present=a.trt_present)
        ctx["mesa_configured"] = bits.get("mesa_configured", ctx["mesa_configured"])
        return apply(answers, ctx, dry=a.dry_run)
    ctx = context(gpu=a.gpu, installer=a.installer, trt_present=a.trt_present)
    qs = questions(ctx)
    flags = {k: getattr(a, k, None) for k in KEYS}
    tty = None if a.yes else open_tty()
    if not a.yes and tty is None and any(flags.get(q.key) is None for q in qs):
        print("refrakt setup: no terminal to ask on: using the defaults (flags / env still apply)",
              file=sys.stderr)
    answers, sources = resolve(qs, flags, yes=a.yes, tty=tty)
    print(f"Plan ({ctx['gpu']} GPU{', dry run' if a.dry_run else ''}):")
    print("\n".join(plan_lines(qs, answers, sources, ctx)) or "  nothing to ask on this machine")
    if a.answers_out:
        write_answers(a.answers_out, qs, answers, ctx)
    if a.ask_only:
        return 0
    return apply(answers, ctx, dry=a.dry_run)
