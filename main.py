"""P0 entry point: offline image mode and manual realtime triggers."""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from typing import Callable

from capture.screenshot import CaptureError
from config import Config, ConfigError, load_config
from knowledge.loader import KBError
from output.console import configure_stdout
from pipeline import Companion


class TriggerUnavailable(RuntimeError):
    """The global hotkey could not be registered."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Blasphemous 2 本地 AI 文化解说伴侣（P0，仅控制台 + JSONL 日志）"
        )
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="配置文件路径（默认 config.yaml）",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--image",
        help="离线模式：读取一张截图并跑完 层0→层1→检索→层2",
    )
    mode.add_argument(
        "--duration",
        type=float,
        metavar="SECONDS",
        help="实时模式持续秒数；0 表示一直运行到 Ctrl+C",
    )
    parser.add_argument(
        "--trigger",
        choices=("auto", "hotkey", "console"),
        help="实时触发方式；不填则使用 config.yaml 的 trigger.mode",
    )
    return parser


def _put_event(events: "queue.Queue[str]", event: str) -> None:
    try:
        events.put_nowait(event)
    except queue.Full:
        pass


def _register_hotkey(
    hotkey: str, events: "queue.Queue[str]"
) -> Callable[[], None]:
    try:
        import keyboard
    except Exception as exc:
        raise TriggerUnavailable(f"无法导入 keyboard 库: {exc}") from exc

    def on_hotkey() -> None:
        _put_event(events, "hotkey")

    try:
        handle = keyboard.add_hotkey(hotkey, on_hotkey)
    except Exception as exc:
        raise TriggerUnavailable(
            f"注册全局热键 {hotkey!r} 失败: {exc}"
        ) from exc

    def cleanup() -> None:
        try:
            keyboard.remove_hotkey(handle)
        except Exception:
            pass

    return cleanup


def _console_input_loop(events: "queue.Queue[str]") -> None:
    """Read Enter presses off the main thread so --duration can still expire."""
    while True:
        try:
            input()
        except EOFError:
            _put_event(events, "eof")
            return
        except Exception:
            return
        _put_event(events, "console")


def run_realtime(
    companion: Companion,
    config: Config,
    mode: str,
    duration: float,
) -> int:
    events: "queue.Queue[str]" = queue.Queue(maxsize=4)
    cleanup: Callable[[], None] = lambda: None
    active_mode = "console"

    if mode in {"auto", "hotkey"}:
        try:
            cleanup = _register_hotkey(config.trigger.hotkey, events)
            active_mode = "hotkey"
        except TriggerUnavailable as exc:
            if mode == "hotkey":
                print(f"错误: {exc}", file=sys.stderr)
                return 2
            print(
                f"[提示] {exc}；自动回退到控制台触发。",
                file=sys.stderr,
                flush=True,
            )
            active_mode = "console"

    if active_mode == "console":
        prompt = (
            f"[触发] 按 Enter，随后 {config.trigger.console_delay_s:g} 秒内"
            "切回游戏窗口。Ctrl+C 退出。"
        )
        print(prompt, flush=True)
        threading.Thread(
            target=_console_input_loop,
            args=(events,),
            daemon=True,
        ).start()
    else:
        print(
            f"[实时] 按 {config.trigger.hotkey} 触发（需要游戏窗口在前台）。"
            "Ctrl+C 退出。",
            flush=True,
        )

    if duration > 0:
        end_time: float | None = time.monotonic() + duration
        print(f"本次运行 {duration:g} 秒。", flush=True)
    else:
        end_time = None

    try:
        while True:
            if end_time is None:
                timeout: float | None = None
            else:
                timeout = end_time - time.monotonic()
                if timeout <= 0:
                    break
            try:
                event = events.get(timeout=timeout)
            except queue.Empty:
                break
            if event == "eof":
                break
            if end_time is not None and time.monotonic() >= end_time:
                break

            if event == "console":
                print(
                    f"已触发；{config.trigger.console_delay_s:g} 秒后截图，"
                    "请切回游戏窗口。",
                    flush=True,
                )
                time.sleep(config.trigger.console_delay_s)

            try:
                companion.handle_realtime(event)
            except Exception as exc:
                print(
                    f"[错误] 处理触发失败: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

            if active_mode == "console" and (
                end_time is None or time.monotonic() < end_time
            ):
                print(prompt, flush=True)
    except KeyboardInterrupt:
        print("\n已停止。", flush=True)
        return 0
    finally:
        cleanup()

    print("实时模式结束。", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.image is not None and args.trigger is not None:
        parser.error("--trigger 只能与 --duration 一起使用")
    if args.duration is not None and args.duration < 0:
        parser.error("--duration 必须 >= 0")

    try:
        config = load_config(args.config)
        config.ensure_directories()
    except ConfigError as exc:
        print(f"配置错误: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"无法创建数据目录: {exc}", file=sys.stderr)
        return 2

    try:
        companion = Companion(config)
    except KBError as exc:
        print(f"知识库错误: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"初始化失败: {exc}", file=sys.stderr)
        return 2

    if not companion.entries:
        print(
            "[提示] 知识库为空：所有触发都会沉默。",
            file=sys.stderr,
        )

    if args.image is not None:
        try:
            companion.handle_offline(args.image)
        except CaptureError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2
        return 0

    if args.duration is None:
        parser.error("需要 --image 或 --duration")
    mode = args.trigger or config.trigger.mode
    return run_realtime(companion, config, mode, args.duration)


if __name__ == "__main__":
    raise SystemExit(main())
