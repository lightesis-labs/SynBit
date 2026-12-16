"""Điểm vào của tệp exe máy biên: một tệp, hai dịch vụ.

  synedge                                      (bấm đúp: tự kiểm trên máy này, xem selfcheck.py)
  synedge vec   init|serve|newkey|backup ...   (SynVec, tham số như `python -m synvec`)
  synedge graph <config.json>                  (máy chủ synGraph; thêm "compute": "auto" để tự chọn card/CPU)
"""
import multiprocessing
import sys


def graph(argv):
    from server import app
    from syngraph import CpuCompute, GpuCompute

    def auto():
        # Cả hai bộ tính cho kết quả như nhau, nên không có card thì lặng lẽ chạy CPU là an toàn.
        try:
            return GpuCompute()
        except Exception as error:
            print(f"[synedge] không dùng được card, chạy CPU: {error}", file=sys.stderr, flush=True)
            return CpuCompute()

    app.COMPUTE["auto"] = auto
    app.main(argv)


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if not name:
        import selfcheck
        sys.exit(selfcheck.run([sys.executable] if getattr(sys, "frozen", False) else [sys.executable, __file__]))
    elif name == "vec":
        del sys.argv[1]
        from synvec.__main__ import main as vec
        vec()
    elif name == "graph":
        graph(sys.argv[2:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
